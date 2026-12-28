using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace SimHost;

/// <summary>
/// The model, in plain C#. It must match RunNet in training/model.py exactly.
/// Weights are stored one row per input, so zero inputs can be skipped.
/// </summary>
public sealed class Net : IScorer
{
    public const int CardDim = 64, SmallDim = 32, Hidden = 128, Wide = 512, OptionDim = 192, PileCount = 5;
    public const int StateIn = Observation.GlobalSize + 3 * SmallDim + PileCount * CardDim + 2 * Hidden;
    private const int ExtraIn = Observation.Kinds + Observation.OptionSize + 2 * SmallDim;

    private sealed class Layer(int inputs, int outputs, bool bias)
    {
        public readonly int Out = outputs;
        public readonly float[] W = new float[inputs * outputs], B = new float[bias ? outputs : 0];

        public void Start(Span<float> y) { if (B.Length > 0) B.CopyTo(y); else y[..Out].Clear(); }

        /// <summary>Adds the rows of all inputs that are not zero, four at a time.</summary>
        public void Add(ReadOnlySpan<float> x, Span<float> y, int firstInput = 0)
        {
            Span<int> used = stackalloc int[x.Length];
            int count = 0;
            for (int i = 0; i < x.Length; i++) if (x[i] != 0) used[count++] = i;
            int k = 0;
            for (; k + 4 <= count; k += 4)
            {
                int a = used[k], b = used[k + 1], c = used[k + 2], d = used[k + 3];
                Four(x[a], x[b], x[c], x[d], Row(firstInput + a), Row(firstInput + b), Row(firstInput + c), Row(firstInput + d), y[..Out]);
            }
            for (; k < count; k++) Axpy(x[used[k]], Row(firstInput + used[k]), y);
        }

        private ReadOnlySpan<float> Row(int input) => W.AsSpan(input * Out, Out);
    }

    private readonly float[] _cards = new float[Vocabulary.CardRows * CardDim], _marks = new float[Vocabulary.Marks.Length * CardDim], _powers = new float[Vocabulary.Powers.Length * 2 * SmallDim],
        _monsters = new float[Vocabulary.Monsters.Length * SmallDim], _relics = new float[Vocabulary.Relics.Length * 2 * SmallDim], _words = new float[Vocabulary.Words.Length * SmallDim];
    private readonly Layer _card = new(CardDim + Observation.CardSize, Hidden, true), _enemy = new(2 * SmallDim + Observation.EnemySize, Hidden, true),
        _state1 = new(StateIn, Wide, true), _state2 = new(Wide, Wide, true), _state3 = new(Wide, Wide, true), _value = new(Wide, 2, true),
        _optionState = new(Wide, OptionDim, true), _optionCard = new(Hidden, OptionDim, false), _optionEnemy = new(Hidden, OptionDim, false),
        _optionData = new(ExtraIn, OptionDim, false), _option2 = new(OptionDim, Hidden, true), _option3 = new(Hidden, 1, true);

    private float[] _cardOut = new float[Hidden * 64], _enemyOut = new float[Hidden * 16], _enemyPowers = new float[SmallDim * 16], _cardShare = new float[OptionDim * 64], _enemyShare = new float[OptionDim * 16], _sum = new float[OptionDim * 64];
    private bool[] _cardDone = new bool[64], _enemyDone = new bool[16];
    private readonly float[] _in = new float[StateIn], _h1 = new float[Wide], _h2 = new float[Wide], _h3 = new float[Wide], _out = new float[2], _os = new float[OptionDim], _o2 = new float[Hidden], _o3 = new float[1], _extra = new float[ExtraIn], _look = new float[CardDim];

    public float[] Scores { get; private set; } = new float[128];

    /// <summary>How much more the run is expected to bring, and the chance to win it.</summary>
    public float Value { get; private set; }
    public float WinChance { get; private set; }

    private IEnumerable<float[]> Parts()
    {
        yield return _cards; yield return _marks; yield return _powers; yield return _monsters; yield return _relics; yield return _words;
        foreach (var layer in new[] { _card, _enemy, _state1, _state2, _state3, _value, _optionState, _optionCard, _optionEnemy, _optionData, _option2, _option3 })
        {
            yield return layer.W;
            if (layer.B.Length > 0) yield return layer.B;
        }
    }

    public int Size => Parts().Sum(p => p.Length);

    public void Load(ReadOnlySpan<float> weights)
    {
        if (weights.Length != Size) throw new ArgumentException($"Expected {Size} weights, got {weights.Length}.");
        foreach (var part in Parts()) { weights[..part.Length].CopyTo(part); weights = weights[part.Length..]; }
    }

    public void Run(Observation o)
    {
        int cards = o.CardIds.Count, enemies = o.EnemyIds.Count, options = o.OptionKinds.Count;
        if (_cardDone.Length < cards) { _cardDone = new bool[cards * 2]; _cardOut = new float[cards * 2 * Hidden]; _cardShare = new float[cards * 2 * OptionDim]; }
        if (_enemyDone.Length < enemies) { _enemyDone = new bool[enemies * 2]; _enemyOut = new float[enemies * 2 * Hidden]; _enemyPowers = new float[enemies * 2 * SmallDim]; _enemyShare = new float[enemies * 2 * OptionDim]; }
        if (Scores.Length < options) Scores = new float[options * 2];
        if (_sum.Length < options * OptionDim) _sum = new float[options * 2 * OptionDim];
        Array.Clear(_in);
        Array.Clear(_enemyPowers);
        o.Globals.CopyTo(_in, 0);
        int at = Observation.GlobalSize;
        var myPowers = _in.AsSpan(at, SmallDim); at += SmallDim;
        var relics = _in.AsSpan(at, SmallDim); at += SmallDim;
        var words = _in.AsSpan(at, SmallDim); at += SmallDim;
        var piles = _in.AsSpan(at, PileCount * CardDim); at += PileCount * CardDim;
        var cardSum = _in.AsSpan(at, Hidden); at += Hidden;
        var enemySum = _in.AsSpan(at, Hidden);

        for (int i = 0; i < o.PowerIds.Count; i++)
        {
            var to = o.PowerOwners[i] == 0 ? myPowers : _enemyPowers.AsSpan((o.PowerOwners[i] - 1) * SmallDim, SmallDim);
            int row = o.PowerIds[i] * 2 * SmallDim;
            Axpy(1, _powers.AsSpan(row, SmallDim), to);
            Axpy(o.PowerAmounts[i], _powers.AsSpan(row + SmallDim, SmallDim), to);
        }
        for (int i = 0; i < o.RelicIds.Count; i++)
        {
            int row = o.RelicIds[i] * 2 * SmallDim;
            Axpy(1, _relics.AsSpan(row, SmallDim), relics);
            Axpy(o.RelicAmounts[i], _relics.AsSpan(row + SmallDim, SmallDim), relics);
        }
        foreach (int word in o.Words) Axpy(1, _words.AsSpan(word * SmallDim, SmallDim), words);
        for (int i = 0; i < o.PileCards.Count; i++)
        {
            var pile = piles.Slice(o.PileKinds[i] * CardDim, CardDim);
            Axpy(0.2f, _cards.AsSpan(o.PileCards[i] * CardDim, CardDim), pile);
            if (o.PileMarks[i] != 0) Axpy(0.2f, _marks.AsSpan(o.PileMarks[i] * CardDim, CardDim), pile);
        }

        var cardData = CollectionsMarshal.AsSpan(o.CardData);
        for (int i = 0; i < cards; i++)
        {
            var y = _cardOut.AsSpan(i * Hidden, Hidden);
            _cards.AsSpan(o.CardIds[i] * CardDim, CardDim).CopyTo(_look);
            if (o.CardMarks[i] != 0) Axpy(1, _marks.AsSpan(o.CardMarks[i] * CardDim, CardDim), _look);
            _card.Start(y);
            _card.Add(_look, y);
            _card.Add(cardData.Slice(i * Observation.CardSize, Observation.CardSize), y, CardDim);
            Relu(y);
            Axpy(1, y, cardSum);
        }
        var enemyData = CollectionsMarshal.AsSpan(o.EnemyData);
        for (int i = 0; i < enemies; i++)
        {
            var y = _enemyOut.AsSpan(i * Hidden, Hidden);
            _enemy.Start(y);
            _enemy.Add(_monsters.AsSpan(o.EnemyIds[i] * SmallDim, SmallDim), y);
            _enemy.Add(_enemyPowers.AsSpan(i * SmallDim, SmallDim), y, SmallDim);
            _enemy.Add(enemyData.Slice(i * Observation.EnemySize, Observation.EnemySize), y, 2 * SmallDim);
            Relu(y);
            Axpy(1, y, enemySum);
        }

        _state1.Start(_h1); _state1.Add(_in, _h1); Relu(_h1);
        _state2.Start(_h2); _state2.Add(_h1, _h2); Relu(_h2); Axpy(1, _h1, _h2);
        _state3.Start(_h3); _state3.Add(_h2, _h3); Relu(_h3); Axpy(1, _h2, _h3);
        _value.Start(_out); _value.Add(_h3, _out);
        Value = _out[0]; WinChance = 1 / (1 + MathF.Exp(-_out[1]));

        _optionState.Start(_os); _optionState.Add(_h3, _os);
        var optionData = CollectionsMarshal.AsSpan(o.OptionData);
        for (int i = 0; i < options; i++)
        {
            var y = _sum.AsSpan(i * OptionDim, OptionDim);
            _os.CopyTo(y);
            Array.Clear(_extra); _extra[o.OptionKinds[i]] = 1;
            optionData.Slice(i * Observation.OptionSize, Observation.OptionSize).CopyTo(_extra.AsSpan(Observation.Kinds));
            if (o.OptionWords[i] != 0) _words.AsSpan(o.OptionWords[i] * SmallDim, SmallDim).CopyTo(_extra.AsSpan(Observation.Kinds + Observation.OptionSize));
            if (o.OptionRelics[i] != 0) _relics.AsSpan(o.OptionRelics[i] * 2 * SmallDim, SmallDim).CopyTo(_extra.AsSpan(Observation.Kinds + Observation.OptionSize + SmallDim));
            _optionData.Add(_extra, y);
            if (o.OptionEnemies[i] >= 0) Axpy(1, Share(_optionEnemy, o.OptionEnemies[i], _enemyOut, _enemyShare, _enemyDone), y);
        }
        for (int i = 0; i < o.LinkCards.Count; i++) Axpy(1, Share(_optionCard, o.LinkCards[i], _cardOut, _cardShare, _cardDone), _sum.AsSpan(o.LinkOptions[i] * OptionDim, OptionDim));
        for (int i = 0; i < options; i++)
        {
            var y = _sum.AsSpan(i * OptionDim, OptionDim);
            Relu(y);
            _option2.Start(_o2); _option2.Add(y, _o2); Relu(_o2);
            _option3.Start(_o3); _option3.Add(_o2, _o3);
            Scores[i] = _o3[0];
        }
        Array.Clear(_cardDone); Array.Clear(_enemyDone);
    }

    /// <summary>What a card or enemy adds to an option. Worked out once, because several options share it.</summary>
    private static ReadOnlySpan<float> Share(Layer layer, int which, float[] from, float[] to, bool[] done)
    {
        var y = to.AsSpan(which * OptionDim, OptionDim);
        if (!done[which])
        {
            layer.Start(y);
            layer.Add(from.AsSpan(which * Hidden, Hidden), y);
            done[which] = true;
        }
        return y;
    }

    private static void Four(float a, float b, float c, float d, ReadOnlySpan<float> ra, ReadOnlySpan<float> rb, ReadOnlySpan<float> rc, ReadOnlySpan<float> rd, Span<float> y)
    {
        ref float pa = ref MemoryMarshal.GetReference(ra), pb = ref MemoryMarshal.GetReference(rb), pc = ref MemoryMarshal.GetReference(rc), pd = ref MemoryMarshal.GetReference(rd), py = ref MemoryMarshal.GetReference(y);
        var (va, vb, vc, vd) = (Vector512.Create(a), Vector512.Create(b), Vector512.Create(c), Vector512.Create(d));
        int i = 0;
        for (; i + 16 <= y.Length; i += 16)
        {
            nuint n = (nuint)i;
            var sum = Vector512.LoadUnsafe(ref py, n);
            sum = Vector512.MultiplyAddEstimate(va, Vector512.LoadUnsafe(ref pa, n), sum);
            sum = Vector512.MultiplyAddEstimate(vb, Vector512.LoadUnsafe(ref pb, n), sum);
            sum = Vector512.MultiplyAddEstimate(vc, Vector512.LoadUnsafe(ref pc, n), sum);
            sum = Vector512.MultiplyAddEstimate(vd, Vector512.LoadUnsafe(ref pd, n), sum);
            sum.StoreUnsafe(ref py, n);
        }
        for (; i < y.Length; i++) y[i] += a * ra[i] + b * rb[i] + c * rc[i] + d * rd[i];
    }

    private static void Axpy(float a, ReadOnlySpan<float> x, Span<float> y)
    {
        ref float px = ref MemoryMarshal.GetReference(x), py = ref MemoryMarshal.GetReference(y);
        if (y.Length < x.Length) throw new ArgumentException("The target is too short.");
        var va = Vector512.Create(a);
        int i = 0;
        for (; i + 16 <= x.Length; i += 16)
            Vector512.MultiplyAddEstimate(va, Vector512.LoadUnsafe(ref px, (nuint)i), Vector512.LoadUnsafe(ref py, (nuint)i)).StoreUnsafe(ref py, (nuint)i);
        for (; i < x.Length; i++) y[i] += a * x[i];
    }

    private static void Relu(Span<float> y)
    {
        ref float py = ref MemoryMarshal.GetReference(y);
        int i = 0;
        for (; i + 16 <= y.Length; i += 16) Vector512.Max(Vector512.LoadUnsafe(ref py, (nuint)i), Vector512<float>.Zero).StoreUnsafe(ref py, (nuint)i);
        for (; i < y.Length; i++) if (!(y[i] > 0)) y[i] = 0;
    }
}
