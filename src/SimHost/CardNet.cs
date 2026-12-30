using System.Numerics;
using System.Runtime.InteropServices;

namespace SimHost;

/// <summary>
/// The bigger design, "card by card", in plain C#. It must match CardByCard in training/nets.py exactly.
/// Every card, enemy, relic, option and pile card keeps a place of its own, and in six rounds each place looks at all the others.
/// Weights come in the order of CardByCard.flat(): tables as they are, layers one row per input, then their bias.
/// </summary>
public sealed class CardNet : IScorer
{
    public const int D = 256, Heads = 8, HeadSize = D / Heads, Layers = 6, PileCount = 5, Bins = 51, Kinds6 = 6;
    private const float Low = -0.25f, High = 2.25f;

    private sealed class Layer(int inputs, int outputs, bool bias)
    {
        public readonly int In = inputs, Out = outputs;
        public readonly float[] W = new float[inputs * outputs], B = new float[bias ? outputs : 0];

        /// <summary>y = x W + b for n places at once; x is n rows of In, y n rows of Out. Adds to y when add is set.</summary>
        public void Apply(ReadOnlySpan<float> x, Span<float> y, int n, bool add = false)
        {
            for (int t = 0; t < n; t++)
            {
                var yt = y.Slice(t * Out, Out);
                if (!add) { if (B.Length > 0) B.CopyTo(yt); else yt.Clear(); }
                else if (B.Length > 0) Axpy(1, B, yt);
            }
            // Four places share each row of weights while it is at hand.
            int at = 0;
            for (; at + 4 <= n; at += 4)
            {
                var x0 = x.Slice(at * In, In); var x1 = x.Slice((at + 1) * In, In); var x2 = x.Slice((at + 2) * In, In); var x3 = x.Slice((at + 3) * In, In);
                var y0 = y.Slice(at * Out, Out); var y1 = y.Slice((at + 1) * Out, Out); var y2 = y.Slice((at + 2) * Out, Out); var y3 = y.Slice((at + 3) * Out, Out);
                for (int i = 0; i < In; i++)
                {
                    if (x0[i] == 0 && x1[i] == 0 && x2[i] == 0 && x3[i] == 0) continue;
                    var row = W.AsSpan(i * Out, Out);
                    Four(x0[i], x1[i], x2[i], x3[i], row, y0, y1, y2, y3);
                }
            }
            for (; at < n; at++)
            {
                var xt = x.Slice(at * In, In);
                var yt = y.Slice(at * Out, Out);
                for (int i = 0; i < In; i++) if (xt[i] != 0) Axpy(xt[i], W.AsSpan(i * Out, Out), yt);
            }
        }
    }

    private sealed class Norm
    {
        public readonly float[] W = new float[D], B = new float[D];

        public void Apply(ReadOnlySpan<float> x, Span<float> y, int n)
        {
            for (int t = 0; t < n; t++)
            {
                var xt = x.Slice(t * D, D);
                var yt = y.Slice(t * D, D);
                double mean = 0;
                for (int i = 0; i < D; i++) mean += xt[i];
                mean /= D;
                double var = 0;
                for (int i = 0; i < D; i++) { double e = xt[i] - mean; var += e * e; }
                float scale = (float)(1 / Math.Sqrt(var / D + 1e-5)), m = (float)mean;
                for (int i = 0; i < D; i++) yt[i] = (xt[i] - m) * scale * W[i] + B[i];
            }
        }
    }

    private sealed class Block
    {
        public readonly Norm N1 = new(), N2 = new();
        public readonly Layer Qkv = new(D, 3 * D, false), Out = new(D, D, false), Up = new(D, 4 * D, true), Down = new(4 * D, D, true);
    }

    private readonly float[] _cards = new float[Vocabulary.CardRows * D], _marks = new float[Vocabulary.Marks.Length * D], _powers = new float[Vocabulary.Powers.Length * 2 * D],
        _monsters = new float[Vocabulary.Monsters.Length * D], _relics = new float[Vocabulary.Relics.Length * 2 * D], _words = new float[Vocabulary.Words.Length * D],
        _kind = new float[Kinds6 * D], _optionKind = new float[Observation.Kinds * D], _pileKind = new float[PileCount * D];
    private readonly Layer _state = new(Observation.GlobalSize, D, true), _piles = new(PileCount * D, D, true), _card = new(Observation.CardSize, D, true),
        _enemy = new(Observation.EnemySize, D, true), _option = new(Observation.OptionSize, D, true), _aboutCard = new(D, D, false), _aboutEnemy = new(D, D, false),
        _score1 = new(2 * D, D, true), _score2 = new(D, 1, true), _judge = new(D, 2 * D, true), _value = new(2 * D, Bins, true), _win = new(2 * D, 1, true);
    private readonly Block[] _blocks = Enumerable.Range(0, Layers).Select(_ => new Block()).ToArray();
    private readonly Norm _norm = new();

    // Working space, grown when a decision has more places than any before.
    private float[] _x = [], _h = [], _qkv = [], _att = [], _big = [], _cardsOut = [], _enemiesOut = [], _owned = [], _about = [];
    private readonly float[] _pooled = new float[PileCount * D], _stateIn = new float[D], _pair = new float[2 * D], _s1 = new float[D], _s2 = new float[1], _j = new float[2 * D], _logits = new float[Bins], _w = new float[1];
    private float[] _weights = new float[64];

    public float[] Scores { get; private set; } = new float[128];
    public float Value { get; private set; }
    public float WinChance { get; private set; }

    private IEnumerable<float[]> Parts()
    {
        foreach (var t in new[] { _cards, _marks, _powers, _monsters, _relics, _words, _kind, _optionKind, _pileKind }) yield return t;
        foreach (var layer in new[] { _state, _piles, _card, _enemy, _option, _aboutCard, _aboutEnemy }) foreach (var p in Of(layer)) yield return p;
        foreach (var b in _blocks)
        {
            yield return b.N1.W; yield return b.N1.B; yield return b.N2.W; yield return b.N2.B;
            foreach (var layer in new[] { b.Qkv, b.Out, b.Up, b.Down }) foreach (var p in Of(layer)) yield return p;
        }
        yield return _norm.W; yield return _norm.B;
        foreach (var layer in new[] { _score1, _score2, _judge, _value, _win }) foreach (var p in Of(layer)) yield return p;

        static IEnumerable<float[]> Of(Layer l) { yield return l.W; if (l.B.Length > 0) yield return l.B; }
    }

    public int Size => Parts().Sum(p => p.Length);

    public void Load(ReadOnlySpan<float> weights)
    {
        if (weights.Length != Size) throw new ArgumentException($"Expected {Size} weights, got {weights.Length}.");
        foreach (var part in Parts()) { weights[..part.Length].CopyTo(part); weights = weights[part.Length..]; }
    }

    private static void Grow(ref float[] a, int size) { if (a.Length < size) a = new float[size * 2]; }

    private Span<float> Row(float[] table, int row) => table.AsSpan(row * D, D);

    public void Run(Observation o)
    {
        int cards = o.CardIds.Count, enemies = o.EnemyIds.Count, options = o.OptionKinds.Count;
        bool fight = o.Globals[Observation.InFightAt] > 0;
        int piles = 0;
        for (int i = 0; i < o.PileCards.Count; i++) if (!(fight && o.PileKinds[i] == 4)) piles++;
        int n = 1 + options + cards + enemies + o.RelicIds.Count + o.Words.Count + piles;
        Grow(ref _x, n * D); Grow(ref _h, n * D); Grow(ref _qkv, n * 3 * D); Grow(ref _att, n * D); Grow(ref _big, n * 4 * D);
        Grow(ref _cardsOut, Math.Max(1, cards) * D); Grow(ref _enemiesOut, Math.Max(1, enemies) * D); Grow(ref _owned, (1 + enemies) * D);
        Grow(ref _about, D); Grow(ref _weights, n);
        if (Scores.Length < options) Scores = new float[options * 2];
        var x = _x.AsSpan(0, n * D);
        x.Clear();

        // The powers of the player (0) and of each enemy (1 + n).
        var owned = _owned.AsSpan(0, (1 + enemies) * D);
        owned.Clear();
        for (int i = 0; i < o.PowerIds.Count; i++)
        {
            var to = owned.Slice(o.PowerOwners[i] * D, D);
            int row = o.PowerIds[i] * 2 * D;
            Axpy(1, _powers.AsSpan(row, D), to);
            Axpy(o.PowerAmounts[i], _powers.AsSpan(row + D, D), to);
        }

        // The state: what is seen overall, the player's powers, the five piles at a glance.
        Array.Clear(_pooled);
        for (int i = 0; i < o.PileCards.Count; i++)
        {
            var pile = _pooled.AsSpan(o.PileKinds[i] * D, D);
            Axpy(0.2f, Row(_cards, o.PileCards[i]), pile);
            if (o.PileMarks[i] > 0) Axpy(0.2f, Row(_marks, o.PileMarks[i]), pile);
        }
        var state = x[..D];
        _state.Apply(o.Globals, state, 1);
        Axpy(1, owned[..D], state);
        _piles.Apply(_pooled, state, 1, add: true);
        Axpy(1, _kind.AsSpan(0, D), state);

        // Cards and potions, enemies: kept apart, since options refer to them.
        var c = _cardsOut.AsSpan(0, cards * D);
        _card.Apply(CollectionsMarshal.AsSpan(o.CardData), c, cards);
        for (int i = 0; i < cards; i++)
        {
            var ci = c.Slice(i * D, D);
            Axpy(1, Row(_cards, o.CardIds[i]), ci);
            if (o.CardMarks[i] > 0) Axpy(1, Row(_marks, o.CardMarks[i]), ci);
        }
        var m = _enemiesOut.AsSpan(0, enemies * D);
        _enemy.Apply(CollectionsMarshal.AsSpan(o.EnemyData), m, enemies);
        for (int i = 0; i < enemies; i++)
        {
            var mi = m.Slice(i * D, D);
            Axpy(1, Row(_monsters, o.EnemyIds[i]), mi);
            Axpy(1, owned.Slice((1 + i) * D, D), mi);
        }

        // Options, right behind the state.
        var opts = x.Slice(D, options * D);
        _option.Apply(CollectionsMarshal.AsSpan(o.OptionData), opts, options);
        for (int i = 0; i < options; i++)
        {
            var oi = opts.Slice(i * D, D);
            Axpy(1, Row(_optionKind, o.OptionKinds[i]), oi);
            if (o.OptionWords[i] > 0) Axpy(1, Row(_words, o.OptionWords[i]), oi);
            if (o.OptionRelics[i] > 0) Axpy(1, _relics.AsSpan(o.OptionRelics[i] * 2 * D, D), oi);
            if (o.OptionEnemies[i] >= 0) { _aboutEnemy.Apply(m.Slice(o.OptionEnemies[i] * D, D), _about, 1); Axpy(1, _about.AsSpan(0, D), oi); }
        }
        for (int i = 0; i < o.LinkCards.Count; i++)
        {
            _aboutCard.Apply(c.Slice(o.LinkCards[i] * D, D), _about, 1);
            Axpy(1, _about.AsSpan(0, D), opts.Slice(o.LinkOptions[i] * D, D));
        }
        for (int i = 0; i < options; i++) Axpy(1, _kind.AsSpan(D, D), opts.Slice(i * D, D));

        int at = 1 + options;
        for (int i = 0; i < cards; i++, at++) { var p = x.Slice(at * D, D); c.Slice(i * D, D).CopyTo(p); Axpy(1, _kind.AsSpan(2 * D, D), p); }
        for (int i = 0; i < enemies; i++, at++) { var p = x.Slice(at * D, D); m.Slice(i * D, D).CopyTo(p); Axpy(1, _kind.AsSpan(3 * D, D), p); }
        for (int i = 0; i < o.RelicIds.Count; i++, at++)
        {
            var p = x.Slice(at * D, D);
            int row = o.RelicIds[i] * 2 * D;
            _relics.AsSpan(row, D).CopyTo(p);
            Axpy(o.RelicAmounts[i], _relics.AsSpan(row + D, D), p);
            Axpy(1, _kind.AsSpan(4 * D, D), p);
        }
        for (int i = 0; i < o.Words.Count; i++, at++) { var p = x.Slice(at * D, D); Row(_words, o.Words[i]).CopyTo(p); Axpy(1, _kind.AsSpan(5 * D, D), p); }
        // During a fight the whole deck is only part of the state; its cards are already in the hand and the piles.
        for (int i = 0; i < o.PileCards.Count; i++)
        {
            if (fight && o.PileKinds[i] == 4) continue;
            var p = x.Slice(at++ * D, D);
            Row(_cards, o.PileCards[i]).CopyTo(p);
            if (o.PileMarks[i] > 0) Axpy(1, Row(_marks, o.PileMarks[i]), p);
            Axpy(1, Row(_pileKind, o.PileKinds[i]), p);
        }

        var h = _h.AsSpan(0, n * D);
        foreach (var b in _blocks)
        {
            b.N1.Apply(x, h, n);
            var qkv = _qkv.AsSpan(0, n * 3 * D);
            b.Qkv.Apply(h, qkv, n);
            Attend(qkv, _att.AsSpan(0, n * D), n);
            b.Out.Apply(_att.AsSpan(0, n * D), x, n, add: true);
            b.N2.Apply(x, h, n);
            var big = _big.AsSpan(0, n * 4 * D);
            b.Up.Apply(h, big, n);
            Gelu(big);
            b.Down.Apply(big, x, n, add: true);
        }
        _norm.Apply(x, h, n);

        var s = h[..D];
        s.CopyTo(_pair.AsSpan(D, D));
        for (int i = 0; i < options; i++)
        {
            h.Slice((1 + i) * D, D).CopyTo(_pair);
            _score1.Apply(_pair, _s1, 1);
            Gelu(_s1);
            _score2.Apply(_s1, _s2, 1);
            Scores[i] = _s2[0];
        }
        _judge.Apply(s, _j, 1);
        Gelu(_j);
        _value.Apply(_j, _logits, 1);
        float most = _logits.Max(), total = 0, value = 0;
        for (int k = 0; k < Bins; k++)
        {
            float e = MathF.Exp(_logits[k] - most);
            total += e;
            value += e * (Low + (High - Low) * k / (Bins - 1));
        }
        Value = value / total;
        _win.Apply(_j, _w, 1);
        WinChance = 1 / (1 + MathF.Exp(-_w[0]));
    }

    /// <summary>Every place looks at every other, in eight heads of 32 numbers each.</summary>
    private void Attend(ReadOnlySpan<float> qkv, Span<float> y, int n)
    {
        var weights = _weights.AsSpan(0, n);
        float scale = 1 / MathF.Sqrt(HeadSize);
        y.Clear();
        for (int head = 0; head < Heads; head++)
        {
            int qAt = head * HeadSize, kAt = D + head * HeadSize, vAt = 2 * D + head * HeadSize;
            for (int t = 0; t < n; t++)
            {
                var q = qkv.Slice(t * 3 * D + qAt, HeadSize);
                float most = float.NegativeInfinity;
                for (int u = 0; u < n; u++)
                {
                    float dot = Dot(q, qkv.Slice(u * 3 * D + kAt, HeadSize)) * scale;
                    weights[u] = dot;
                    if (dot > most) most = dot;
                }
                float total = 0;
                for (int u = 0; u < n; u++) { weights[u] = MathF.Exp(weights[u] - most); total += weights[u]; }
                var yt = y.Slice(t * D + qAt, HeadSize);
                for (int u = 0; u < n; u++) Axpy(weights[u] / total, qkv.Slice(u * 3 * D + vAt, HeadSize), yt);
            }
        }
    }

    /// <summary>The exact GELU, x/2 (1 + erf(x/√2)), as PyTorch uses by default.</summary>
    private static void Gelu(Span<float> y)
    {
        for (int i = 0; i < y.Length; i++) y[i] = (float)(0.5 * y[i] * (1 + Erf(y[i] * 0.7071067811865476)));
    }

    /// <summary>erf to about 1e-7, enough for floats (Abramowitz and Stegun 7.1.26 is too rough; this is W. J. Cody's split).</summary>
    private static double Erf(double x)
    {
        double ax = Math.Abs(x);
        if (ax < 0.5)
        {
            double z = x * x;
            double num = ((((1.85777706184603153e-1 * z + 3.16112374387056560) * z + 1.13864154151050156e2) * z + 3.77485237685302021e2) * z + 3.20937758913846947e3);
            double den = ((((z + 2.36012909523441209e1) * z + 2.44024637934444173e2) * z + 1.28261652607737228e3) * z + 2.84423683343917062e3);
            return x * num / den;
        }
        double r;
        if (ax < 4)
        {
            double num = (((((((5.64188496988670089e-1 * ax + 8.88314979438837594) * ax + 6.61191906371416295e1) * ax + 2.98635138197400131e2) * ax + 8.81952221241769090e2) * ax + 1.71204761263407058e3) * ax + 2.05107837782607147e3) * ax + 1.23033935479799725e3);
            double den = (((((((ax + 1.57449261107098347e1) * ax + 1.17693950891312499e2) * ax + 5.37181101862009858e2) * ax + 1.62138957456669019e3) * ax + 3.29079923573345963e3) * ax + 4.36261909014324716e3) * ax + 3.43936767414372164e3) * ax + 1.23033935480374942e3;
            r = Math.Exp(-ax * ax) * num / den;
        }
        else
        {
            double z = 1 / (ax * ax);
            double num = ((((1.63153871373020978e-2 * z + 3.05326634961232344e-1) * z + 3.60344899949804439e-1) * z + 1.25781726111229246e-1) * z + 1.60837851487422766e-2) * z + 6.58749161529837803e-4;
            double den = ((((z + 2.56852019228982242) * z + 1.87295284992346725) * z + 5.27905102951428412e-1) * z + 6.05183413124413191e-2) * z + 2.33520497626869185e-3;
            r = Math.Exp(-ax * ax) / ax * (0.5641895835477563 - z * num / den);
        }
        return x < 0 ? r - 1 : 1 - r;
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var va = MemoryMarshal.Cast<float, Vector<float>>(a);
        var vb = MemoryMarshal.Cast<float, Vector<float>>(b);
        var sum = Vector<float>.Zero;
        for (int i = 0; i < va.Length; i++) sum += va[i] * vb[i];
        float total = Vector.Sum(sum);
        for (int i = va.Length * Vector<float>.Count; i < a.Length; i++) total += a[i] * b[i];
        return total;
    }

    private static void Axpy(float a, ReadOnlySpan<float> x, Span<float> y)
    {
        var vx = MemoryMarshal.Cast<float, Vector<float>>(x);
        var vy = MemoryMarshal.Cast<float, Vector<float>>(y[..x.Length]);
        var va = new Vector<float>(a);
        for (int i = 0; i < vx.Length; i++) vy[i] += va * vx[i];
        for (int i = vx.Length * Vector<float>.Count; i < x.Length; i++) y[i] += a * x[i];
    }

    private static void Four(float a, float b, float c, float d, ReadOnlySpan<float> row, Span<float> y0, Span<float> y1, Span<float> y2, Span<float> y3)
    {
        var vr = MemoryMarshal.Cast<float, Vector<float>>(row);
        var v0 = MemoryMarshal.Cast<float, Vector<float>>(y0); var v1 = MemoryMarshal.Cast<float, Vector<float>>(y1);
        var v2 = MemoryMarshal.Cast<float, Vector<float>>(y2); var v3 = MemoryMarshal.Cast<float, Vector<float>>(y3);
        Vector<float> va = new(a), vb = new(b), vc = new(c), vd = new(d);
        for (int i = 0; i < vr.Length; i++)
        {
            var r = vr[i];
            v0[i] += va * r; v1[i] += vb * r; v2[i] += vc * r; v3[i] += vd * r;
        }
        for (int i = vr.Length * Vector<float>.Count; i < row.Length; i++) { y0[i] += a * row[i]; y1[i] += b * row[i]; y2[i] += c * row[i]; y3[i] += d * row[i]; }
    }
}

/// <summary>Regent's design or the bigger one, whichever the weights fit: the number of weights tells them apart.</summary>
public sealed class EitherNet : IScorer
{
    private readonly Net _small = new();
    private CardNet? _big;
    private IScorer _now;

    public EitherNet() => _now = _small;

    /// <summary>The number of weights of regent's design, which the trainer is told at the start.</summary>
    public int Size => _small.Size;

    public void Load(ReadOnlySpan<float> weights)
    {
        if (weights.Length == _small.Size) { _small.Load(weights); _now = _small; return; }
        _big ??= new CardNet();
        if (weights.Length != _big.Size) throw new ArgumentException($"Expected {_small.Size} weights (regent's design) or {_big.Size} (card by card), got {weights.Length}.");
        _big.Load(weights);
        _now = _big;
    }

    public void Run(Observation o) => _now.Run(o);
    public float[] Scores => _now.Scores;
    public float Value => _now.Value;
    public float WinChance => _now.WinChance;
}
