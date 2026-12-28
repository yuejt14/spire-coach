using System.Runtime.InteropServices;

namespace SimHost;

/// <summary>Everything the trainer needs from a stretch of play, stored as flat arrays.</summary>
public sealed class Batch
{
    public readonly List<int> Counts = [], CardIds = [], CardMarks = [], EnemyIds = [], RelicIds = [], PowerOwners = [], PowerIds = [], PileKinds = [], PileCards = [], PileMarks = [],
        OptionKinds = [], OptionWords = [], OptionRelics = [], OptionEnemies = [], Words = [], LinkOptions = [], LinkCards = [], Actions = [];
    public readonly List<float> Globals = [], CardData = [], EnemyData = [], PowerAmounts = [], RelicAmounts = [], OptionData = [], LogProbs = [], Values = [], Advantages = [], Returns = [], WinReturns = [];

    // Only needed while a run is being played; not sent.
    private readonly List<bool> _inFight = [];
    private readonly List<float> _earned = [], _wins = [], _winChances = [];

    private static readonly Func<Batch, List<int>>[] Ints =
    [
        b => b.Counts, b => b.CardIds, b => b.CardMarks, b => b.EnemyIds, b => b.RelicIds, b => b.PowerOwners, b => b.PowerIds, b => b.PileKinds, b => b.PileCards, b => b.PileMarks,
        b => b.OptionKinds, b => b.OptionWords, b => b.OptionRelics, b => b.OptionEnemies, b => b.Words, b => b.LinkOptions, b => b.LinkCards, b => b.Actions,
    ];
    private static readonly Func<Batch, List<float>>[] Floats =
    [
        b => b.Globals, b => b.CardData, b => b.EnemyData, b => b.PowerAmounts, b => b.RelicAmounts, b => b.OptionData, b => b.LogProbs, b => b.Values, b => b.Advantages, b => b.Returns, b => b.WinReturns,
    ];

    public int Count => Actions.Count;

    public void Add(Observation o, int action, float logProb, float value, float winChance)
    {
        Globals.AddRange(o.Globals);
        Counts.AddRange([o.CardIds.Count, o.EnemyIds.Count, o.RelicIds.Count, o.PowerIds.Count, o.PileCards.Count, o.OptionKinds.Count, o.Words.Count, o.LinkCards.Count]);
        CardIds.AddRange(o.CardIds); CardMarks.AddRange(o.CardMarks); CardData.AddRange(o.CardData);
        EnemyIds.AddRange(o.EnemyIds); EnemyData.AddRange(o.EnemyData);
        RelicIds.AddRange(o.RelicIds); RelicAmounts.AddRange(o.RelicAmounts);
        PowerOwners.AddRange(o.PowerOwners); PowerIds.AddRange(o.PowerIds); PowerAmounts.AddRange(o.PowerAmounts);
        PileKinds.AddRange(o.PileKinds); PileCards.AddRange(o.PileCards); PileMarks.AddRange(o.PileMarks);
        OptionKinds.AddRange(o.OptionKinds); OptionWords.AddRange(o.OptionWords); OptionRelics.AddRange(o.OptionRelics); OptionEnemies.AddRange(o.OptionEnemies); OptionData.AddRange(o.OptionData);
        Words.AddRange(o.Words); LinkOptions.AddRange(o.LinkOptions); LinkCards.AddRange(o.LinkCards);
        Actions.Add(action); LogProbs.Add(logProb); Values.Add(value);
        _inFight.Add(o.Globals[Observation.InFightAt] != 0); _earned.Add(0); _wins.Add(0); _winChances.Add(winChance);
    }

    /// <summary>Credits the latest decision with something the run just reached.</summary>
    public void Earn(float reward, bool win)
    {
        if (_earned.Count == 0) return;
        _earned[^1] += reward;
        if (win) _wins[^1] = 1;
    }

    /// <summary>
    /// Works out how much better each decision turned out than expected (GAE, no discount).
    /// Fight moves look at the decisions right after them. Choices between fights look from one such choice to the next,
    /// so a card picked now is judged by the floors that follow, not by the next twenty card plays.
    /// </summary>
    /// <param name="value">What the model expects from here on, or 0 if the run is over.</param>
    public void Finish(float value, float winChance, float lambda)
    {
        int count = Count;
        var advantages = new float[count];
        var returns = new float[count];
        var winReturns = new float[count];
        Chain(Values, _earned, value, advantages, returns);
        Chain(_winChances, _wins, winChance, new float[count], winReturns);
        Advantages.AddRange(advantages); Returns.AddRange(returns); WinReturns.AddRange(winReturns);

        void Chain(List<float> expected, List<float> earned, float end, float[] better, float[] total)
        {
            float next = end, ahead = 0;           // the very next decision
            float nextRun = end, aheadRun = 0, since = 0; // the next choice between fights
            for (int i = count - 1; i >= 0; i--)
            {
                ahead = earned[i] + next - expected[i] + lambda * ahead;
                next = expected[i];
                since += earned[i];
                if (_inFight[i]) better[i] = ahead;
                else
                {
                    aheadRun = since + nextRun - expected[i] + lambda * aheadRun;
                    nextRun = expected[i];
                    since = 0;
                    better[i] = aheadRun;
                }
                total[i] = better[i] + expected[i];
            }
        }
    }

    public void Append(Batch more)
    {
        foreach (var list in Ints) list(this).AddRange(list(more));
        foreach (var list in Floats) list(this).AddRange(list(more));
    }

    // The order is part of the contract with training/worker.py.
    public void Write(BinaryWriter to)
    {
        foreach (var list in Ints) Block(to, list(this));
        foreach (var list in Floats) Block(to, list(this));
    }

    public static void Block<T>(BinaryWriter to, List<T> list) where T : unmanaged
    {
        var bytes = MemoryMarshal.AsBytes(CollectionsMarshal.AsSpan(list));
        to.Write(bytes.Length);
        to.Write(bytes);
    }
}
