using System.Text.Json.Nodes;

namespace SimHost;

/// <summary>
/// For tests only: the model plays, but when one of the named cards is offered as a card reward, a coin decides whether it has to
/// take that card or chooses freely. Everything else about the two cases is alike, so a difference in the runs won afterwards comes
/// from the card. The coins depend on the run's number alone. See "taken" in training/stats.py
/// </summary>
public sealed class TakingBrain(IScorer net, Random? sample, IReadOnlySet<string> cards, double share, int seed) : ModelBrain(net, sample)
{
    private ulong _coin = Mix((ulong)seed); // mixed first: otherwise run n + 1 would get the coins of run n, one later

    /// <summary>Every offer of a named card: act, floor, card, whether it was forced, what the model wanted, and its chance for the card.</summary>
    public readonly JsonArray Offers = [];

    /// <summary>For each card: how often it was played, and how often a turn was ended although it could have been played.</summary>
    private readonly Dictionary<string, int[]> _used = [];

    public JsonObject Used => new(_used.OrderBy(u => u.Key).Select(u => KeyValuePair.Create(u.Key, (JsonNode?)new JsonArray(u.Value[0], u.Value[1]))));

    public override int Pick(Decision d)
    {
        int pick = base.Pick(d);
        if (d.Options[pick] is { Kind: OptionKind.Play, Card: { } card }) Count(card.Id.Entry, 0);
        else if (d.Options[pick].Kind == OptionKind.EndTurn)
            foreach (var left in d.Options.Where(o => o.Kind == OptionKind.Play).Select(o => o.Card!).Distinct()) Count(left.Id.Entry, 1);
        return pick;
    }

    public override int Pick(RunDecision d)
    {
        int pick = base.Pick(d);
        if (d.Place != "Card reward") return pick;
        var named = Enumerable.Range(0, d.Options.Count).Where(i => d.Options[i].Kind == RunOptionKind.Card && cards.Contains(d.Options[i].Label)).ToList();
        if (named.Count == 0) return pick;
        int offered = named[(int)(Coin() * named.Count)];
        bool forced = Coin() < share;
        double total = 0;
        for (int i = 0; i < d.Options.Count; i++) total += Math.Exp(Net.Scores[i] - Net.Scores[offered]);
        Offers.Add(new JsonArray(d.State.CurrentActIndex + 1, d.State.TotalFloor, d.Options[offered].Label, forced, d.Options[pick].Label, Math.Round(1 / total, 5)));
        return forced ? offered : pick;
    }

    private void Count(string card, int what)
    {
        if (!_used.TryGetValue(card, out var counts)) _used[card] = counts = new int[2];
        counts[what]++;
    }

    /// <summary>SplitMix64. The runs' numbers follow each other, and the first draws of new Random(n) and new Random(n + 1) are related.</summary>
    private double Coin()
    {
        _coin += 0x9E3779B97F4A7C15;
        return (Mix(_coin) >> 11) / (double)(1UL << 53);
    }

    private static ulong Mix(ulong z)
    {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }
}
