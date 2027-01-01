using System.Text.Json.Nodes;

namespace SimHost;

/// <summary>
/// For tests only: the model plays, but at a rest site where it can heal or do something else (upgrade a card, or what a relic
/// adds there), and where its health lies in the named range, a coin decides whether it must not heal or chooses freely. When it
/// must not heal, it takes the other option it likes best. Everything else about the two cases is alike, so a difference in the
/// runs won afterwards comes from not healing. The coins depend on the run's number alone. Where a relic allows a second choice
/// at the rest site, the model heals after all; training/stats.py ("norest") leaves those rest sites out.
/// </summary>
public sealed class NoRestBrain(IScorer net, Random? sample, double low, double high, double share, int seed) : ModelBrain(net, sample)
{
    private ulong _coin = Mix((ulong)seed); // mixed first: otherwise run n + 1 would get the coins of run n, one later
    private int _tossedAt = -1;

    /// <summary>Every rest site with a coin: act, floor, health as a share of the most, whether healing was ruled out, what the model wanted, what it took, the other option it likes best, and its chance for healing.</summary>
    public readonly JsonArray Rests = [];

    public override int Pick(RunDecision d)
    {
        int pick = base.Pick(d);
        if (d.Place != "Rest site" || d.State.TotalFloor == _tossedAt) return pick; // one coin a rest site, also where a relic allows a second choice
        int heal = d.Options.FindIndex(o => o.Label == "HEAL");
        var me = d.Player.Creature;
        double health = me.CurrentHp / (double)Math.Max(1, me.MaxHp);
        if (heal < 0 || d.Options.Count < 2 || health < low || health > high) return pick;
        _tossedAt = d.State.TotalFloor;
        bool forced = Coin() < share;
        int other = -1;
        double total = 0;
        for (int i = 0; i < d.Options.Count; i++)
        {
            total += Math.Exp(Net.Scores[i] - Net.Scores[heal]);
            if (i != heal && (other < 0 || Net.Scores[i] > Net.Scores[other])) other = i;
        }
        int taken = forced && pick == heal ? other : pick; // a model that draws its choices keeps a drawn other option
        Rests.Add(new JsonArray(d.State.CurrentActIndex + 1, d.State.TotalFloor, Math.Round(health, 3), forced, d.Options[pick].Label, d.Options[taken].Label, d.Options[other].Label, Math.Round(1 / total, 5)));
        return taken;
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
