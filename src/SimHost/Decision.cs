using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rooms;

namespace SimHost;

public enum OptionKind { EndTurn, Play, Pick, StopPicking, Potion }

public readonly record struct Option(OptionKind Kind, CardModel? Card = null, Creature? Enemy = null, PotionModel? Potion = null);

/// <summary>One moment where the player has to choose, with every legal choice.</summary>
public sealed class Decision(Player player, CombatState combat)
{
    public Player Player => player;
    public CombatState Combat => combat;
    public readonly List<Option> Options = [];
    public RoomType Room => combat.Encounter.RoomType;

    // Only used while a card asks us to pick cards.
    public IReadOnlyList<CardModel>? Candidates;
    public readonly HashSet<CardModel> Picked = [];
    public int MinPicksLeft, MaxPicksLeft;
}

public interface IBrain
{
    /// <summary>Returns the index of the chosen option.</summary>
    int Pick(Decision decision);
}

public sealed class RandomBrain(int seed) : IBrain
{
    private readonly Random _random = new(seed);
    public int Pick(Decision d) => _random.Next(d.Options.Count);
}

/// <summary>The numbers printed on a card right now, as the game shows them when it is aimed.</summary>
public readonly record struct CardNumbers(float Damage, float Block, float Repeat, float Cards, float Energy, float Stars)
{
    public static CardNumbers Read(CardModel card, Creature? target)
    {
        var vars = card.DynamicVars;
        card.UpdateDynamicVarPreview(CardPreviewMode.Normal, target, vars);
        var numbers = Collect(vars);
        vars.ClearPreview();
        return numbers;
    }

    public static CardNumbers Read(PotionModel potion) => Collect(potion.DynamicVars);

    /// <summary>For a card that is only shown as an example and belongs to nobody.</summary>
    public static CardNumbers Printed(CardModel card) => Collect(card.DynamicVars);

    private static CardNumbers Collect(DynamicVarSet vars)
    {
        float damage = 0, block = 0, repeat = 0, cards = 0, energy = 0, stars = 0;
        foreach (var v in vars.Values)
        {
            switch (v)
            {
                case DamageVar or CalculatedDamageVar: damage = Math.Max(damage, (float)v.PreviewValue); break;
                case BlockVar or CalculatedBlockVar: block = Math.Max(block, (float)v.PreviewValue); break;
                case RepeatVar: repeat = (float)v.PreviewValue; break;
                case CardsVar: cards = (float)v.PreviewValue; break;
                case EnergyVar: energy = (float)v.PreviewValue; break;
                case StarsVar: stars = (float)v.PreviewValue; break;
            }
        }
        return new(damage, block, repeat, cards, energy, stars);
    }
}

public static class Threat
{
    /// <summary>Damage the enemy shows above its head: total and number of hits.</summary>
    public static (int Total, int Hits) Of(Creature enemy, CombatState combat)
    {
        int total = 0, hits = 0;
        if (enemy.Monster?.NextMove is { } move)
            foreach (var intent in move.Intents)
                if (intent is AttackIntent attack)
                {
                    total += attack.GetTotalDamage(combat.PlayerCreatures, enemy);
                    hits += Math.Max(1, attack.Repeats);
                }
        return (total, hits);
    }
}

/// <summary>A simple hand-written player, as a yardstick: kill if possible, block what is coming, otherwise hit.</summary>
public sealed class RuleBrain(int seed) : IBrain
{
    private readonly Random _random = new(seed);

    public int Pick(Decision d)
    {
        if (d.Candidates != null) return _random.Next(d.Options.Count);
        int incoming = 0;
        foreach (var e in d.Combat.Enemies) if (e.IsAlive) incoming += Threat.Of(e, d.Combat).Total;
        float need = Math.Max(0, incoming - d.Player.Creature.Block);
        int best = -1;
        double bestScore = 0;
        for (int i = 0; i < d.Options.Count; i++)
        {
            var o = d.Options[i];
            if (o.Kind == OptionKind.EndTurn) { if (best < 0) best = i; continue; }
            if (o.Kind == OptionKind.Potion)
            {
                // Potions are for hard fights and emergencies.
                bool worthIt = d.Room is RoomType.Elite or RoomType.Boss || need >= 0.4f * d.Player.Creature.CurrentHp;
                double value = worthIt ? 60 - (o.Enemy?.CurrentHp ?? 0) / 100.0 : 0;
                if (value > bestScore) { bestScore = value; best = i; }
                continue;
            }
            var card = o.Card!;
            var n = CardNumbers.Read(card, o.Enemy);
            double score = Math.Min(n.Block, need) + 3 * n.Cards + 4 * n.Energy + 2 * n.Stars;
            if (card.Type == CardType.Power) score += need < 10 ? 20 : 5;
            if (o.Enemy is { } enemy)
            {
                float life = enemy.CurrentHp + enemy.Block;
                score += 0.9 * Math.Min(n.Damage, life) + 2 * (1 - enemy.CurrentHp / (double)enemy.MaxHp);
                if (n.Damage >= life) score += 30 + Threat.Of(enemy, d.Combat).Total;
            }
            else if (n.Damage > 0) score += 0.9 * n.Damage * d.Combat.HittableEnemies.Count;
            score = (score + 0.1) / Math.Max(0.5, card.EnergyCost.GetAmountToSpend());
            if (score > bestScore) { bestScore = score; best = i; }
        }
        return best;
    }
}