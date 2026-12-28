using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SimHost;

/// <summary>
/// Gives the player a deck, relics, potions and health like those of a real run at that point of Act 1.
/// The ranges come from 30 recorded Regent runs. Relics with a one-time effect are left out:
/// what they change (deck, health) is already varied here.
/// </summary>
public sealed class RunMaker(CharacterModel hero)
{
    private static readonly string[] Neow = ["ARCANE_SCROLL", "BOOMING_CONCH", "CURSED_PEARL", "FISHING_ROD", "LARGE_CAPSULE", "LAVA_ROCK", "LEAD_PAPERWEIGHT",
        "LEAFY_POULTICE", "NEOWS_BONES", "POMANDER", "SCROLL_BOXES", "SILKEN_TRESS", "SMALL_CAPSULE", "STONE_HUMIDIFIER"];

    private readonly Dictionary<CardRarity, List<CardModel>> _cards = hero.CardPool.AllCards
        .Where(c => c.MultiplayerConstraint != CardMultiplayerConstraint.MultiplayerOnly).GroupBy(c => c.Rarity).ToDictionary(g => g.Key, g => g.ToList());
    private readonly Dictionary<RelicRarity, List<RelicModel>> _relics = ModelDb.AllRelics.Where(r => !r.HasUponPickupEffect)
        .Where(r => !ModelDb.AllCharacterRelicPools.Any(p => p != hero.RelicPool && p.AllRelicIds.Contains(r.Id))).GroupBy(r => r.Rarity).ToDictionary(g => g.Key, g => g.ToList());
    private readonly List<RelicModel> _neow = ModelDb.AllRelics.Where(r => Neow.Contains(r.Id.Entry) && !r.HasUponPickupEffect).ToList();
    private readonly Dictionary<PotionRarity, List<PotionModel>> _potions = ModelDb.AllPotions
        .Where(q => !ModelDb.AllCharacterPotionPools.Any(p => p != hero.PotionPool && p.AllPotionIds.Contains(q.Id))).GroupBy(q => q.Rarity).ToDictionary(g => g.Key, g => g.ToList());

    /// <summary>How much each card helps, by vocabulary number. Empty means cards are picked at random.</summary>
    public float[] Ratings = [];

    public static string Kind(EncounterModel e) => e.RoomType switch { RoomType.Boss => "boss", RoomType.Elite => "elite", _ => e.IsWeak ? "weak" : "regular" };

    public void Prepare(Player player, RunState state, string kind, Random random, bool randomPicks = false)
    {
        int Between(int low, int high) => random.Next(low, high + 1);
        var (cards, upgrades, removed, relics, potions, health) = kind switch
        {
            "weak" => (Between(0, 3), Between(0, 1), Between(0, 4) / 4, Between(0, 2), Between(0, 1), (0.7, 1.0)),
            "regular" => (Between(2, 9), Between(0, 2), Between(0, 2), Between(1, 4), Between(0, 2), (0.4, 1.0)),
            "elite" => (Between(4, 10), Between(0, 3), Between(0, 2), Between(1, 5), Between(0, 3), (0.3, 0.95)),
            _ => (Between(7, 12), Between(1, 4), Between(0, 2), Between(3, 7), Between(1, 3), (0.35, 0.95)),
        };

        for (int i = 0; i < removed; i++)
        {
            var basics = player.Deck.Cards.Where(c => c.Rarity == CardRarity.Basic && c.Id.Entry.StartsWith(random.Next(3) < 2 ? "STRIKE" : "DEFEND")).ToList();
            if (basics.Count > 0) player.Deck.RemoveInternal(basics[0], silent: true);
        }
        bool sensible = Ratings.Length > 0 && !randomPicks && random.NextDouble() < 0.8;
        for (int i = 0; i < cards; i++)
        {
            if (Draft(random, sensible) is not { } pick) continue;
            var card = state.CreateCard(pick, player);
            card.FloorAddedToDeck = 1;
            player.Deck.AddInternal(card, silent: true);
        }
        for (int i = 0; i < upgrades; i++)
        {
            var open = player.Deck.Cards.Where(c => c.IsUpgradable && (c.Rarity != CardRarity.Basic || random.Next(4) == 0)).ToList();
            if (open.Count == 0) continue;
            var card = open[random.Next(open.Count)];
            card.UpgradeInternal();
            card.FinalizeUpgradeInternal();
        }
        for (int i = 0; i < relics; i++)
        {
            double roll = random.NextDouble();
            var from = i == 0 ? _neow : _relics[roll < 0.46 ? RelicRarity.Common : roll < 0.77 ? RelicRarity.Uncommon : roll < 0.91 ? RelicRarity.Rare : RelicRarity.Shop];
            var relic = from[random.Next(from.Count)];
            if (player.GetRelicById(relic.Id) == null && relic.IsAllowed(state)) player.AddRelicInternal(relic.ToMutable(), silent: true);
        }
        for (int i = 0; i < potions && player.HasOpenPotionSlots; i++)
        {
            double roll = random.NextDouble();
            var from = _potions[roll < 0.65 ? PotionRarity.Common : roll < 0.9 ? PotionRarity.Uncommon : PotionRarity.Rare];
            player.AddPotionInternal(from[random.Next(from.Count)].ToMutable(), silent: true);
        }
        player.Creature.SetMaxHpInternal(Between(65, 85));
        player.Creature.SetCurrentHpInternal(Math.Ceiling(player.Creature.MaxHp * (decimal)(health.Item1 + (health.Item2 - health.Item1) * random.NextDouble())));
    }

    /// <summary>One card reward: three cards of the same kind of odds as the game, one of them taken or all skipped.</summary>
    private CardModel? Draft(Random random, bool sensible)
    {
        CardModel? best = null;
        double bestScore = sensible ? 0 : double.MinValue; // a card that makes the deck worse is skipped
        for (int i = 0; i < 3; i++)
        {
            double roll = random.NextDouble();
            var from = _cards[roll < 0.6 ? CardRarity.Common : roll < 0.95 ? CardRarity.Uncommon : CardRarity.Rare];
            var card = from[random.Next(from.Count)];
            // A little noise, because people don't all pick the same card.
            double score = sensible ? Ratings[Vocabulary.Of(card)] + 0.02 * (random.NextDouble() - 0.5) : random.NextDouble();
            if (score > bestScore) { bestScore = score; best = card; }
        }
        return best;
    }
}