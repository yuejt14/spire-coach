using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.HoverTips;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SimHost;

/// <summary>
/// A decision as numbers, in a fight or between fights. It holds only what a player can see on screen:
/// piles are unordered, an enemy's plan is just the intent it shows, and hidden map or event contents stay hidden.
/// </summary>
public sealed class Observation
{
    private const int FightGlobals = 23, RunGlobals = 13;
    public const int GlobalSize = FightGlobals + RunGlobals + MapView.Size, CardSize = 32, EnemySize = 24, MaxCandidates = 40;
    /// <summary>Where in the globals it says whether this is a fight.</summary>
    public const int InFightAt = FightGlobals;
    public const int FightKinds = 5, Kinds = FightKinds + 16;
    private const int PathData = 8, DigData = PathData + MapView.Size;
    public const int OptionSize = DigData + 8;
    private static readonly string[] DigItems = ["Relic", "Potion", "CardReward", "Curse", "Gold"];
    private static readonly AccessTools.FieldRef<SpecialCardReward, CardModel> SpecialCard = AccessTools.FieldRefAccess<SpecialCardReward, CardModel>("_card");

    public readonly float[] Globals = new float[GlobalSize];
    public readonly List<int> CardIds = [], CardMarks = [], EnemyIds = [], RelicIds = [], Words = [];
    public readonly List<float> CardData = [], EnemyData = [], OptionData = [], PowerAmounts = [], RelicAmounts = [];
    public readonly List<int> PowerOwners = [], PowerIds = [];                // owner 0 is the player, 1 + n is enemy n
    public readonly List<int> PileKinds = [], PileCards = [], PileMarks = []; // draw, discard, exhaust, in play, whole deck
    public readonly List<int> OptionKinds = [], OptionWords = [], OptionRelics = [], OptionEnemies = []; // enemy -1 for none
    public readonly List<int> LinkOptions = [], LinkCards = [];               // which cards and potions an option is about

    private readonly List<CardModel> _cards = [];
    private readonly List<Creature> _enemies = [];
    private readonly List<PotionModel> _potions = [];
    private readonly MapView _map = new();

    /// <summary>A decision during a fight.</summary>
    public void Read(Decision d)
    {
        Clear();
        var me = d.Player.Creature;
        var mine = d.Player.PlayerCombatState;
        ReadRun(d.Player, true);
        if (d.Candidates != null && LiveRules.PickingFor is { } why) Words.Add(Vocabulary.OfWord(why));
        AddPowers(0, me);

        int incoming = 0;
        foreach (var enemy in d.Combat.Enemies)
        {
            if (!enemy.IsAlive) continue;
            var (total, hits) = Threat.Of(enemy, d.Combat);
            incoming += total;
            AddEnemy(enemy, total, hits);
        }

        foreach (var card in mine.Hand.Cards) AddCard(card, true, true, mine.Energy, d.Candidates != null && d.Candidates.Contains(card), d.Picked.Contains(card));
        if (d.Candidates != null)
            foreach (var card in d.Candidates)
                if (!_cards.Contains(card)) AddCard(card, true, false, mine.Energy, true, d.Picked.Contains(card));
        foreach (var potion in d.Player.Potions) AddPotion(potion);

        AddPile(0, mine.DrawPile); AddPile(1, mine.DiscardPile); AddPile(2, mine.ExhaustPile); AddPile(3, mine.PlayPile);

        foreach (var o in d.Options)
        {
            int at = AddOption((int)o.Kind, 0, 0, o.Enemy == null ? -1 : _enemies.IndexOf(o.Enemy));
            if (o.Card != null) Link(o.Card);
            if (o.Potion != null) Link(o.Potion);
            if (o.Kind is not (OptionKind.Play or OptionKind.Potion)) continue;
            var n = o.Card != null ? CardNumbers.Read(o.Card, o.Enemy) : CardNumbers.Read(o.Potion!);
            OptionData[at] = n.Damage / 10; OptionData[at + 3] = n.Block / 10;
            if (o.Enemy is { } target)
            {
                float life = Math.Max(1, target.CurrentHp + target.Block);
                OptionData[at + 1] = n.Damage >= life ? 1 : 0;
                OptionData[at + 2] = Math.Min(1, n.Damage / life);
            }
        }

        float unblocked = Math.Max(0, incoming - me.Block);
        int g = 0;
        void G(float value) => Globals[g++] = value;
        G(me.CurrentHp / 50f); G(me.CurrentHp / (float)me.MaxHp); G(me.Block / 20f);
        G(mine.Energy / 3f); G(mine.MaxEnergy / 3f); G(mine.Stars / 5f); G(Math.Min(mine.TurnNumber, 30) / 10f);
        G(mine.Hand.Cards.Count / 10f); G(mine.DrawPile.Cards.Count / 20f); G(mine.DiscardPile.Cards.Count / 20f); G(mine.ExhaustPile.Cards.Count / 10f);
        G(_enemies.Count / 5f); G(Math.Min(incoming, 200) / 20f); G(Math.Min(unblocked, 200) / 20f); G(unblocked >= me.CurrentHp ? 1 : 0); G(Math.Min(3, unblocked / Math.Max(1f, me.CurrentHp)));
        G(d.Candidates != null ? 1 : 0); G(d.MinPicksLeft / 3f); G(Math.Min(d.MaxPicksLeft, 10) / 5f); G(d.Picked.Count / 3f);
        G(_potions.Count / 3f); G(d.Room == RoomType.Elite ? 1 : 0); G(d.Room == RoomType.Boss ? 1 : 0);
    }

    /// <summary>A decision between fights.</summary>
    public void Read(RunDecision d)
    {
        Clear();
        var me = d.Player.Creature;
        ReadRun(d.Player, false);
        if (d.State.CurrentRoom is EventRoom room) Words.Add(Vocabulary.OfWord("Event " + room.ModelId!.Entry));
        if (!d.Place.StartsWith("Event ")) Words.Add(Vocabulary.OfWord(d.Place));
        if (d.Purpose != null) Words.Add(Vocabulary.OfWord(d.Purpose));
        foreach (var card in d.Chosen) AddCard(card, false, false, 0, false, true);
        foreach (var potion in d.Player.Potions) AddPotion(potion);

        foreach (var o in d.Options)
        {
            int at = AddOption(FightKinds + (int)o.Kind, 0, 0, -1);
            string? word = null;
            OptionData[at + 4] = o.Price / 100f;
            OptionData[at + 5] = o.Price / (float)Math.Max(1, d.Player.Gold);
            switch (o.Item)
            {
                case CardModel card: Offer(card); break;
                case IReadOnlyList<CardModel> bundle: foreach (var card in bundle) Offer(card); break;
                case PotionModel potion: Offer(potion); break;
                case RelicModel relic: OptionRelics[^1] = Vocabulary.Of(relic); break;
                case PotionReward reward: Offer(reward.Potion!); break;
                case RelicReward reward: OptionRelics[^1] = Vocabulary.Of(reward.Relic!); break;
                case SpecialCardReward reward: Offer(SpecialCard(reward)); word = "SpecialCardReward"; break;
                case MerchantCardEntry entry: Offer(entry.CreationResult!.Card); OptionData[at + 6] = entry.IsOnSale ? 1 : 0; break;
                case MerchantRelicEntry entry: OptionRelics[^1] = Vocabulary.Of(entry.Model!); break;
                case MerchantPotionEntry entry: Offer(entry.Model!); break;
                case EventOption option:
                    if (option.Relic != null) OptionRelics[^1] = Vocabulary.Of(option.Relic);
                    else word = option.TextKey;
                    OptionData[at + 7] = option.WillKillPlayer?.Invoke(d.Player) == true ? 1 : 0;
                    foreach (var shown in option.HoverTips.OfType<CardHoverTip>().Take(3)) Offer(shown.Card);
                    break;
                case MapPoint point:
                    word = "PATH " + point.PointType;
                    _map.Via(d.State, point, Data(at + PathData, MapView.Size));
                    break;
                case DigSpot spot:
                    OptionData[at + DigData] = spot.Big ? 1 : 0; OptionData[at + DigData + 1] = spot.Uncovers / 9f;
                    foreach (var item in spot.ItemsInSight) OptionData[at + DigData + 2 + Math.Max(0, Array.IndexOf(DigItems, item))] = 1;
                    break;
                default: word = o.Kind == RunOptionKind.CardAlternative ? o.Label.ToUpperInvariant() : o.Label; break;
            }
            if (word != null) OptionWords[^1] = Vocabulary.OfWord(word);
        }

        Globals[0] = me.CurrentHp / 50f; Globals[1] = me.CurrentHp / (float)me.MaxHp;
        if (d.Purpose != null) { Globals[16] = 1; Globals[17] = d.MinPicksLeft / 3f; Globals[18] = Math.Min(d.MaxPicksLeft, 10) / 5f; Globals[19] = d.Chosen.Count / 3f; }
        Globals[20] = _potions.Count / 3f;

        // What is offered may be a card we already described, or the game's template of a card nobody owns yet.
        void Offer(AbstractModel what)
        {
            if (what is PotionModel potion) { if (!_potions.Contains(potion)) AddPotion(potion); Link(potion); return; }
            var card = (CardModel)what;
            if (!_cards.Contains(card)) AddCard(card, false, false, 0, true, false);
            Link(card);
        }
    }

    private void Clear()
    {
        foreach (var list in new[] { CardIds, CardMarks, EnemyIds, RelicIds, Words, PowerOwners, PowerIds, PileKinds, PileCards, PileMarks, OptionKinds, OptionWords, OptionRelics, OptionEnemies, LinkOptions, LinkCards }) list.Clear();
        foreach (var list in new[] { CardData, EnemyData, OptionData, PowerAmounts, RelicAmounts }) list.Clear();
        _cards.Clear(); _enemies.Clear(); _potions.Clear(); _order.Clear();
        Array.Clear(Globals);
    }

    /// <summary>What matters for the whole run, whether or not a fight is going on.</summary>
    private void ReadRun(Player player, bool fighting)
    {
        foreach (var relic in player.Relics)
        {
            RelicIds.Add(Vocabulary.Of(relic));
            RelicAmounts.Add(relic.IsUsedUp ? -1 : relic.ShowCounter ? Squash(relic.DisplayAmount) : 0);
        }
        AddPile(4, player.Deck);
        if (player.RunState is not RunState run) return;
        int g = FightGlobals;
        void G(float value) => Globals[g++] = value;
        int open = player.MaxPotionCount - player.Potions.Count(), act = Math.Min(2, run.CurrentActIndex);
        G(fighting ? 1 : 0); G(Math.Min(player.Gold, 1500) / 200f); G(player.Creature.MaxHp / 80f);
        G(act == 0 ? 1 : 0); G(act == 1 ? 1 : 0); G(act == 2 ? 1 : 0); G(run.ActFloor / 17f); G(run.TotalFloor / 50f); G(run.AscensionLevel / 10f);
        G(player.Deck.Cards.Count / 20f); G(player.MaxPotionCount / 3f); G(open / 3f);
        bool secondBossLeft = false;
        if (run.Map != null)
        {
            _map.Here(run, Globals.AsSpan(FightGlobals + RunGlobals, MapView.Size));
            // The map shows who waits at the end of the act.
            if (run.Act.BossEncounter is { } boss) Words.Add(Vocabulary.OfWord("BOSS " + boss.Id.Entry));
            if (run.Act.HasSecondBoss && run.Act.SecondBossEncounter is { } second)
            {
                Words.Add(Vocabulary.OfWord("BOSS " + second.Id.Entry));
                secondBossLeft = run.CurrentMapPoint != run.Map.SecondBossMapPoint;
            }
        }
        G(secondBossLeft ? 1 : 0);
    }

    public static bool IsEndless(Creature enemy) => enemy.MaxHp > 100_000;

    private static float Squash(int amount) => Math.Sign(amount) * MathF.Log2(1 + Math.Abs(amount)) / 3f;

    private Span<float> Data(int at, int size) => System.Runtime.InteropServices.CollectionsMarshal.AsSpan(OptionData).Slice(at, size);

    private int AddOption(int kind, int word, int relic, int enemy)
    {
        OptionKinds.Add(kind); OptionWords.Add(word); OptionRelics.Add(relic); OptionEnemies.Add(enemy);
        int at = OptionData.Count;
        for (int i = 0; i < OptionSize; i++) OptionData.Add(0);
        return at;
    }

    // Cards and potions share one list in the order they were added; options point into it.
    private readonly Dictionary<AbstractModel, int> _order = new(ReferenceEqualityComparer.Instance);

    private void Link(AbstractModel what)
    {
        LinkOptions.Add(OptionKinds.Count - 1);
        LinkCards.Add(_order[what]);
    }

    private void AddPowers(int owner, Creature creature)
    {
        foreach (var power in creature.Powers)
        {
            if (!power.IsVisible) continue;
            PowerOwners.Add(owner);
            PowerIds.Add(Vocabulary.Of(power));
            PowerAmounts.Add(Squash(power.DisplayAmount));
        }
    }

    private void AddEnemy(Creature enemy, int total, int hits)
    {
        _enemies.Add(enemy);
        EnemyIds.Add(Vocabulary.Of(enemy.Monster!));
        AddPowers(_enemies.Count, enemy);
        int at = EnemyData.Count;
        for (int i = 0; i < EnemySize; i++) EnemyData.Add(0);
        // Some bosses jump to a billion health for a phase. Capped, with a marker of its own.
        EnemyData[at] = Math.Min(enemy.CurrentHp, 1000) / 50f; EnemyData[at + 1] = Math.Min(enemy.MaxHp, 1000) / 50f; EnemyData[at + 23] = IsEndless(enemy) ? 1 : 0; EnemyData[at + 2] = enemy.Block / 20f;
        EnemyData[at + 3] = enemy.CurrentHp / (float)Math.Max(1, enemy.MaxHp); EnemyData[at + 4] = enemy.IsHittable ? 1 : 0;
        EnemyData[at + 5] = Math.Min(total, 200) / 20f; EnemyData[at + 6] = hits / 5f; EnemyData[at + 7] = _enemies.Count / 5f;
        if (enemy.Monster!.NextMove is { } move)
            foreach (var intent in move.Intents) EnemyData[at + 8 + Math.Min((int)intent.IntentType, 14)] = 1;
    }

    private void AddCard(CardModel card, bool fighting, bool inHand, int energy, bool candidate, bool picked)
    {
        _order[card] = CardIds.Count;
        _cards.Add(card);
        CardIds.Add(Vocabulary.OfCard(card));
        CardMarks.Add(Vocabulary.OfMark(card));
        bool template = card.IsCanonical; // shown in an event text, but not anybody's card yet
        var n = template ? CardNumbers.Printed(card) : CardNumbers.Read(card, null);
        bool x = card.EnergyCost.CostsX;
        var words = card.Keywords;
        void F(float value) => CardData.Add(value);
        void B(bool value) => CardData.Add(value ? 1 : 0);
        F((x ? energy : Math.Max(0, template ? card.EnergyCost.Canonical : card.EnergyCost.GetAmountToSpend())) / 3f); B(x);
        F(card.HasStarCostX ? 0 : Math.Max(0, template ? card.CanonicalStarCost : card.GetStarCostWithModifiers()) / 5f); B(card.HasStarCostX);
        B(inHand && card.CanPlay()); B(card.IsUpgraded);
        B(card.Type == CardType.Attack); B(card.Type == CardType.Skill); B(card.Type == CardType.Power); B(card.Type == CardType.Status); B(card.Type is CardType.Curse or CardType.Quest);
        B(card.TargetType == TargetType.AnyEnemy); B(card.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy);
        F(n.Damage / 10); F(n.Block / 10); F(n.Repeat / 5); F(n.Cards / 3); F(n.Energy / 3); F(n.Stars / 3);
        B(words.Contains(CardKeyword.Exhaust)); B(words.Contains(CardKeyword.Ethereal)); B(fighting && card.ShouldRetainThisTurn); B(words.Contains(CardKeyword.Unplayable)); B(words.Contains(CardKeyword.Sly));
        B(inHand); B(candidate); B(picked); F(card.BaseReplayCount / 2f); F(0); F((int)card.Rarity / 5f);
        F((card.Enchantment?.Amount ?? 0) / 5f); F((card.Affliction?.Amount ?? 0) / 5f);
    }

    private void AddPotion(PotionModel potion)
    {
        _order[potion] = CardIds.Count;
        _potions.Add(potion);
        CardIds.Add(Vocabulary.OfPotion(potion));
        CardMarks.Add(0);
        var n = CardNumbers.Read(potion);
        int at = CardData.Count;
        for (int i = 0; i < CardSize; i++) CardData.Add(0);
        CardData[at + 4] = potion.Usage == PotionUsage.Automatic ? 0 : 1;
        CardData[at + 11] = potion.TargetType == TargetType.AnyEnemy ? 1 : 0; CardData[at + 12] = potion.TargetType == TargetType.AllEnemies ? 1 : 0;
        CardData[at + 13] = n.Damage / 10; CardData[at + 14] = n.Block / 10; CardData[at + 15] = n.Repeat / 5; CardData[at + 16] = n.Cards / 3; CardData[at + 17] = n.Energy / 3; CardData[at + 18] = n.Stars / 3;
        CardData[at + 28] = 1; CardData[at + 29] = (int)potion.Rarity / 3f;
    }

    /// <summary>Only switched off to prove that the check for hidden information would notice.</summary>
    public static bool SortPiles = true;

    private void AddPile(int kind, CardPile pile)
    {
        // Sorted, as the game itself shows piles, so the order cards will be drawn in stays secret.
        foreach (var card in SortPiles ? pile.Cards.OrderBy(Vocabulary.OfCard).ThenBy(Vocabulary.OfMark).ToList() : pile.Cards) { PileKinds.Add(kind); PileCards.Add(Vocabulary.OfCard(card)); PileMarks.Add(Vocabulary.OfMark(card)); }
    }
}
