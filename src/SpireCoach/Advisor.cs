using System.Collections;
using System.Reflection;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SimHost;

namespace SpireCoach;

/// <summary>One choice, how strongly the model prefers it, and the game's own objects behind it. Same counts equal ones, such as two Defends.</summary>
public sealed record Tip(string Label, float Chance, Option? Fight, RunOption? Between, int Same = 1);

/// <summary>What the model says about the decision on screen: its favourite first. All holds every single option, so that each can carry its chance.</summary>
public sealed record Advice(string Place, string Where, IReadOnlyList<Tip> Tips, IReadOnlyList<Tip> All, float WinChance, string Key);

/// <summary>
/// Finds the decision the player faces right now and asks the model about it. It builds the same decision as the game without
/// graphics does in training (SimHost's Fight.cs and FullRun.cs), from the real game's state and its open screen.
/// It only reads the game; AutoPlay.cs is the only part that chooses anything, and only while the player lets it.
/// </summary>
public sealed class Advisor(IScorer net)
{
    private const BindingFlags Any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
    private readonly Observation _seen = new();
    private string? _key;
    private Advice? _advice;

    /// <summary>Things the game refused to hand over (some relics stop a purchase): they are no longer offered, as in training.</summary>
    public readonly HashSet<object> Refused = new(ReferenceEqualityComparer.Instance);

    /// <summary>The only thing that can be done, when there is nothing to choose.</summary>
    public Tip? Forced { get; private set; }

    /// <summary>Another screen, such as the deck, lies over the decision.</summary>
    public bool Covered { get; private set; }

    public static T? Peek<T>(object owner, string name) => Field<T>(owner, name);

    /// <summary>One decision: in a fight (Fight) or between fights (Between), with a text for every option.</summary>
    private sealed record Pending(string Place, Decision? Fight, RunDecision? Between, List<string> Labels);

    private static RunManager Run => RunManager.Instance;

    /// <summary>The advice for what is on screen now, or null when there is nothing to decide. Worked out again only when something changed.</summary>
    public Advice? Look()
    {
        Forced = null;
        Covered = false;
        if (Run?.DebugOnlyGetState() is not RunState state || state.Players.Count == 0) return Clear();
        var me = LocalContext.GetMe(state.Players);
        if (me == null || !me.Creature.IsAlive) return Clear();
        var pending = Find(me, state, out bool keep);
        Covered = keep || NCapstoneContainer.Instance is { InUse: true } || NModalContainer.Instance?.OpenModal != null
            || NGame.Instance is { InspectCardScreen.Visible: true } or { InspectRelicScreen.Visible: true };
        if (keep) return _advice;
        if (pending is { Labels.Count: 1 }) Forced = Tips(pending, [1f])[0];
        if (pending == null || pending.Labels.Count < 2) return Clear();
        string key = pending.Place + "|" + string.Join("|", pending.Labels) + "|" + Snapshot(me);
        if (key == _key) return _advice;
        _key = key;
        if (pending.Fight != null) _seen.Read(pending.Fight); else _seen.Read(pending.Between!);
        net.Run(_seen);
        int n = pending.Labels.Count;
        var scores = net.Scores;
        float best = scores.Take(n).Max();
        var weights = scores.Take(n).Select(s => MathF.Exp(s - best)).ToArray();
        // Equal choices (two Defends) count once, so that they don't take chance away from each other.
        float total = pending.Labels.Select((label, i) => (label, i)).GroupBy(x => x.label).Sum(g => g.Max(x => weights[x.i]));
        var all = Tips(pending, weights.Select(w => w / total).ToArray()).OrderByDescending(t => t.Chance).ToList();
        var tips = all.GroupBy(t => t.Label).Select(g => g.First() with { Same = g.Count() }).ToList();
        string where = $"Act {state.CurrentActIndex + 1} · Floor {state.TotalFloor}";
        if (pending.Fight != null && me.PlayerCombatState is { } mine) where += $" · Turn {mine.TurnNumber} · Energy {mine.Energy}";
        return _advice = new Advice(pending.Place, where, tips, all, net.WinChance, key);
    }

    private static List<Tip> Tips(Pending pending, float[] chances) => pending.Labels
        .Select((label, i) => new Tip(label, chances[i], pending.Fight?.Options[i], pending.Between?.Options[i])).ToList();

    private Advice? Clear() { _key = null; return _advice = null; }

    /// <summary>Numbers that change the advice without changing the options, such as health or energy.</summary>
    public static string Snapshot(Player me)
    {
        var c = me.Creature;
        string s = $"{c.CurrentHp}/{c.MaxHp}/{c.Block}/{me.Gold}/{me.Potions.Count()}";
        if (me.PlayerCombatState is { } mine && CombatManager.Instance.IsInProgress)
        {
            s += $"/{mine.Energy}/{mine.Stars}/{mine.TurnNumber}/{mine.Hand.Cards.Count}/{mine.DrawPile.Cards.Count}/{mine.DiscardPile.Cards.Count}";
            if (CombatManager.Instance.DebugOnlyGetState() is { } combat)
                foreach (var e in combat.Enemies) s += $"/{e.CurrentHp}.{e.Block}.{e.Powers.Count()}";
        }
        return s;
    }

    // ---- which decision is on screen ----

    private Pending? Find(Player me, RunState state, out bool keep)
    {
        keep = false;
        bool fighting = CombatManager.Instance.IsInProgress && CombatManager.Instance.DebugOnlyGetState() != null;
        if (NMapScreen.Instance is { IsOpen: true } map)
        {
            if (!fighting && map is { IsTravelEnabled: true, IsTraveling: false }) return Map(me, state);
            keep = true; // only having a look at the map
            return null;
        }
        switch (Buttons.Overlay)
        {
            case null: break;
            case NCardRewardSelectionScreen s: return CardReward(me, state, s);
            case NChooseACardSelectionScreen s:
                return Picking(me, state, fighting, Field<IReadOnlyList<CardModel>>(s, "_cards") ?? [], [], Field<bool>(s, "_canSkip") ? 0 : 1, 1);
            case NCardGridSelectionScreen s:
            {
                var prefs = Field<CardSelectorPrefs>(s, "_prefs");
                var picked = Field<IEnumerable>(s, "_selectedCards")?.OfType<CardModel>().ToList() ?? [];
                return Picking(me, state, fighting, s is NCombatPileCardSelectScreen ? FromPile(s) : Field<IReadOnlyList<CardModel>>(s, "_cards") ?? [], picked, prefs.MinSelect, prefs.MaxSelect);
            }
            case NChooseABundleSelectionScreen s:
            {
                var bundles = Field<IReadOnlyList<IReadOnlyList<CardModel>>>(s, "_bundles") ?? [];
                var options = bundles.Select(b => new RunOption(RunOptionKind.Bundle, string.Join("+", b.Select(c => c.Id.Entry)), b)).ToList();
                return Between(me, state, "Pick a bundle", options);
            }
            case NChooseARelicSelection s:
            {
                var relics = Field<IReadOnlyList<RelicModel>>(s, "_relics") ?? [];
                return Between(me, state, "Pick a relic", relics.Select(r => new RunOption(RunOptionKind.Relic, r.Id.Entry, r)).ToList());
            }
            case NRewardsScreen s: return Rewards(me, state, s);
            case NCrystalSphereScreen s when Field<CrystalSphereMinigame>(s, "_entity") is { } game: return Dig(me, state, game);
            default: keep = true; return null; // a screen to look at, such as the deck: the advice stays as it was
        }

        if (fighting)
        {
            var hand = NPlayerHand.Instance;
            if (hand is { IsInCardSelection: true }) return HandPicking(me, hand);
            return Turn(me);
        }
        switch (state.CurrentRoom)
        {
            case EventRoom: return Event(me, state);
            case RestSiteRoom rest:
            {
                var options = new List<RunOption>();
                for (int i = 0; i < rest.Options.Count; i++)
                    if (rest.Options[i].IsEnabled) options.Add(new(RunOptionKind.Rest, rest.Options[i].OptionId, i));
                return Between(me, state, "Rest site", options);
            }
            case MerchantRoom shop when NMerchantRoom.Instance?.Inventory is { IsOpen: true }: return Shop(me, state, shop.GetLocalInventory());
            // Only once the chest is open: before that the player can't see what is in it.
            case TreasureRoom when Run.TreasureRoomRelicSynchronizer.CurrentRelics is { Count: > 0 } relics && NRun.Instance?.TreasureRoom is { } chest && Field<bool>(chest, "_hasChestBeenOpened"):
                return Between(me, state, "Chest", relics.Select(r => new RunOption(RunOptionKind.ChestRelic, r.Id.Entry, r)).Append(new(RunOptionKind.Leave, "leave")).ToList());
        }
        return null;
    }

    // ---- fights: the same options as Fight.cs ----

    private static Pending? Turn(Player me)
    {
        var combat = CombatManager.Instance.DebugOnlyGetState()!;
        var mine = me.PlayerCombatState;
        if (mine == null || mine.Phase != PlayerTurnPhase.Play || CombatManager.Instance.PlayerActionsDisabled) return null;
        var d = new Decision(me, combat);
        foreach (var card in mine.Hand.Cards)
        {
            if (!card.CanPlay()) continue;
            if (card.TargetType == TargetType.AnyEnemy)
            {
                foreach (var enemy in combat.HittableEnemies)
                    if (card.CanPlayTargeting(enemy)) d.Options.Add(new Option(OptionKind.Play, card, enemy));
            }
            else if (card.CanPlayTargeting(null)) d.Options.Add(new Option(OptionKind.Play, card));
        }
        if (me.CanUseOrRemovePotions)
            foreach (var potion in me.Potions)
            {
                if (potion.IsQueued || potion.Usage is not (PotionUsage.CombatOnly or PotionUsage.AnyTime) || !potion.PassesCustomUsabilityCheck) continue;
                if (potion.TargetType == TargetType.AnyEnemy)
                {
                    foreach (var enemy in combat.HittableEnemies)
                        if (potion.IsValidTarget(enemy)) d.Options.Add(new Option(OptionKind.Potion, null, enemy, potion));
                }
                else d.Options.Add(new Option(OptionKind.Potion, null, null, potion));
            }
        d.Options.Add(new Option(OptionKind.EndTurn));
        return new Pending("Fight", d, null, d.Options.Select(Label).ToList());
    }

    /// <summary>A card that asks to pick cards from the hand (the hand turns into a selection).</summary>
    private static Pending? HandPicking(Player me, NPlayerHand hand)
    {
        var mine = me.PlayerCombatState;
        if (mine == null) return null;
        var prefs = Field<CardSelectorPrefs>(hand, "_prefs");
        var filter = Field<Delegate>(hand, "_currentSelectionFilter");
        var picked = (Field<IEnumerable>(hand, "_selectedCards")?.Cast<object>() ?? []).Select(AsCard).OfType<CardModel>().ToList();
        var cards = mine.Hand.Cards.Where(c => filter == null || filter.DynamicInvoke(c) is true).Concat(picked).Distinct().ToList();
        return FightPicking(me, cards, picked, prefs.MinSelect, prefs.MaxSelect);
    }

    /// <summary>
    /// The screen for a draw, discard or exhaust pile has no list of its own: it reads the pile. The order is the one the game uses in
    /// training (CardSelectCmd.FromCombatPile): the draw pile sorted by rarity and name, so that its real order stays hidden.
    /// </summary>
    private static List<CardModel> FromPile(NCardGridSelectionScreen screen)
    {
        if (Field<CardPile>(screen, "_pile") is not { } pile) return [];
        var filter = Field<Func<CardModel, bool>>(screen, "_filter");
        var cards = pile.Cards.Where(c => filter == null || filter(c));
        return (pile.Type == PileType.Draw ? cards.OrderBy(c => c.Rarity).ThenBy(c => c.Id) : cards).ToList();
    }

    private static Pending? Picking(Player me, RunState state, bool fighting, IReadOnlyList<CardModel> cards, List<CardModel> picked, int min, int max)
    {
        if (cards.Count == 0) return null;
        if (fighting) return FightPicking(me, cards, picked, min, max);
        int most = Math.Min(max, cards.Count), least = Math.Min(min, most);
        if (picked.Count >= most) return null;
        var options = cards.Where(c => !picked.Contains(c)).Select(c => new RunOption(RunOptionKind.PickCard, c.Id.Entry, c)).ToList();
        if (picked.Count >= least) options.Add(new(RunOptionKind.StopPicking, "stop"));
        var d = new RunDecision(me, state, "Picking cards", options)
        {
            Purpose = LiveRules.PickingFor ?? "?", Chosen = picked, MinPicksLeft = Math.Max(0, least - picked.Count), MaxPicksLeft = most - picked.Count,
        };
        return new Pending("Picking cards", null, d, options.Select(o => Label(o, state)).ToList());
    }

    /// <summary>The same as Fight.GetSelectedCards: cards picked during a fight are decisions of the fight.</summary>
    private static Pending? FightPicking(Player me, IReadOnlyList<CardModel> cards, List<CardModel> picked, int min, int max)
    {
        int most = Math.Min(max, cards.Count), least = Math.Min(min, most);
        if (cards.Count == 0 || picked.Count >= most) return null;
        var d = new Decision(me, CombatManager.Instance.DebugOnlyGetState()!) { Candidates = cards.Take(Observation.MaxCandidates).ToList() };
        foreach (var card in picked) d.Picked.Add(card);
        foreach (var card in d.Candidates) if (!d.Picked.Contains(card)) d.Options.Add(new Option(OptionKind.Pick, card));
        if (picked.Count >= least) d.Options.Add(new Option(OptionKind.StopPicking));
        d.MinPicksLeft = Math.Max(0, least - picked.Count);
        d.MaxPicksLeft = most - picked.Count;
        return new Pending("Picking cards", d, null, d.Options.Select(Label).ToList());
    }

    // ---- between fights: the same options as FullRun.cs ----

    private static Pending Between(Player me, RunState state, string place, List<RunOption> options) =>
        new(place, null, new RunDecision(me, state, place, options), options.Select(o => Label(o, state)).ToList());

    private static Pending? CardReward(Player me, RunState state, NCardRewardSelectionScreen screen)
    {
        var cards = Field<IEnumerable>(screen, "_options")?.OfType<CardCreationResult>().ToList() ?? [];
        var alternatives = Field<IEnumerable>(screen, "_extraOptions")?.OfType<CardRewardAlternative>().ToList() ?? [];
        var options = cards.Select(c => new RunOption(RunOptionKind.Card, c.Card.Id.Entry, c.Card))
            .Concat(alternatives.Select(a => new RunOption(RunOptionKind.CardAlternative, a.OptionId, a))).ToList();
        return Between(me, state, "Card reward", options);
    }

    private Pending? Rewards(Player me, RunState state, NRewardsScreen screen)
    {
        var set = Field<RewardsSet>(screen, "_rewardsSet");
        // Gold is always taken, as in training.
        // The game keeps a skipped card reward on the screen; in training it is gone, so it is not offered again.
        var skipped = Field<IEnumerable>(screen, "_skippedRewardButtons")?.Cast<object>().ToHashSet(ReferenceEqualityComparer.Instance) ?? [];
        var left = (Field<IEnumerable>(screen, "_rewardButtons")?.Cast<object>() ?? []).Where(b => !skipped.Contains(b)).Select(b => b.GetType().GetProperty("Reward")?.GetValue(b)).OfType<Reward>()
            .Where(r => r is not GoldReward && !Refused.Contains(r)).ToList();
        var options = left.Where(r => r is not PotionReward || me.HasOpenPotionSlots)
            .Select(r => new RunOption(RunOptionKind.Reward, r switch { PotionReward p => p.Potion!.Id.Entry, RelicReward q => q.Relic!.Id.Entry, _ => r.GetType().Name }, r)).ToList();
        if (!me.HasOpenPotionSlots && left.Any(r => r is PotionReward)) { AddPotionUse(me, options); AddPotionDrop(me, options); }
        if (set == null || !set.DisallowSkipping) options.Add(new(RunOptionKind.Leave, "leave"));
        return Between(me, state, "Rewards", options);
    }

    private static Pending? Map(Player me, RunState state)
    {
        var here = state.CurrentMapPoint;
        bool boss = state.CurrentRoom?.RoomType == RoomType.Boss;
        if (boss && (state.Map.SecondBossMapPoint == null || here == state.Map.SecondBossMapPoint)) return null; // on to the next act: nothing to choose
        var next = here == null ? [state.Map.StartingMapPoint] : boss ? [state.Map.SecondBossMapPoint!] : MapTravel.GetTravelablePointsFrom(state, here).ToList();
        if (next.Count == 0 && here != null) next = here.Children.ToList();
        var options = next.Select(p => new RunOption(RunOptionKind.Path, $"{p.PointType}@{p.coord.col}", p)).ToList();
        AddPotionUse(me, options);
        return Between(me, state, "Map", options);
    }

    /// <summary>The event in this room. While the room is being entered the game has none yet and would throw.</summary>
    public static EventModel? LocalEvent
    {
        get { try { return Run.EventSynchronizer.GetLocalEvent(); } catch (ArgumentOutOfRangeException) { return null; } }
    }

    private Pending? Event(Player me, RunState state)
    {
        var e = LocalEvent;
        if (e == null) return null;
        if (e is FakeMerchant { StartedFight: false } fake)
            return NRun.Instance?.EventRoom?.CustomEventNode is NFakeMerchant { Inventory.IsOpen: true } ? Shop(me, state, fake.Inventory) : null;
        if (e.IsFinished) return null;
        var options = new List<RunOption>();
        for (int i = 0; i < e.CurrentOptions.Count; i++)
            if (!e.CurrentOptions[i].IsLocked && !e.CurrentOptions[i].TextKey.EndsWith("DOUBLE_DOWN")) options.Add(new(RunOptionKind.Event, e.CurrentOptions[i].TextKey, e.CurrentOptions[i]));
        return Between(me, state, "Event " + e.Id.Entry, options);
    }

    private Pending? Shop(Player me, RunState state, MerchantInventory shop)
    {
        var options = new List<RunOption>();
        foreach (var entry in shop.AllEntries)
        {
            if (!entry.IsStocked || !entry.EnoughGold || Refused.Contains(entry) || entry is MerchantPotionEntry && !me.HasOpenPotionSlots) continue;
            var label = entry switch
            {
                MerchantCardEntry c => c.CreationResult!.Card.Id.Entry,
                MerchantRelicEntry r => r.Model!.Id.Entry,
                MerchantPotionEntry p => p.Model!.Id.Entry,
                _ => "REMOVE_A_CARD",
            };
            options.Add(new(RunOptionKind.Buy, label, entry, entry.Cost));
        }
        AddPotionUse(me, options);
        if (!me.HasOpenPotionSlots && shop.PotionEntries.Any(q => q.IsStocked && q.EnoughGold)) AddPotionDrop(me, options);
        options.Add(new(RunOptionKind.Leave, "leave"));
        return Between(me, state, "Shop", options);
    }

    private static Pending? Dig(Player me, RunState state, CrystalSphereMinigame game)
    {
        if (game.IsFinished || game.DivinationCount <= 0) return null;
        var around = typeof(CrystalSphereMinigame).GetMethod("GetAdjacentCells", Any)!;
        var cells = game.cells.Cast<CrystalSphereCell>().ToList();
        var options = new List<RunOption>();
        foreach (var cell in cells)
        {
            if (!cell.IsHidden) continue;
            foreach (bool big in new[] { false, true })
            {
                var area = big ? ((IEnumerable<Godot.Vector2I>)around.Invoke(game, [cell.X, cell.Y])!).Select(v => game.cells[v.X, v.Y]).Append(cell).Distinct().ToList() : [cell];
                int reach = big ? 2 : 1;
                var inSight = cells.Where(c => !c.IsHidden && c.Item != null && Math.Abs(c.X - cell.X) <= reach && Math.Abs(c.Y - cell.Y) <= reach)
                    .Select(c => c.Item!).Distinct().Where(i => cells.Any(c => c.Item == i && c.IsHidden)).Select(i => i.GetType().Name.Replace("CrystalSphere", "")).ToList();
                options.Add(new(RunOptionKind.Dig, $"{(big ? "big" : "small")}@{cell.X},{cell.Y}", new DigSpot(cell.X, cell.Y, big, area.Count(c => c.IsHidden), inSight)));
            }
        }
        return Between(me, state, "Crystal Sphere", options);
    }

    // While a room is being entered the game holds back all actions, so potions cannot be used or dropped yet.
    private static bool CanTouchPotions(Player me) => me.CanUseOrRemovePotions && !Run.ActionExecutor.IsPaused;

    private static void AddPotionUse(Player me, List<RunOption> options)
    {
        if (!CanTouchPotions(me)) return;
        foreach (var potion in me.Potions)
            if (potion.Usage == PotionUsage.AnyTime && !potion.IsQueued && potion.PassesCustomUsabilityCheck) options.Add(new(RunOptionKind.UsePotion, "use " + potion.Id.Entry, potion));
    }

    private static void AddPotionDrop(Player me, List<RunOption> options)
    {
        if (!CanTouchPotions(me)) return;
        foreach (var potion in me.Potions)
            if (!potion.IsQueued) options.Add(new(RunOptionKind.DropPotion, "drop " + potion.Id.Entry, potion));
    }

    // ---- what the player reads ----

    private static string Label(Option o) => o.Kind switch
    {
        OptionKind.EndTurn => "End turn",
        OptionKind.Play => $"Play {Name(o.Card!)}" + (o.Enemy == null ? "" : $" → {Name(o.Enemy)}"),
        OptionKind.Potion => $"Use {Name(o.Potion!)}" + (o.Enemy == null ? "" : $" → {Name(o.Enemy)}"),
        OptionKind.Pick => $"Pick {Name(o.Card!)}",
        _ => "Done picking",
    };

    private static string Label(RunOption o, RunState state) => o.Kind switch
    {
        RunOptionKind.Path when o.Item is MapPoint p => $"{PointName(p.PointType)} (column {p.coord.col + 1})",
        RunOptionKind.Event when o.Item is EventOption e => Text(e.Title) is { Length: > 0 } t ? t : o.Label,
        RunOptionKind.Rest when state.CurrentRoom is RestSiteRoom room && o.Item is int i => Text(room.Options[i].Title) is { Length: > 0 } t ? t : o.Label,
        RunOptionKind.Reward when o.Item is Reward r => r switch
        {
            PotionReward p => "Take " + Name(p.Potion!),
            RelicReward q => "Take " + Name(q.Relic!),
            _ => Text(r.Description) is { Length: > 0 } t ? t : o.Label,
        },
        RunOptionKind.ChestRelic or RunOptionKind.Relic when o.Item is RelicModel r => "Take " + Name(r),
        RunOptionKind.Card when o.Item is CardModel c => "Take " + Name(c),
        RunOptionKind.CardAlternative => Pretty(o.Label),
        RunOptionKind.Buy => "Buy " + (o.Item switch
        {
            MerchantCardEntry c => Name(c.CreationResult!.Card),
            MerchantRelicEntry r => Name(r.Model!),
            MerchantPotionEntry p => Name(p.Model!),
            _ => "card removal",
        }) + $" ({o.Price} gold)",
        RunOptionKind.PickCard when o.Item is CardModel c => "Pick " + Name(c),
        RunOptionKind.StopPicking => "Done picking",
        RunOptionKind.Bundle when o.Item is IEnumerable<CardModel> b => string.Join(" + ", b.Select(Name)),
        RunOptionKind.Leave => "Leave / skip",
        RunOptionKind.UsePotion when o.Item is PotionModel p => "Use " + Name(p),
        RunOptionKind.DropPotion when o.Item is PotionModel p => "Drop " + Name(p),
        RunOptionKind.Dig when o.Item is DigSpot s => $"{(s.Big ? "Big" : "Small")} dig at {s.X + 1},{s.Y + 1}",
        _ => Pretty(o.Label),
    };

    private static string PointName(MapPointType type) => type switch
    {
        MapPointType.Monster => "Fight",
        MapPointType.RestSite => "Rest site",
        MapPointType.Unknown => "Unknown (?)",
        MapPointType.Treasure => "Chest",
        _ => type.ToString(),
    };

    /// <summary>The name the game shows: its Title, as plain text, or else its id made readable.</summary>
    public static string Name(object what)
    {
        try
        {
            object? model = what is Creature c ? c.Monster : what;
            if (model == null) return "?";
            var title = model.GetType().GetProperty("Title", BindingFlags.Instance | BindingFlags.Public)?.GetValue(model);
            string text = title switch { string s => s, LocString l => Text(l), _ => "" };
            if (text.Length == 0 && model is AbstractModel m) text = Pretty(m.Id.Entry);
            if (model is CardModel card && card.IsUpgraded && !text.EndsWith('+')) text += "+";
            return text;
        }
        catch { return what is AbstractModel m ? Pretty(m.Id.Entry) : "?"; }
    }

    private static string Text(LocString? text)
    {
        if (text == null) return "";
        try { return Regex.Replace(text.GetFormattedText(), @"\[[^\]]*\]", "").Trim(); }
        catch { try { return Regex.Replace(text.GetRawText(), @"[\[{][^\]}]*[\]}]", "").Trim(); } catch { return ""; } }
    }

    private static string Pretty(string id) => id.Length == 0 ? id : char.ToUpperInvariant(id[0]) + id[1..].Replace('_', ' ').ToLowerInvariant();

    private static CardModel? AsCard(object item) => item as CardModel
        ?? item.GetType().GetProperty("Model")?.GetValue(item) as CardModel ?? item.GetType().GetProperty("Card")?.GetValue(item) as CardModel
        ?? (item.GetType().GetProperty("CardNode")?.GetValue(item) is { } node ? AsCard(node) : null);

    private static T? Field<T>(object owner, string name)
    {
        for (var type = owner.GetType(); type != null; type = type.BaseType)
            if (type.GetField(name, Any) is { } field) return field.GetValue(owner) is T value ? value : default;
        return default;
    }
}
