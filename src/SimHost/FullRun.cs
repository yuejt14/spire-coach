using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.TestSupport;
using MegaCrit.Sts2.Core.Unlocks;

namespace SimHost;

/// <summary>What a run can reach. The trainer rewards these.</summary>
public enum Milestone { Floor, Act1Boss, Act2Boss, FirstOfTwoBosses, Won, Lost }

public interface IRunBrain
{
    int Pick(RunDecision decision);
}

public sealed class RandomRunBrain(int seed) : IRunBrain
{
    private readonly Random _random = new(seed);
    public int Pick(RunDecision d) => _random.Next(d.Options.Count);
}

public sealed record RunResult(bool Won, int Act, int Floor, int FightsWon, int FightDecisions, int RunDecisions, int DeckSize, int Relics, int Potions, string EndedAt);

/// <summary>Plays a whole run, from Neow to the last boss.</summary>
public sealed class FullRun(Pump pump, CharacterModel character, int ascension, int seed) : ICardSelector
{
    private const int MaxRunDecisions = 3000;

    /// <summary>The run being played, for the few screens the game cannot show here (see LiveRules).</summary>
    public static FullRun? Current;

    /// <summary>Whether the player has died, for errors the game logs after that (see GameBoot).</summary>
    public bool PlayerDead => _player is { Creature.IsAlive: false };

    private bool _lossReported;

    public IBrain FightBrain = new RandomBrain(seed);
    public IRunBrain RunBrain = new RandomRunBrain(seed);
    public Action<string>? Trace;

    /// <summary>Called when the run reaches something. For a lost run it also says how much of the last fight was done.</summary>
    public Action<Milestone, float>? Reached;
    public string GameSeed = "RUN" + seed;
    public UnlockState Unlocks = UnlockState.all;
    public Action<RunState>? BeforeRoom;

    /// <summary>Every room visited, event option chosen and relic owned, in all runs so far.</summary>
    public static readonly HashSet<string> Seen = [];

    /// <summary>For testing only: enough health to see the whole game.</summary>
    public int TestHealth;

    /// <summary>
    /// For experiments only, 0 otherwise: at this share of the rest sites healing is not offered while there is something else to do
    /// there (upgrade a card, or what a relic adds). Which rest sites depends on the run's number and the floor alone.
    /// </summary>
    public double NoHealShare;

    /// <summary>
    /// The floors of the rest sites where healing was not offered at first. Where a relic allows a second choice, healing is
    /// the only thing left for it and is taken after all.
    /// </summary>
    public readonly List<int> NoHealFloors = [];

    /// <summary>For testing only: a Foul Potion in every shop.</summary>
    public bool TestFoulPotion;

    private Player _player = null!;
    private RunState _state = null!;
    private Fight _fight = null!;
    private int _decisions, _fightDecisions, _fightsWon, _potionsUsed;
    private static RunManager Run => RunManager.Instance;

    public RunResult Play()
    {
        _player = Player.CreateForNewRun(character, Unlocks, 1UL);
        // The lobby picks the versions of the acts from the seed in the same way.
        var acts = ActModel.GetRandomList(new Rng((uint)StringHelper.GetDeterministicHashCode(GameSeed)), Unlocks, false).Select(a => a.ToMutable()).ToList();
        _state = RunState.CreateForNewRun([_player], acts, [], GameMode.Standard, ascension, GameSeed);
        _fight = new Fight(pump, character, null!, ascension, seed) { Brain = FightBrain, Trace = Trace == null ? null : t => Trace("      " + t) };
        Current = this;
        RewardsSet.testSelector = TakeRewards;
        try
        {
            // The same steps as the game's own "Embark" button, without the screens.
            Run.SetUpNewSingleplayer(_state, shouldSave: false);
            Run.CombatReplayWriter.IsEnabled = BeforeRoom != null;
            using var _ = CardSelectCmd.UseSelector(this);
            pump.Finish(Run.FinalizeStartingRelics(), "Starting relics");
            Run.Launch();
            Do(Run.EnterAct(0, doTransition: false), "Entering Act 1");
            Trace?.Invoke($"start: hp {_player.Creature.CurrentHp}/{_player.Creature.MaxHp}, gold {_player.Gold}, potion slots {_player.MaxPotionCount}, deck {string.Join(" ", _player.Deck.Cards.Select(c => c.Id.Entry))}, acts {string.Join(" ", acts.Select(a => a.Id.Entry))}");
            if (TestHealth > 0) { _player.Creature.SetMaxHpInternal(TestHealth); _player.Creature.SetCurrentHpInternal(TestHealth); }
            string place = "";
            while (_player.Creature.IsAlive)
            {
                var room = _state.CurrentRoom ?? throw new InvalidOperationException("There is no room.");
                BeforeRoom?.Invoke(_state);
                place = $"{room.RoomType} {room.ModelId?.Entry}";
                Seen.Add(place);
                Trace?.Invoke($"act {_state.CurrentActIndex + 1} floor {_state.TotalFloor}: {place}, hp {_player.Creature.CurrentHp}/{_player.Creature.MaxHp}, gold {_player.Gold}, deck {_player.Deck.Cards.Count}, relics {_player.Relics.Count}");
                switch (room)
                {
                    case CombatRoom fight:
                        if (!PlayFight(fight)) return Result(false, place);
                        if (IsFinalBoss()) return Result(true, place);
                        break;
                    case EventRoom:
                        if (!PlayEvent((EventRoom)room)) continue; // it turned into a fight
                        break;
                    case RestSiteRoom rest: PlayRestSite(rest); break;
                    case MerchantRoom shop: PlayShop(shop.GetLocalInventory()); break;
                    case TreasureRoom chest: PlayChest(chest); break;
                }
                if (!_player.Creature.IsAlive) break;
                // Most fights inside an event end it; after a few the event goes on.
                if (room is CombatRoom { ShouldResumeParentEventAfterCombat: true } && _state.CurrentRoomCount > 1) Do(Run.ProceedFromTerminalRewardsScreen(), "Going back to the event");
                else Travel();
            }
            // Died outside a fight's decisions, for example during the Whispering Earring's turn while entering a room.
            if (!_lossReported) Reached?.Invoke(Milestone.Lost, 0);
            if (_state.CurrentRoom is { } last) place = $"{last.RoomType} {last.ModelId?.Entry}";
            return Result(false, place);
        }
        finally
        {
            Current = null;
            RewardsSet.testSelector = null;
            Run.CleanUp();
            pump.Drain();
            GameBoot.Forget();
        }
    }

    /// <summary>Called when a run is over, while its records still exist.</summary>
    public Action<RunState, bool>? Ended;

    private RunResult Result(bool won, string place)
    {
        Ended?.Invoke(_state, won);
        foreach (var relic in _player.Relics) Seen.Add("relic " + relic.Id.Entry);
        foreach (var card in _player.Deck.Cards) Seen.Add("card " + card.Id.Entry);
        return new(won, _state.CurrentActIndex + 1, _state.TotalFloor, _fightsWon, _fightDecisions, _decisions,
            _player.Deck.Cards.Count, _player.Relics.Count, _potionsUsed, place);
    }

    private void Do(Task task, string what)
    {
        pump.Drain();
        if (task.IsFaulted) task.GetAwaiter().GetResult();
        if (!task.IsCompleted && !CombatManager.Instance.IsInProgress && _player.Creature.IsAlive)
            throw new InvalidOperationException($"{what} is waiting for something that never happens.");
    }

    public RunOption Choose(string place, List<RunOption> options) => Choose(new RunDecision(_player, _state, place, options));

    private RunOption Choose(RunDecision decision)
    {
        var (_, _, place, options) = decision;
        if (++_decisions > MaxRunDecisions) throw new InvalidOperationException($"Going round in circles at {place}.");
        var option = options.Count == 1 ? options[0] : options[RunBrain.Pick(decision)];
        if (option.Kind is RunOptionKind.Event or RunOptionKind.Rest) Seen.Add("option " + option.Label);
        Trace?.Invoke($"   {place}: {option.Kind} {option.Label}{(option.Price > 0 ? $" for {option.Price}" : "")}   (of {string.Join(", ", options.Select(o => o.Label))})");
        return option;
    }

    // ---- rooms ----

    private bool PlayFight(CombatRoom room)
    {
        if (CombatManager.Instance.IsInProgress)
        {
            _fight.Encounter = room.Encounter;
            var result = _fight.PlayTurns(_player);
            _fightDecisions += result.Decisions;
            _potionsUsed += result.PotionsUsed;
            pump.Drain();
            if (!result.Won) { _lossReported = true; Reached?.Invoke(Milestone.Lost, result.DamageShare); return false; }
        }
        // Also when the fight was already over before the first decision, for example won by the Whispering Earring's turn.
        _fightsWon++;
        if (IsFinalBoss()) Reached?.Invoke(Milestone.Won, 1);
        else if (room.RoomType == RoomType.Boss) Reached?.Invoke(_state.CurrentActIndex switch { 0 => Milestone.Act1Boss, 1 => Milestone.Act2Boss, _ => Milestone.FirstOfTwoBosses }, 1);
        if (IsFinalBoss()) return true;
        if (room.Encounter.ShouldGiveRewards) Do(room.OfferRoomEndRewards(), "Collecting rewards");
        return true;
    }

    private bool IsFinalBoss()
    {
        if (_state.CurrentActIndex != _state.Acts.Count - 1 || _state.CurrentRoom?.RoomType != RoomType.Boss) return false;
        return _state.Map.SecondBossMapPoint == null || _state.CurrentMapPoint == _state.Map.SecondBossMapPoint;
    }

    /// <summary>Returns false if the event started a fight that has to be played first.</summary>
    private bool PlayEvent(EventRoom room)
    {
        for (int step = 0; _player.Creature.IsAlive; step++)
        {
            var e = Run.EventSynchronizer.GetLocalEvent();
            if (e is FakeMerchant { StartedFight: false } fake)
            {
                // His shop exists only as a screen, not as event options.
                PlayShop(fake.Inventory);
                return _state.CurrentRoom == room;
            }
            if (e.IsFinished && step == 0 && !room.IsPreFinished) Seen.Add("NO CHOICE in " + e.Id.Entry);
            if (step > 60) throw new InvalidOperationException($"Event {e.Id.Entry} is stuck.");
            if (e.IsFinished) return true;
            var options = new List<RunOption>();
            for (int i = 0; i < e.CurrentOptions.Count; i++)
                // The Trial's "double down" only asks whether to give up the run.
                if (!e.CurrentOptions[i].IsLocked && !e.CurrentOptions[i].TextKey.EndsWith("DOUBLE_DOWN")) options.Add(new(RunOptionKind.Event, e.CurrentOptions[i].TextKey, e.CurrentOptions[i]));
            if (options.Count == 0) throw new InvalidOperationException($"Event {e.Id.Entry} has nothing to choose.");
            var chosen = Choose("Event " + e.Id.Entry, options).Item;
            Run.EventSynchronizer.ChooseLocalOption(Enumerable.Range(0, e.CurrentOptions.Count).First(i => ReferenceEquals(e.CurrentOptions[i], chosen)));
            pump.Drain();
            if (_state.CurrentRoom != room) return false;
        }
        return true;
    }

    private void PlayRestSite(RestSiteRoom room)
    {
        while (_player.Creature.IsAlive)
        {
            var options = new List<RunOption>();
            for (int i = 0; i < room.Options.Count; i++)
                if (room.Options[i].IsEnabled) options.Add(new(RunOptionKind.Rest, room.Options[i].OptionId, i));
            if (NoHealShare > 0 && options.Any(o => o.Label == "HEAL") && options.Any(o => o.Label != "HEAL") && RestCoin(seed, _state.TotalFloor) < NoHealShare)
            {
                options.RemoveAll(o => o.Label == "HEAL");
                if (!NoHealFloors.Contains(_state.TotalFloor)) NoHealFloors.Add(_state.TotalFloor);
            }
            if (options.Count == 0) return;
            Do(Run.RestSiteSynchronizer.ChooseLocalOption((int)Choose("Rest site", options).Item!), "Resting");
        }
    }

    /// <summary>A number from 0 to 1 that depends on the run and the floor alone, and draws nothing from the game's own dice (SplitMix64).</summary>
    private static double RestCoin(int seed, int floor)
    {
        ulong z = ((ulong)(uint)seed << 20) + (ulong)floor + 0x9E3779B97F4A7C15;
        for (int i = 0; i < 2; i++)
        {
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
            z ^= z >> 31;
            z += 0x9E3779B97F4A7C15;
        }
        return (z >> 11) / (double)(1UL << 53);
    }

    public void PlayShop(MerchantInventory shop)
    {
        var room = _state.CurrentRoom;
        if (TestFoulPotion && !_player.Potions.Any(q => q is FoulPotion))
        {
            if (!_player.HasOpenPotionSlots) _player.DiscardPotionInternal(_player.Potions.First());
            _player.AddPotionInternal(ModelDb.Potion<FoulPotion>().ToMutable());
        }
        var refused = new HashSet<MerchantEntry>();
        while (_state.CurrentRoom == room && _player.Creature.IsAlive) // a Foul Potion can turn a shop into a fight
        {
            var options = new List<RunOption>();
            foreach (var entry in shop.AllEntries)
            {
                if (!entry.IsStocked || !entry.EnoughGold || refused.Contains(entry) || entry is MerchantPotionEntry && !_player.HasOpenPotionSlots) continue;
                var label = entry switch
                {
                    MerchantCardEntry c => c.CreationResult!.Card.Id.Entry,
                    MerchantRelicEntry r => r.Model!.Id.Entry,
                    MerchantPotionEntry p => p.Model!.Id.Entry,
                    _ => "REMOVE_A_CARD",
                };
                options.Add(new(RunOptionKind.Buy, label, entry, entry.Cost));
            }
            AddPotionUse(options);
            if (!_player.HasOpenPotionSlots && shop.PotionEntries.Any(q => q.IsStocked && q.EnoughGold)) AddPotionDrop(options);
            options.Add(new(RunOptionKind.Leave, "leave"));
            var choice = Choose("Shop", options);
            if (choice.Kind == RunOptionKind.Leave) return;
            if (choice.Item is PotionModel potion) 
            {
                int gold = _player.Gold;
                Enqueue(choice.Kind, potion);
                pump.Drain();
                Trace?.Invoke($"      gold {gold} -> {_player.Gold}, now in {_state.CurrentRoom?.RoomType} {_state.CurrentRoom?.ModelId?.Entry}");
                continue;
            }
            var buy = choice.Item is MerchantCardRemovalEntry remove ? remove.OnTryPurchaseWrapper(shop, false, false) : ((MerchantEntry)choice.Item!).OnTryPurchaseWrapper(shop);
            Do(buy, "Buying " + choice.Label);
            if (buy is Task<bool> { Result: false })
            {
                // Some relics stop a purchase. Asking again would not help.
                refused.Add((MerchantEntry)choice.Item!);
                Seen.Add($"REFUSED {choice.Label} for {choice.Price}, relics {string.Join(" ", _player.Relics.Select(r => r.Id.Entry))}");
            }
        }
    }

    private void PlayChest(TreasureRoom room)
    {
        Do(room.DoNormalRewards(), "Opening the chest");
        var picking = Run.TreasureRoomRelicSynchronizer;
        if (picking.CurrentRelics is { Count: > 0 } relics)
        {
            var options = relics.Select((r, i) => new RunOption(RunOptionKind.ChestRelic, r.Id.Entry, r)).Append(new(RunOptionKind.Leave, "leave")).ToList();
            var choice = Choose("Chest", options);
            if (choice.Item is RelicModel relic)
            {
                picking.PickRelicLocally(relics.ToList().IndexOf(relic));
                pump.Drain();
                // The chest screen hands over the relic after its animation.
                Do(RelicCmd.Obtain(relic.IsMutable ? relic : relic.ToMutable(), _player), "Taking the chest's relic");
            }
            else { picking.SkipRelicLocally(); pump.Drain(); }
        }
        Do(room.DoExtraRewardsIfNeeded(), "Extra chest rewards");
    }

    private void Travel()
    {
        Reached?.Invoke(Milestone.Floor, 1);
        var here = _state.CurrentMapPoint;
        bool boss = _state.CurrentRoom?.RoomType == RoomType.Boss;
        if (boss && (_state.Map.SecondBossMapPoint == null || here == _state.Map.SecondBossMapPoint))
        {
            int act = _state.CurrentActIndex;
            Run.ActChangeSynchronizer.SetLocalPlayerReady();
            pump.Drain();
            if (_state.CurrentActIndex == act) throw new InvalidOperationException("The next act did not begin.");
            return;
        }
        var next = here == null ? [_state.Map.StartingMapPoint] : boss ? [_state.Map.SecondBossMapPoint!] : MapTravel.GetTravelablePointsFrom(_state, here).ToList();
        // A relic that allows any path lists the next row, but the boss is not part of a row.
        if (next.Count == 0) next = here!.Children.ToList();
        if (next.Count == 0) throw new InvalidOperationException($"There is no way forward on the map from {here?.PointType} {here?.coord} with children [{string.Join(" ", here?.Children.Select(q => q.PointType + "@" + q.coord) ?? [])}], boss at {_state.Map.BossMapPoint.coord}, room {_state.CurrentRoom?.RoomType}, visited {string.Join(" ", _state.VisitedMapCoords)}.");
        RunOption choice;
        while (true)
        {
            var options = next.Select(p => new RunOption(RunOptionKind.Path, $"{p.PointType}@{p.coord.col}", p)).ToList();
            AddPotionUse(options);
            choice = Choose("Map", options);
            if (choice.Item is not PotionModel potion) break;
            Enqueue(choice.Kind, potion);
            pump.Drain();
            if (!_player.Creature.IsAlive) return;
        }
        Do(Run.EnterMapCoord(((MapPoint)choice.Item!).coord), "Travelling");
    }

    // ---- potions between fights ----

    // While a room is being entered the game holds back all actions, so potions cannot be used or dropped yet.
    private bool CanTouchPotions => _player.CanUseOrRemovePotions && !Run.ActionExecutor.IsPaused;

    private void AddPotionUse(List<RunOption> options)
    {
        if (!CanTouchPotions) return;
        foreach (var potion in _player.Potions)
            if (potion.Usage == PotionUsage.AnyTime && !potion.IsQueued && potion.PassesCustomUsabilityCheck) options.Add(new(RunOptionKind.UsePotion, "use " + potion.Id.Entry, potion));
    }

    private void AddPotionDrop(List<RunOption> options)
    {
        if (!CanTouchPotions) return;
        foreach (var potion in _player.Potions)
            if (!potion.IsQueued) options.Add(new(RunOptionKind.DropPotion, "drop " + potion.Id.Entry, potion));
    }

    /// <summary>Queues the same action as the button in the potion's menu.</summary>
    private void Enqueue(RunOptionKind kind, PotionModel potion)
    {
        Seen.Add((kind == RunOptionKind.UsePotion ? "potion used " : "potion dropped ") + potion.Id.Entry);
        if (kind == RunOptionKind.UsePotion) potion.EnqueueManualUse(null);
        else Run.ActionQueueSynchronizer.RequestEnqueue(new DiscardPotionGameAction(_player, (uint)_player.GetPotionSlotIndex(potion), false));
    }

    // ---- questions the game asks ----

    private async Task TakeRewards(RewardsSet set)
    {
        var sync = Run.RewardsSetSynchronizer;
        var left = set.Rewards.ToList();
        foreach (var gold in left.OfType<GoldReward>().ToList())
        {
            await sync.SelectLocalReward(gold);
            left.Remove(gold);
        }
        while (left.Count > 0 && _player.Creature.IsAlive)
        {
            var options = left.Where(r => r is not PotionReward || _player.HasOpenPotionSlots)
                .Select(r => new RunOption(RunOptionKind.Reward, r switch { PotionReward p => p.Potion!.Id.Entry, RelicReward q => q.Relic!.Id.Entry, _ => r.GetType().Name }, r)).ToList();
            if (!_player.HasOpenPotionSlots && left.Any(r => r is PotionReward))
            {
                // No room for the new potion: make some, or leave it.
                AddPotionUse(options);
                AddPotionDrop(options);
            }
            if (!set.DisallowSkipping) options.Add(new(RunOptionKind.Leave, "leave"));
            if (options.Count == 0) break;
            var choice = Choose("Rewards", options);
            if (choice.Item is PotionModel old)
            {
                Enqueue(choice.Kind, old);
                for (int i = 0; _player.Potions.Contains(old) || Run.ActionExecutor.CurrentlyRunningAction != null; i++)
                {
                    if (i > 10_000) throw new InvalidOperationException($"{old.Id.Entry} could not be used or dropped at the rewards.");
                    await Task.Yield();
                }
                continue;
            }
            if (choice.Item is not Reward reward) break;
            await sync.SelectLocalReward(reward);
            left.Remove(reward);
        }
        if (!sync.IsRewardsSetCompleted(set)) sync.SkipLocalRewardsSet();
    }

    private CardRewardAlternative? _usedReroll;

    public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> cards, IReadOnlyList<CardRewardAlternative> alternatives)
    {
        var options = cards.Select(c => new RunOption(RunOptionKind.Card, c.Card.Id.Entry, c.Card))
            // A reward can be rerolled once. The real screen then drops the button, but test mode keeps passing the old list.
            .Concat(alternatives.Where(a => !ReferenceEquals(a, _usedReroll)).Select(a => new RunOption(RunOptionKind.CardAlternative, a.OptionId, a))).ToList();
        if (options.Count == 0) return default;
        var choice = Choose("Card reward", options);
        if (choice.Item is CardRewardAlternative { OptionId: "REROLL" } reroll)
        {
            _usedReroll = reroll;
            Seen.Add("REROLLED");
        }
        return new CardRewardSelection { card = choice.Item as CardModel, alternative = choice.Item as CardRewardAlternative };
    }

    public Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options, int minSelect, int maxSelect)
    {
        if (CombatManager.Instance.IsInProgress && CombatManager.Instance.DebugOnlyGetState() != null) return _fight.GetSelectedCards(options, minSelect, maxSelect);
        var cards = options.ToList();
        int most = Math.Min(maxSelect, cards.Count), least = Math.Min(minSelect, most);
        var chosen = new List<CardModel>();
        while (chosen.Count < most)
        {
            var left = cards.Where(c => !chosen.Contains(c)).Select(c => new RunOption(RunOptionKind.PickCard, c.Id.Entry, c)).ToList();
            if (chosen.Count >= least) left.Add(new(RunOptionKind.StopPicking, "stop"));
            var decision = new RunDecision(_player, _state, "Picking cards", left)
            {
                Purpose = LiveRules.PickingFor ?? "?", Chosen = chosen, MinPicksLeft = Math.Max(0, least - chosen.Count), MaxPicksLeft = most - chosen.Count,
            };
            if (Choose(decision).Item is not CardModel card) break;
            chosen.Add(card);
        }
        return Task.FromResult<IEnumerable<CardModel>>(chosen);
    }

    /// <summary>The Crystal Sphere's digging game, until the digs run out.</summary>
    public async Task Dig(CrystalSphereMinigame game)
    {
        var around = typeof(CrystalSphereMinigame).GetMethod("GetAdjacentCells", BindingFlags.Instance | BindingFlags.NonPublic)!;
        while (!game.IsFinished && game.DivinationCount > 0)
        {
            var options = new List<RunOption>();
            foreach (var cell in game.cells)
            {
                if (!cell.IsHidden) continue;
                foreach (bool big in new[] { false, true })
                {
                    var area = big ? ((IEnumerable<Godot.Vector2I>)around.Invoke(game, [cell.X, cell.Y])!).Select(v => game.cells[v.X, v.Y]).Append(cell).Distinct().ToList() : [cell];
                    int reach = big ? 2 : 1;
                    var inSight = game.cells.Cast<CrystalSphereCell>().Where(c => !c.IsHidden && c.Item != null && Math.Abs(c.X - cell.X) <= reach && Math.Abs(c.Y - cell.Y) <= reach)
                        .Select(c => c.Item!).Distinct().Where(i => game.cells.Cast<CrystalSphereCell>().Any(c => c.Item == i && c.IsHidden)).Select(i => i.GetType().Name.Replace("CrystalSphere", "")).ToList();
                    var spot = new DigSpot(cell.X, cell.Y, big, area.Count(c => c.IsHidden), inSight);
                    options.Add(new(RunOptionKind.Dig, $"{(big ? "big" : "small")}@{cell.X},{cell.Y}", spot));
                }
            }
            if (options.Count == 0) return;
            var choice = (DigSpot)Choose("Crystal Sphere", options).Item!;
            game.SetTool(choice.Big ? CrystalSphereMinigame.CrystalSphereToolType.Big : CrystalSphereMinigame.CrystalSphereToolType.Small);
            await game.CellClicked(game.cells[choice.X, choice.Y]);
            Trace?.Invoke($"      in sight now: {string.Join(" ", game.cells.Cast<CrystalSphereCell>().Where(c => !c.IsHidden && c.Item != null).GroupBy(c => c.Item!).Select(g => $"{g.Key.GetType().Name.Replace("CrystalSphere", "")} {g.Count()}/{g.Key.Size.X * g.Key.Size.Y}"))}, digs left {game.DivinationCount}");
        }
    }

    public RelicModel ChooseRelic(IReadOnlyList<RelicModel> relics) =>
        (RelicModel)Choose("Pick a relic", relics.Select(r => new RunOption(RunOptionKind.Relic, r.Id.Entry, r)).ToList()).Item!;

    public IReadOnlyList<CardModel> ChooseBundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles) =>
        (IReadOnlyList<CardModel>)Choose("Pick a bundle", bundles.Select(b => new RunOption(RunOptionKind.Bundle, string.Join("+", b.Select(c => c.Id.Entry)), b)).ToList()).Item!;
}
