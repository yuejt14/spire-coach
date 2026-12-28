using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.TestSupport;
using MegaCrit.Sts2.Core.Unlocks;

namespace SimHost;

public sealed record FightResult(string Encounter, bool Won, int Turns, int Decisions, int HpLeft, int MaxHp, float DamageShare, int PotionsLeft, int PotionsUsed);

/// <summary>Plays one fight from start to finish. Moves are random unless another brain is given.</summary>
public sealed class Fight(Pump pump, CharacterModel character, EncounterModel encounter, int ascension, int seed)
    : ICardSelector
{
    private const int MaxDecisions = 600;
    private int _choices;

    public EncounterModel Encounter = encounter;
    public IBrain Brain = new RandomBrain(seed);

    /// <summary>Changes the deck or health before the fight starts.</summary>
    public Action<Player, RunState>? Setup;

    public Action<string>? Trace;

    public FightResult Play()
    {
        var player = Player.CreateForNewRun(character, UnlockState.all, 1UL);
        var acts = Acts(encounter);
        var state = RunState.CreateForNewRun([player], acts, [], GameMode.Standard, ascension, "SIM" + seed);
        var run = RunManager.Instance;
        try
        {
            run.SetUpTest(state, new NetSingleplayerGameService(), disableCombatStateSync: true, shouldSave: false);
            run.Launch();
            run.GenerateRooms();
            pump.Finish(run.FinalizeStartingRelics(), "Starting relics");
            run.debugAfterCombatRewardsOverride = () => { };
            Setup?.Invoke(player, state);
            using var _ = CardSelectCmd.UseSelector(this);

            var enter = run.EnterRoomDebug(encounter.RoomType, MapPointType.Unassigned, encounter.ToMutable(), showTransition: false);
            pump.Drain();
            if (enter.IsFaulted) enter.GetAwaiter().GetResult();
            return PlayTurns(player);
        }
        finally
        {
            run.CleanUp();
            pump.Drain();
        }
    }

    /// <summary>The acts of a run in which this encounter can happen: Act 1 has two versions.</summary>
    public static List<ActModel> Acts(EncounterModel encounter)
    {
        var first = ModelDb.ActsByIndex[0].First(a => InAct(a).Any(e => e.Id == encounter.Id));
        return [first.ToMutable(), .. ModelDb.ActsByIndex.Skip(1).Select(a => a[0].ToMutable())];
    }

    public static IEnumerable<EncounterModel> InAct(ActModel act) =>
        act.AllWeakEncounters.Concat(act.AllRegularEncounters).Concat(act.AllEliteEncounters).Concat(act.AllBossEncounters);

    /// <summary>Which cards were picked each time a card, relic or potion asked, as positions in the list.</summary>
    public readonly List<int[]> Picks = [];

    public FightResult PlayTurns(Player player)
    {
        var combat = CombatManager.Instance;
        var enemies = combat.DebugOnlyGetState() ?? throw new InvalidOperationException("The fight did not start.");
        bool stalled = false;
        int decisions = 0, turns = 0, life = 1, potions = 0;
        while (combat.IsInProgress && player.Creature.IsAlive)
        {
            var mine = player.PlayerCombatState;
            if (mine.Phase != PlayerTurnPhase.Play || combat.PlayerActionsDisabled)
                throw new InvalidOperationException($"Not our turn, but nothing is running (phase {mine.Phase}, turn {mine.TurnNumber}, relics {string.Join(" ", player.Relics.Select(r => r.Id.Entry))}).");
            if (++decisions > MaxDecisions) { stalled = true; break; } // counts as a loss
            turns = mine.TurnNumber;

            life = Math.Max(life, Life(enemies));
            var decision = new Decision(player, enemies);
            AddPlays(decision, mine);
            AddPotions(decision);
            decision.Options.Add(new Option(OptionKind.EndTurn));
            var option = decision.Options.Count == 1 ? decision.Options[0] : decision.Options[Brain.Pick(decision)];
            if (option.Kind == OptionKind.EndTurn)
            {
                Trace?.Invoke($"turn {turns}: end turn, hp {player.Creature.CurrentHp}, enemies {Describe(enemies)}");
                // The same action the End Turn button queues.
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new EndPlayerTurnAction(player, turns));
            }
            else if (option.Potion is { } potion)
            {
                Trace?.Invoke($"turn {turns}: drinks or throws {potion.Id.Entry}{(option.Enemy == null ? "" : " -> " + option.Enemy.Monster?.Id.Entry)}");
                potions++;
                potion.EnqueueManualUse(option.Enemy);
            }
            else
            {
                var (_, card, target, _) = option;
                Trace?.Invoke($"turn {turns}: {card!.Id.Entry}{(target == null ? "" : " -> " + target.Monster?.Id.Entry)}, energy {mine.Energy}, stars {mine.Stars}");
                if (!card!.TryManualPlay(target)) throw new InvalidOperationException($"{card.Id.Entry} was refused.");
            }
            pump.Drain();
        }
        float left = Life(enemies);
        return new FightResult(Encounter.Id.Entry, player.Creature.IsAlive && !stalled, turns, decisions + _choices, Math.Max(0, player.Creature.CurrentHp),
            player.Creature.MaxHp, Math.Clamp(1 - left / life, 0, 1), player.Potions.Count(), potions);
    }

    private static void AddPlays(Decision d, PlayerCombatState mine)
    {
        foreach (var card in mine.Hand.Cards)
        {
            if (!card.CanPlay()) continue;
            if (card.TargetType == TargetType.AnyEnemy)
            {
                foreach (var enemy in d.Combat.HittableEnemies)
                    if (card.CanPlayTargeting(enemy)) d.Options.Add(new Option(OptionKind.Play, card, enemy));
            }
            else if (card.CanPlayTargeting(null)) d.Options.Add(new Option(OptionKind.Play, card));
        }
    }

    private static void AddPotions(Decision d)
    {
        if (!d.Player.CanUseOrRemovePotions) return;
        foreach (var potion in d.Player.Potions)
        {
            if (potion.IsQueued || potion.Usage is not (PotionUsage.CombatOnly or PotionUsage.AnyTime) || !potion.PassesCustomUsabilityCheck) continue;
            if (potion.TargetType == TargetType.AnyEnemy)
            {
                foreach (var enemy in d.Combat.HittableEnemies)
                    if (potion.IsValidTarget(enemy)) d.Options.Add(new Option(OptionKind.Potion, null, enemy, potion));
            }
            else d.Options.Add(new Option(OptionKind.Potion, null, null, potion));
        }
    }

    private static int Life(CombatState combat) => combat.Enemies.Sum(e => Observation.IsEndless(e) ? 0 : Math.Max(0, e.CurrentHp));

    private static string Describe(CombatState combat) =>
        string.Join(", ", combat.Enemies.Select(e => $"{e.Monster?.Id.Entry} {e.CurrentHp}/{e.MaxHp}"));

    // Cards that ask the player to pick cards end up here.
    public Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options, int minSelect, int maxSelect)
    {
        // Some relics ask before the first turn has begun.
        var cards = options.ToList();
        if (cards.Count == 0) { Picks.Add([]); return Task.FromResult<IEnumerable<CardModel>>([]); }
        int most = Math.Min(maxSelect, cards.Count), least = Math.Min(minSelect, most);
        var chosen = new List<CardModel>();
        var d = new Decision(cards[0].Owner, CombatManager.Instance.DebugOnlyGetState()!) { Candidates = cards.Take(Observation.MaxCandidates).ToList() };
        while (chosen.Count < most)
        {
            d.Options.Clear();
            foreach (var card in d.Candidates) if (!d.Picked.Contains(card)) d.Options.Add(new Option(OptionKind.Pick, card));
            if (chosen.Count >= least) d.Options.Add(new Option(OptionKind.StopPicking));
            if (d.Options.Count == 0) break;
            d.MinPicksLeft = Math.Max(0, least - chosen.Count);
            d.MaxPicksLeft = most - chosen.Count;
            var option = d.Options.Count == 1 ? d.Options[0] : d.Options[Brain.Pick(d)];
            _choices++;
            if (option.Kind == OptionKind.StopPicking) break;
            Trace?.Invoke($"   picks {option.Card!.Id.Entry}");
            chosen.Add(option.Card!);
            d.Picked.Add(option.Card!);
        }
        Picks.Add(chosen.Select(c => cards.IndexOf(c)).ToArray());
        return Task.FromResult<IEnumerable<CardModel>>(chosen);
    }

    public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> alternatives) =>
        throw new NotSupportedException("Card rewards are not part of single fights.");
}

/// <summary>Repeats the picks of an earlier fight.</summary>
public sealed class PickRepeater(List<int[]> picks) : ICardSelector
{
    private int _next;

    public Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options, int minSelect, int maxSelect)
    {
        var cards = options.ToList();
        return Task.FromResult<IEnumerable<CardModel>>(picks[_next++].Select(i => cards[i]).ToList());
    }

    public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> alternatives) =>
        throw new NotSupportedException();
}