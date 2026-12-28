using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;

namespace SimHost;

/// <summary>An experiment: can several players fight side by side in the practice environment?</summary>
public static class CoopProbe
{
    public static string Play(Pump pump, IReadOnlyList<CharacterModel> heroes, EncounterModel encounter, int seed, Action<string>? trace)
    {
        var random = new Random(seed);
        var players = heroes.Select((h, i) => Player.CreateForNewRun(h, UnlockState.all, (ulong)(i + 1))).ToList();
        var state = RunState.CreateForNewRun(players, Fight.Acts(encounter), [], GameMode.Standard, 0, "COOP" + seed);
        var run = RunManager.Instance;
        try
        {
            run.SetUpTest(state, new NetSingleplayerGameService(), disableCombatStateSync: true, shouldSave: false);
            run.Launch();
            run.GenerateRooms();
            pump.Finish(run.FinalizeStartingRelics(), "Starting relics");
            run.debugAfterCombatRewardsOverride = () => { };
            using var _ = CardSelectCmd.UseSelector(new Fight(pump, heroes[0], encounter, 0, seed));
            var enter = run.EnterRoomDebug(encounter.RoomType, MapPointType.Unassigned, encounter.ToMutable(), showTransition: false);
            pump.Drain();
            if (enter.IsFaulted) enter.GetAwaiter().GetResult();
            var combat = CombatManager.Instance;
            var fight = combat.DebugOnlyGetState() ?? throw new InvalidOperationException("The fight did not start.");
            trace?.Invoke($"{encounter.Id.Entry}: {string.Join(", ", fight.Enemies.Select(e => $"{e.Monster?.Id.Entry} {e.MaxHp}"))}");
            int moves = 0, turn = 0;
            while (combat.IsInProgress && players.Any(q => q.Creature.IsAlive))
            {
                if (++moves > 2000) return "never ends";
                var able = players.Where(q => q.Creature.IsAlive && q.PlayerCombatState.Phase == PlayerTurnPhase.Play && !combat.IsPlayerReadyToEndTurn(q)).ToList();
                if (able.Count == 0) return $"stuck in turn {turn}: {string.Join(", ", players.Select(q => $"{q.Character.Id.Entry} {q.PlayerCombatState.Phase} hp {q.Creature.CurrentHp}"))}";
                var player = able[random.Next(able.Count)];
                var mine = player.PlayerCombatState;
                if (mine.TurnNumber != turn) trace?.Invoke($"turn {turn = mine.TurnNumber}: {string.Join(", ", players.Select(q => $"{q.Character.Id.Entry} {q.Creature.CurrentHp}hp"))}");
                var plays = new List<(CardModel, MegaCrit.Sts2.Core.Entities.Creatures.Creature?)>();
                foreach (var card in mine.Hand.Cards.Where(c => c.CanPlay()))
                {
                    var targets = card.TargetType is TargetType.AnyEnemy ? fight.HittableEnemies : card.TargetType is TargetType.AnyAlly or TargetType.AnyPlayer ? fight.PlayerCreatures : null;
                    if (targets == null) { if (card.CanPlayTargeting(null)) plays.Add((card, null)); }
                    else foreach (var t in targets) if (card.CanPlayTargeting(t)) plays.Add((card, t));
                }
                int pick = random.Next(plays.Count + 1);
                if (pick < plays.Count)
                {
                    trace?.Invoke($"  {player.Character.Id.Entry} plays {plays[pick].Item1.Id.Entry}");
                    if (!plays[pick].Item1.TryManualPlay(plays[pick].Item2)) return $"refused {plays[pick].Item1.Id.Entry}";
                }
                else run.ActionQueueSynchronizer.RequestEnqueue(new EndPlayerTurnAction(player, mine.TurnNumber));
                pump.Drain();
                // Friends' own computers send this message; here nobody else does.
                if (combat.IsInProgress && combat.AllPlayersReadyToEndTurn())
                    foreach (var friend in players.Skip(1).Where(q => q.Creature.IsAlive)) run.ActionQueueSynchronizer.RequestEnqueue(new ReadyToBeginEnemyTurnAction(friend));
                pump.Drain();
            }
            return players.Any(q => q.Creature.IsAlive) ? "won" : "lost";
        }
        catch (Exception e) { return "error: " + e.GetBaseException().Message.Split('\n')[0]; }
        finally { run.CleanUp(); pump.Drain(); }
    }
}