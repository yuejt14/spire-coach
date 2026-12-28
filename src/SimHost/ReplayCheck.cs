using MegaCrit.Sts2.Core.Commands;
using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Replay;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;

namespace SimHost;

/// <summary>
/// Replays a fight recorded by the real game and compares the game's own checksum of the whole fight
/// state after every action. Equal checksums mean our environment computed exactly what the game did.
/// </summary>
public static class ReplayCheck
{
    private const BindingFlags Any = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    public static CombatReplay Load(string file)
    {
        var reader = new PacketReader();
        reader.Reset(File.ReadAllBytes(file));
        return reader.Read<CombatReplay>();
    }

    public static bool Run(Pump pump, CombatReplay replay, Action<string> print, params ulong[] possibleIds)
    {
        print($"recorded on {replay.version} ({replay.gitCommit}), {replay.events.Count} events, {replay.checksumData.Count} checksums");
        if (replay.modelIdHash != ModelIdSerializationCache.Hash)
        {
            print("STALE: recorded on a different version of the game's content, so it can't be compared.");
            return false;
        }

        var made = new Dictionary<uint, (NetChecksumData Data, string Context, NetFullCombatState State)>();
        var run = RunManager.Instance;
        var state = RunState.FromSerializable(replay.serializableRun);
        print("character " + string.Join(", ", state.Players.Select(p => p.Character.Id.Entry)) + $", act {state.CurrentActIndex + 1}, ascension {state.AscensionLevel}");
        try
        {
            run.SetUpReplay(state, replay, state.Players[0].NetId);
            run.CombatStateSynchronizer.IsDisabled = true;
            run.Launch();
            pump.Finish(run.GenerateMap(), "Map");
            run.ActionQueueSet.FastForwardNextActionId(replay.nextActionId);
            run.ActionQueueSynchronizer.FastForwardHookId(replay.nextHookId);
            run.ChecksumTracker.IsEnabled = true;
            run.ChecksumTracker.LoadReplayChecksums(replay.checksumData, replay.nextChecksumId);
            run.ChecksumTracker.ChecksumGenerated += (data, context, full) => made[data.id] = (data, context, full);
            run.PlayerChoiceSynchronizer.FastForwardChoiceIds(replay.choiceIds);
            run.RewardsSetSynchronizer.FastForwardRewardIds(replay.rewardIds);
            ChecksumAfterEachAction(run);
            run.debugAfterCombatRewardsOverride = () => { };
            var enter = run.LoadIntoLatestMapCoord(AbstractRoom.FromSerializable(replay.serializableRun.PreFinishedRoom, state));
            pump.Drain();
            if (enter.IsFaulted) enter.GetAwaiter().GetResult();

            foreach (var e in replay.events)
            {
                var player = e.playerId is { } id ? state.GetPlayer(id) : null;
                switch (e.eventType)
                {
                    case CombatReplayEventType.GameAction:
                        run.ActionQueueSet.EnqueueWithoutSynchronizing(e.action.ToGameAction(player!));
                        break;
                    case CombatReplayEventType.HookAction:
                        run.ActionQueueSet.EnqueueWithoutSynchronizing(
                            run.ActionQueueSynchronizer.GetHookActionForId(e.hookId!.Value, e.playerId!.Value, e.gameActionType!.Value));
                        break;
                    case CombatReplayEventType.ResumeAction:
                        run.ActionQueueSet.ResumeActionWithoutSynchronizing(e.actionId!.Value);
                        break;
                    case CombatReplayEventType.PlayerChoice:
                        run.PlayerChoiceSynchronizer.ReceiveReplayChoice(player!, e.choiceId!.Value, e.playerChoiceResult!.Value);
                        break;
                }
                pump.Drain();
                if (Environment.GetEnvironmentVariable("SIM_DEBUG") != null)
                    print($"  {e.eventType} {e.action} -> paused {run.ActionExecutor.IsPaused}, running {run.ActionExecutor.CurrentlyRunningAction}, sync {run.ActionQueueSynchronizer.CombatState}, phase {state.Players[0].PlayerCombatState?.Phase}, turn {state.Players[0].PlayerCombatState?.TurnNumber}, made {made.Count}");
            }
        }
        catch (Exception e)
        {
            print("STOPPED: " + e.GetBaseException());
        }
        finally
        {
            run.CleanUp();
            pump.Drain();
        }
        RestorePlayerId(replay, made, possibleIds, print);
        return Compare(replay, made, print);
    }

    /// <summary>
    /// The game replaces player ids in saved recordings, but its checksums were made with the real id.
    /// Finds the id that reproduces the first checksum and recomputes ours with it. The recorded
    /// checksums themselves are never changed, so a wrong rule still shows up as a difference.
    /// </summary>
    private static void RestorePlayerId(CombatReplay replay, Dictionary<uint, (NetChecksumData Data, string Context, NetFullCombatState State)> made,
        ulong[] possibleIds, Action<string> print)
    {
        if (replay.checksumData.Count == 0 || !made.TryGetValue(replay.checksumData[0].checksumData.id, out var first)
            || first.Data.checksum == replay.checksumData[0].checksumData.checksum) return;
        var tracker = new ChecksumTracker(new NetSingleplayerGameService(), null!);
        foreach (var id in possibleIds)
        {
            SetPlayerId(first.State, id);
            if (tracker.GenerateChecksum(first.State) != replay.checksumData[0].checksumData.checksum) continue;
            print("original player id restored");
            foreach (var key in made.Keys.ToList())
            {
                var (data, context, full) = made[key];
                SetPlayerId(full, id);
                data.checksum = tracker.GenerateChecksum(full);
                made[key] = (data, context, full);
            }
            return;
        }
        print("no known player id reproduces the first checksum");
    }

    private static void SetPlayerId(NetFullCombatState state, ulong id)
    {
        for (int i = 0; i < state.Players.Count; i++)
        {
            var player = state.Players[i];
            player.playerId = id;
            state.Players[i] = player;
        }
        for (int i = 0; i < state.Creatures.Count; i++)
        {
            var creature = state.Creatures[i];
            if (creature.playerId == null) continue;
            creature.playerId = id;
            state.Creatures[i] = creature;
        }
    }

    private static bool Compare(CombatReplay replay, Dictionary<uint, (NetChecksumData Data, string Context, NetFullCombatState State)> made, Action<string> print)
    {
        int same = 0;
        foreach (var expected in replay.checksumData)
        {
            if (!made.TryGetValue(expected.checksumData.id, out var mine))
            {
                print($"MISSING after {same} matches: {expected.context}");
                return false;
            }
            if (mine.Data.checksum != expected.checksumData.checksum)
            {
                print($"DIFFERENT after {same} matches: real '{expected.context}', ours '{mine.Context}'");
                var a = expected.fullState.ToString()!.Split('\n');
                var b = mine.State.ToString()!.Split('\n');
                for (int i = 0, shown = 0; i < Math.Max(a.Length, b.Length) && shown < 12; i++)
                {
                    string x = i < a.Length ? a[i].Trim() : "-", y = i < b.Length ? b[i].Trim() : "-";
                    if (x == y) continue;
                    print($"  real: {x}\n  ours: {y}");
                    shown++;
                }
                return false;
            }
            same++;
        }
        print($"MATCH: all {same} checksums are equal");
        return same > 0;
    }

    /// <summary>
    /// Without a window the game skips the checksum it normally takes after each action.
    /// This connects the game's own handler again. It only observes; it changes no rules.
    /// </summary>
    private static void ChecksumAfterEachAction(RunManager run)
    {
        var executor = run.ActionExecutor;
        var handler = typeof(ActionExecutor).GetMethod("JustBeforeActionFinished", Any)!.CreateDelegate<Action<GameAction>>(executor);
        var seen = new HashSet<GameAction>();
        executor.BeforeActionExecuted += action =>
        {
            if (seen.Add(action)) action.JustBeforeFinished += handler;
        };
    }

    /// <summary>Plays a random fight on a real map node while the game's own recorder is on, and returns the recording.</summary>
    public static (CombatReplay Replay, List<int[]> Picks) Record(Pump pump, CharacterModel character, int ascension, int seed, RunMaker? maker = null)
    {
        var player = Player.CreateForNewRun(character, UnlockState.all, 1UL);
        var acts = ModelDb.ActsByIndex.Select(a => a[seed / 2 % a.Count].ToMutable()).ToList();
        var state = RunState.CreateForNewRun([player], acts, [], GameMode.Standard, ascension, "REC" + seed);
        var run = RunManager.Instance;
        try
        {
            run.SetUpTest(state, new NetSingleplayerGameService(), disableCombatStateSync: true, shouldSave: false);
            run.CombatReplayWriter.IsEnabled = true;
            run.ChecksumTracker.IsEnabled = true;
            run.Launch();
            run.GenerateRooms();
            pump.Finish(run.FinalizeStartingRelics(), "Starting relics");
            ChecksumAfterEachAction(run);
            run.debugAfterCombatRewardsOverride = () => { };
            maker?.Prepare(player, state, "elite", new Random(seed));
            pump.Finish(run.GenerateMap(), "Map");
            var node = state.Map.StartingMapPoint.Children.First();
            state.AddVisitedMapCoord(state.Map.StartingMapPoint.coord);
            var fight = new Fight(pump, character, null!, ascension, seed);
            using var _ = CardSelectCmd.UseSelector(fight);
            var enter = run.EnterMapCoord(node.coord);
            pump.Drain();
            if (enter.IsFaulted) enter.GetAwaiter().GetResult();
            fight.Encounter = ((CombatRoom)state.CurrentRoom).Encounter;
            // The game lets go of its recording when the fight ends, so take hold of it first.
            var writer = run.CombatReplayWriter;
            var replay = (CombatReplay)writer.GetType().GetField("_replay", Any)!.GetValue(writer)!;
            fight.PlayTurns(player);
            var packet = new PacketWriter();
            packet.Write(replay);
            var reader = new PacketReader();
            reader.Reset(packet.Buffer.AsSpan(0, packet.BytePosition).ToArray());
            return (reader.Read<CombatReplay>(), fight.Picks);
        }
        finally
        {
            run.CleanUp();
            pump.Drain();
        }
    }
}
