using System.Collections;
using System.Reflection;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Replay;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;

namespace SimHost;

/// <summary>
/// A recording of a real fight also holds the whole saved run up to that fight. This starts a run here with
/// the same seed, follows the same path, and compares everything the game had generated and saved.
/// </summary>
public static class RealRunCheck
{
    private sealed class Reached : Exception;

    public static void Run(Pump pump, CombatReplay real, Action<string> print)
    {
        var save = real.serializableRun;
        var theirs = Flatten(save);
        var player = save.Players[0];
        print($"real run: {player.CharacterId.Entry}, ascension {save.Ascension}, act {save.CurrentActIndex + 1}, {save.VisitedMapCoords.Count} places visited, players {save.Players.Count}");
        foreach (var line in theirs.Where(t => t.Key.StartsWith("MapPointHistory"))) print($"   {line.Key} = {line.Value}");

        Dictionary<string, string>? ours = null;
        var path = save.VisitedMapCoords;
        var run = new FullRun(pump, ModelDb.GetById<CharacterModel>(player.CharacterId), save.Ascension, 1)
        {
            GameSeed = save.SerializableRng.Seed, Unlocks = UnlockState.FromSerializable(player.UnlockState), RunBrain = new SamePath(path, Chosen(theirs), print),
            BeforeRoom = state =>
            {
                if (state.VisitedMapCoords.Count < path.Count) return;
                var writer = RunManager.Instance.CombatReplayWriter;
                var mine = (CombatReplay?)writer.GetType().GetField("_replay", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(writer);
                ours = Flatten(mine?.serializableRun ?? RunManager.Instance.ToSave(null));
                throw new Reached();
            },
        };
        try { run.Play(); } catch (Reached) { }
        if (ours == null) { print("our run ended before that point"); return; }

        // Clocks, ids and drawings on the map are not rules.
        string[] personal = ["SaveTime", "StartTime", "RunTime", "WinTime", "NumReloads", "PlatformType", "MapDrawings", "NetId", "playerId", "PlayerId", "Discovered", "UnlockState"];
        var keys = theirs.Keys.Union(ours.Keys).Where(k => !personal.Any(k.Contains)).ToList();
        foreach (var part in keys.GroupBy(Part).OrderBy(g => g.Key))
        {
            var different = part.Where(k => theirs.GetValueOrDefault(k) != ours.GetValueOrDefault(k)).ToList();
            print($"{(different.Count == 0 ? "SAME     " : "DIFFERENT")} {part.Key}: {part.Count() - different.Count} of {part.Count()} values equal");
            foreach (var k in different.Take(6)) print($"     {k}: real {theirs.GetValueOrDefault(k) ?? "-"}, ours {ours.GetValueOrDefault(k) ?? "-"}");
        }
    }

    /// <summary>What the player chose in events, by name.</summary>
    private static HashSet<string> Chosen(Dictionary<string, string> save) =>
        save.Where(v => v.Key.Contains(".EventChoices[") && v.Key.EndsWith("LocEntryKey")).Select(v => v.Value.Replace(".title", "").Split('.')[^1]).ToHashSet();

    private static string Part(string key)
    {
        var parts = key.Split('.');
        return parts[0].StartsWith("Acts") || parts[0].StartsWith("Players") ? string.Join(".", parts.Take(parts.Length > 2 && parts[1] == "SerializableRooms" ? 3 : 2)).Split('[') is var s && s.Length > 2 ? s[0] + "[" + s[1] : string.Join(".", parts.Take(2)) : parts[0].Split('[')[0];
    }

    /// <summary>Every value of a save as "path = value".</summary>
    private static Dictionary<string, string> Flatten(object save)
    {
        var all = new Dictionary<string, string>();
        void Walk(string path, object? value, int depth)
        {
            if (value == null || depth > 14) return;
            var type = value.GetType();
            if (type.IsPrimitive || type.IsEnum || value is string or decimal or DateTimeOffset or ModelId) { all[path] = value is ModelId id ? id.Entry : value.ToString()!; return; }
            if (value is IDictionary map) { foreach (DictionaryEntry e in map) Walk($"{path}[{e.Key}]", e.Value, depth + 1); return; }
            if (value is IEnumerable list) { int i = 0; foreach (var item in list) Walk($"{path}[{i++}]", item, depth + 1); return; }
            string dot = path == "" ? "" : path + ".";
            foreach (var q in type.GetProperties(BindingFlags.Instance | BindingFlags.Public))
                if (q.CanRead && q.GetIndexParameters().Length == 0) { object? v; try { v = q.GetValue(value); } catch (Exception) { continue; } Walk(dot + q.Name, v, depth + 1); }
            foreach (var f in type.GetFields(BindingFlags.Instance | BindingFlags.Public)) Walk(dot + f.Name, f.GetValue(value), depth + 1);
        }
        Walk("", save, 0);
        return all;
    }

    /// <summary>Goes where the real player went, and takes what is found in the real save.</summary>
    private sealed class SamePath(List<MapCoord> path, HashSet<string> chosen, Action<string> print) : IRunBrain
    {
        public int Pick(RunDecision d)
        {
            int i = d.Options.FindIndex(o => o.Item is MapPoint p ? path.Count > d.State.VisitedMapCoords.Count && p.coord.Equals(path[d.State.VisitedMapCoords.Count])
                : chosen.Contains(o.Label) || chosen.Contains(o.Label.Split('.')[^1]));
            print($"   {d.Place}: {(i < 0 ? "NOT FOUND, taking the first" : d.Options[i].Label)} of {string.Join(", ", d.Options.Select(o => o.Label.Split('.')[^1]))}");
            return Math.Max(0, i);
        }
    }
}