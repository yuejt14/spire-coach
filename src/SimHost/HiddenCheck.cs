using System.Collections;
using System.Reflection;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SimHost;

/// <summary>
/// Proves that the model sees nothing a player cannot see. At every decision everything hidden is scrambled: the order of the draw pile,
/// all of the game's dice, the fights, events and relics still to come and the bosses of later acts. What the model sees must stay the same to the last number.
/// </summary>
public sealed class HiddenCheck(IScorer net, int seed) : ModelBrain(net, new Random(seed)), IBrain, IRunBrain
{
    private const BindingFlags All = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
    private readonly Random _dice = new(seed);
    private readonly Observation _after = new();
    public static long Looks, DrawShuffles, DiceSwapped, ListsShuffled;
    public static readonly Dictionary<string, int> Leaks = [];

    public override int Pick(Decision d) { Compare(d.Player, o => o.Read(d)); return base.Pick(d); }
    public override int Pick(RunDecision d) { Compare(d.Player, o => o.Read(d)); return base.Pick(d); }

    private void Compare(Player player, Action<Observation> read)
    {
        read(Seen);
        var undo = new Stack<Action>();
        try
        {
            Scramble(player, undo);
            read(_after);
        }
        finally { while (undo.Count > 0) undo.Pop()(); }
        Looks++;
        foreach (var field in typeof(Observation).GetFields(BindingFlags.Instance | BindingFlags.Public))
        {
            var (a, b) = (((IEnumerable)field.GetValue(Seen)!).Cast<object>(), ((IEnumerable)field.GetValue(_after)!).Cast<object>());
            if (!a.SequenceEqual(b)) Leaks[field.Name] = Leaks.GetValueOrDefault(field.Name) + 1;
        }
    }

    private void Scramble(Player player, Stack<Action> undo)
    {
        if (player.PlayerCombatState?.DrawPile is { } draw && Shuffle((IList)Field(draw, "_cards")!, 0, undo)) DrawShuffles++;
        var run = (RunState)player.RunState;
        foreach (var owner in new object[] { run, player })
            foreach (var value in Values(owner))
            {
                if (value is RunRngSet or MegaCrit.Sts2.Core.Random.PlayerRngSet) Reroll((IDictionary)Field(value, "_rngs")!, undo);
                if (value is RelicGrabBag bag) foreach (var list in ((IDictionary)Field(bag, "_deques")!).Values) ListsShuffled += Shuffle((IList)list!, 0, undo) ? 1 : 0;
            }
        int act = 0;
        foreach (var next in run.Acts)
        {
            if (Field(next, "_rooms") is RoomSet rooms)
            {
                // What was already met keeps its place.
                foreach (var (list, met) in new (IList, int)[] { (rooms.normalEncounters, rooms.normalEncountersVisited), (rooms.eliteEncounters, rooms.eliteEncountersVisited), (rooms.events, rooms.eventsVisited) })
                    ListsShuffled += Shuffle(list, met, undo) ? 1 : 0;
                if (act > run.CurrentActIndex)
                {
                    var field = typeof(RoomSet).GetField("_boss", All)!;
                    var (old, other) = (field.GetValue(rooms), run.Act.BossEncounter);
                    field.SetValue(rooms, other);
                    undo.Push(() => field.SetValue(rooms, old));
                }
            }
            act++;
        }
    }

    private void Reroll(IDictionary dice, Stack<Action> undo)
    {
        foreach (var key in dice.Keys.Cast<object>().ToList())
        {
            var old = dice[key];
            dice[key] = new Rng((ulong)_dice.NextInt64());
            undo.Push(() => dice[key] = old);
            DiceSwapped++;
        }
    }

    private bool Shuffle(IList list, int from, Stack<Action> undo)
    {
        if (list.Count - from < 2) return false;
        var before = list.Cast<object>().ToArray();
        for (int i = list.Count - 1; i > from; i--) { int j = _dice.Next(from, i + 1); (list[i], list[j]) = (list[j], list[i]); }
        undo.Push(() => { for (int i = 0; i < before.Length; i++) list[i] = before[i]; });
        return !before.SequenceEqual(list.Cast<object>());
    }

    private static IEnumerable<object?> Values(object owner)
    {
        for (var type = owner.GetType(); type != null; type = type.BaseType)
            foreach (var field in type.GetFields(All | BindingFlags.DeclaredOnly)) yield return field.GetValue(owner);
    }

    private static object? Field(object owner, string name)
    {
        for (var type = owner.GetType(); type != null; type = type.BaseType)
            if (type.GetField(name, All | BindingFlags.DeclaredOnly) is { } field) return field.GetValue(owner);
        throw new MissingFieldException(owner.GetType().Name, name);
    }
}