using System.Reflection;
using System.Runtime.CompilerServices;
using MegaCrit.Sts2.Core.Runs;

namespace SimHost;

/// <summary>Finds out what keeps finished runs in memory: walks from every static field and prints the way to old runs.</summary>
public static class LeakFinder
{
    private const BindingFlags Any = BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    /// <summary>Plays a run and notes some of its objects, without keeping them alive.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static string PlayTracked(Pump pump, MegaCrit.Sts2.Core.Models.CharacterModel hero, int seed, Net? net, List<(string, WeakReference)> tracked)
    {
        var watcher = new Watcher(net == null ? new RuleBrain(seed) : new ModelBrain(net, new Random(seed)), tracked);
        IRunBrain choices = net == null ? new RandomRunBrain(seed) : new ModelBrain(net, new Random(seed));
        var run = new FullRun(pump, hero, 0, seed) { FightBrain = watcher, RunBrain = choices };
        tracked.Add(("full run", new WeakReference(run)));
        return $"{seed}: {run.Play()}";
    }

    private sealed class Watcher(IBrain inner, List<(string, WeakReference)> tracked) : IBrain
    {
        private object? _last;
        public int Pick(Decision d)
        {
            if (!ReferenceEquals(_last, d.Combat))
            {
                _last = d.Combat;
                tracked.Add(("run state", new WeakReference(d.Player.RunState)));
                tracked.Add(("combat", new WeakReference(d.Combat)));
                tracked.Add(("combat cards", new WeakReference(d.Player.PlayerCombatState)));
                tracked.Add(("enemy", new WeakReference(d.Combat.Enemies[0])));
            }
            return inner.Pick(d);
        }
    }

    public static void Print()
    {
        var from = new Dictionary<object, (object? Parent, string Field)>(ReferenceEqualityComparer.Instance);
        var queue = new Queue<object>();
        void Reach(object? value, object? parent, string field)
        {
            if (value is null or Pointer or Type or MemberInfo or Assembly) return;
            var type = value.GetType();
            if (type.IsPrimitive || type.IsEnum) return;
            if (type.IsValueType) { Fields(value, type, parent, field); return; }
            if (from.TryAdd(value, (parent, field))) queue.Enqueue(value);
        }
        void Fields(object value, Type type, object? parent, string prefix)
        {
            for (var t = type; t != null && t != typeof(object); t = t.BaseType)
                foreach (var f in t.GetFields(Any))
                    if (!f.IsStatic && !f.FieldType.IsPrimitive && !f.FieldType.IsPointer && !f.FieldType.IsByRefLike) Reach(f.GetValue(value), parent, prefix + "." + f.Name);
        }

        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
        {
            Type[] types;
            try { types = assembly.GetTypes(); } catch (ReflectionTypeLoadException e) { types = e.Types.OfType<Type>().ToArray(); }
            foreach (var type in types)
            {
                if (type.ContainsGenericParameters) continue;
                foreach (var f in type.GetFields(Any))
                {
                    if (!f.IsStatic || f.IsLiteral || f.FieldType.IsPrimitive || f.FieldType.IsPointer || f.FieldType.IsByRefLike) continue;
                    // Only look at what already exists; starting a type up here could have side effects.
                    
                    object? value;
                    try { value = f.GetValue(null); } catch { continue; }
                    Reach(value, null, type.FullName + "::" + f.Name);
                }
            }
        }
        while (queue.TryDequeue(out var item))
        {
            var type = item.GetType();
            if (item is string) continue;
            if (item is Array array)
            {
                if (type.GetElementType()!.IsPrimitive) continue;
                foreach (var x in array) Reach(x, item, "[]");
            }
            else Fields(item, type, item, "");
        }

        var runs = from.Keys.OfType<RunState>().ToList();
        Console.WriteLine($"{from.Count:N0} objects reachable, {runs.Count} runs among them");
        var ways = new Dictionary<string, int>();
        foreach (var run in runs)
        {
            var way = new List<string>();
            for (object? at = run; at != null;) { var (parent, field) = from[at]; way.Add($"{field} -> {at.GetType().Name}"); at = parent; }
            way.Reverse();
            var text = string.Join("\n     ", way);
            ways[text] = ways.GetValueOrDefault(text) + 1;
        }
        foreach (var (way, times) in ways.OrderByDescending(w => w.Value).Take(8)) Console.WriteLine($"{times} x {way}");
        static long Size(object o) => o switch
        {
            string s => 2 * s.Length,
            Array a => (long)a.Length * (a.GetType().GetElementType() is { IsPrimitive: true } e ? System.Runtime.InteropServices.Marshal.SizeOf(e) : 8),
            _ => 40,
        };
        string Way(object o)
        {
            var way = new List<string>();
            for (object? at = o; at != null && way.Count < 9;) { var (parent, field) = from[at]; way.Add($"{field} ({at.GetType().Name})"); at = parent; }
            way.Reverse();
            return string.Join(" -> ", way);
        }
        foreach (var store in from.Keys.OfType<MegaCrit.Sts2.Core.Saves.Test.MockGodotFileIo>())
            foreach (var g in ((System.Collections.IEnumerable)store.Calls).Cast<ITuple>().GroupBy(t => $"{t[0]} {((object[]?)t[1])?.FirstOrDefault()}").OrderByDescending(g => g.Count()).Take(12))
                Console.WriteLine($"   file call {g.Count()} x {g.Key}, {g.Sum(t => ((object[]?)t[1])?.OfType<string>().Sum(s => (long)s.Length) ?? 0) >> 10:N0} kB");        Console.WriteLine($"all reachable: {from.Keys.Sum(Size) >> 20} MB");
        foreach (var o in from.Keys.OrderByDescending(Size).Take(8)) Console.WriteLine($"   {Size(o) >> 10:N0} kB {Way(o)}");
        foreach (var g in from.Keys.GroupBy(o => o.GetType()).OrderByDescending(g => g.Sum(Size)).Take(5)) Console.WriteLine($"   {g.Sum(Size) >> 10:N0} kB in {g.Count():N0} {g.Key.Name}, e.g. {Way(g.Last())}");
        foreach (var o in from.Keys.OfType<MegaCrit.Sts2.Core.Multiplayer.NetSingleplayerGameService>().Skip(1).Take(1)) Console.WriteLine($"   old game service: {Way(o)}");
        if (from.Count < 0) foreach (var g in from.Keys.GroupBy(o => o.GetType()).OrderByDescending(g => g.Count()).Take(12)) Console.WriteLine($"   {g.Count():N0} {g.Key.FullName}");
    }
}
