using System.Buffers.Binary;
using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;

namespace SimHost;

/// <summary>
/// Some cards, monsters and events shake the screen or play a sound without first checking that there is
/// a screen, and would crash here. In all of them, a call on a screen object that does not exist now does nothing.
/// Pauses on the real clock (for animations) take no time.
/// </summary>
public static class MissingScreens
{
    private const BindingFlags Own = BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
    private static readonly ModuleBuilder Module = AssemblyBuilder.DefineDynamicAssembly(new("SafeScreenCalls"), AssemblyBuilderAccess.Run).DefineDynamicModule("m");
    private static readonly Dictionary<MethodInfo, MethodInfo> Safe = [];

    /// <summary>How many of the game's methods were made safe.</summary>
    public static int Count { get; private set; }

    /// <summary>Methods with a pause that could not be changed. None of them may be needed in a run.</summary>
    public static readonly List<string> Skipped = [];
    public static readonly List<string> Outside = [];

    public static void Install()
    {
        var harmony = new Harmony("simhost.missingscreens");
        Dictionary<int, bool> known = [], knownPauses = [];
        foreach (var type in typeof(MegaCrit.Sts2.Core.Models.EventModel).Assembly.GetTypes())
        {
            if (type.ContainsGenericParameters || type.Namespace is not { } space) continue;
            if (!space.StartsWith("MegaCrit.Sts2.Core") || space.StartsWith("MegaCrit.Sts2.Core.Nodes") || space.StartsWith("MegaCrit.Sts2.Core.Multiplayer")) continue;
            bool content = space.StartsWith("MegaCrit.Sts2.Core.Models") || space.StartsWith("MegaCrit.Sts2.Core.Events");
            foreach (var method in type.GetMethods(Own))
            {
                if (method.IsAbstract || method.ContainsGenericParameters || method.GetMethodBody()?.GetILAsByteArray() is not { } code) continue;
                if (!Calls(code, method.Module, content ? known : knownPauses, content ? m => OnScreenObject(m) || IsPause(m) : IsPause)) continue;
                try { harmony.Patch(method, transpiler: new HarmonyMethod(typeof(MissingScreens), nameof(MakeSafe))); Count++; }
                catch (InvalidOperationException) when (!content) { Skipped.Add($"{type.FullName}.{method.Name}"); }
                if (!content) Outside.Add($"{type.FullName!.Replace("MegaCrit.Sts2.Core.", "")}");
            }
        }
    }

    private static bool Calls(byte[] code, Module module, Dictionary<int, bool> known, Func<MethodInfo, bool> wanted)
    {
        for (int i = 0; i + 5 <= code.Length; i++)
        {
            if (code[i] is not (0x28 or 0x6F) || code[i + 4] is not (0x06 or 0x0A or 0x2B)) continue; // call, callvirt
            int token = BinaryPrimitives.ReadInt32LittleEndian(code.AsSpan(i + 1));
            if (!known.TryGetValue(token, out bool found))
            {
                try { found = module.ResolveMethod(token) is MethodInfo m && wanted(m); }
                catch (Exception) { found = false; } // not a call after all, only bytes that look like one
                known[token] = found;
            }
            if (found) return true;
        }
        return false;
    }

    private static bool IsPause(MethodInfo m) => m.DeclaringType == typeof(Task) && m.Name == nameof(Task.Delay);
    private static Task NoPause(int _) => Task.CompletedTask;
    private static Task NoPause(int _, CancellationToken __) => Task.CompletedTask;
    private static Task NoPause(TimeSpan _) => Task.CompletedTask;
    private static Task NoPause(TimeSpan _, CancellationToken __) => Task.CompletedTask;

    private static bool OnScreenObject(MethodInfo m) => !m.IsStatic && m.IsPublic && !m.ContainsGenericParameters && m.DeclaringType!.IsVisible
        && typeof(Godot.Node).IsAssignableFrom(m.DeclaringType);

    private static IEnumerable<CodeInstruction> MakeSafe(IEnumerable<CodeInstruction> code)
    {
        foreach (var line in code)
        {
            if ((line.opcode == OpCodes.Call || line.opcode == OpCodes.Callvirt) && line.operand is MethodInfo m && OnScreenObject(m))
            {
                line.opcode = OpCodes.Call;
                line.operand = SafeCall(m);
            }
            else if (line.operand is MethodInfo pause && IsPause(pause))
                line.operand = typeof(MissingScreens).GetMethod(nameof(NoPause), Own, pause.GetParameters().Select(q => q.ParameterType).ToArray());
            yield return line;
        }
    }

    /// <summary>A method that does the same call, or nothing if the screen object is missing.</summary>
    private static MethodInfo SafeCall(MethodInfo m)
    {
        if (Safe.TryGetValue(m, out var made)) return made;
        var type = Module.DefineType("C" + Safe.Count, TypeAttributes.Public | TypeAttributes.Abstract | TypeAttributes.Sealed);
        Type[] inputs = [m.DeclaringType!, .. m.GetParameters().Select(q => q.ParameterType)];
        var il = type.DefineMethod("Call", MethodAttributes.Public | MethodAttributes.Static, m.ReturnType, inputs).GetILGenerator();
        var missing = il.DefineLabel();
        il.Emit(OpCodes.Ldarg_0);
        il.Emit(OpCodes.Brfalse, missing);
        for (int i = 0; i < inputs.Length; i++) il.Emit(OpCodes.Ldarg, (short)i);
        il.Emit(OpCodes.Callvirt, m);
        il.Emit(OpCodes.Ret);
        il.MarkLabel(missing);
        if (m.ReturnType == typeof(Task)) il.Emit(OpCodes.Call, typeof(Task).GetProperty(nameof(Task.CompletedTask))!.GetMethod!);
        else if (m.ReturnType != typeof(void))
        {
            var nothing = il.DeclareLocal(m.ReturnType);
            il.Emit(OpCodes.Ldloca, nothing);
            il.Emit(OpCodes.Initobj, m.ReturnType);
            il.Emit(OpCodes.Ldloc, nothing);
        }
        il.Emit(OpCodes.Ret);
        return Safe[m] = type.CreateType().GetMethod("Call")!;
    }
}