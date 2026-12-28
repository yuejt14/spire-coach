using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.InteropServices;

namespace SimHost;

/// <summary>
/// Stands in for the Godot engine, which is not present outside the game.
/// GodotSharp calls the engine through a table of native function pointers. We fill that table with
/// functions that do nothing and return zero. Each one is emitted with the exact return type of its
/// table entry, so the runtime takes care of the calling convention on both Linux and Windows.
/// Arguments can be ignored because the caller cleans them up on x64.
/// </summary>
public static class EngineStub
{
    public static int Count { get; private set; }

    public static void Install()
    {
        var funcs = typeof(Godot.GodotObject).Assembly.GetType("Godot.NativeInterop.NativeFuncs", true)!;
        var table = funcs.GetNestedType("UnmanagedCallbacks", BindingFlags.Public | BindingFlags.NonPublic)
            ?? throw new MissingMemberException("NativeFuncs.UnmanagedCallbacks");
        var fields = table.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .OrderBy(f => Marshal.OffsetOf(table, f.Name).ToInt64()).ToArray();
        int size = Marshal.SizeOf(table);
        if (size != fields.Length * IntPtr.Size) throw new InvalidOperationException("Unexpected engine table layout.");

        var returnTypes = fields.Select(f => f.FieldType.GetFunctionPointerReturnType()).ToArray();
        var type = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName("EngineStubs"), AssemblyBuilderAccess.Run)
            .DefineDynamicModule("EngineStubs")
            .DefineType("Stubs", TypeAttributes.Public | TypeAttributes.Abstract | TypeAttributes.Sealed);
        var marker = new CustomAttributeBuilder(typeof(UnmanagedCallersOnlyAttribute).GetConstructor(Type.EmptyTypes)!, []);
        var names = new Dictionary<Type, string>();
        foreach (var t in returnTypes.Select(Blittable).Distinct())
        {
            names[t] = "Zero" + names.Count;
            var m = type.DefineMethod(names[t], MethodAttributes.Public | MethodAttributes.Static, t, Type.EmptyTypes);
            m.SetCustomAttribute(marker);
            var il = m.GetILGenerator();
            if (t != typeof(void))
            {
                var zero = il.DeclareLocal(t);
                il.Emit(OpCodes.Ldloca, zero);
                il.Emit(OpCodes.Initobj, t);
                il.Emit(OpCodes.Ldloc, zero);
            }
            il.Emit(OpCodes.Ret);
        }

        var built = type.CreateType();
        var pointers = Marshal.AllocHGlobal(size);
        for (int i = 0; i < fields.Length; i++)
        {
            var handle = built.GetMethod(names[Blittable(returnTypes[i])])!.MethodHandle;
            Marshal.WriteIntPtr(pointers, i * IntPtr.Size, handle.GetFunctionPointer());
        }
        funcs.GetMethod("Initialize", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!
            .Invoke(null, [pointers, size]);
        Count = fields.Length;
    }

    private static Type Blittable(Type t) =>
        t.IsPointer || t.IsFunctionPointer ? typeof(IntPtr) : t.IsEnum ? Enum.GetUnderlyingType(t) : t;
}
