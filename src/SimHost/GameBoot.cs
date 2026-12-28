using System.Globalization;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Platform.Null;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Test;
using MegaCrit.Sts2.Core.TestSupport;

namespace SimHost;

/// <summary>Starts the game's rules without its graphics, sound, saves or network.</summary>
public static class GameBoot
{
    private const BindingFlags Any = BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    public static string GameDir = Environment.GetEnvironmentVariable("SIM_GAME_DIR") ?? "/opt/sts2lab/game";
    public static int GameErrors;
    public static string? FirstGameError;

    /// <summary>Every different error the game logged, and how often. The game's object numbers in brackets are left out, so one kind of error stays one entry.</summary>
    public static readonly Dictionary<string, int> Errors = [];

    /// <summary>Which game is being played, such as "ascension 10 seed 123", so that an error can be played again.</summary>
    public static string Where = "";

    /// <summary>Errors the game logs although nothing goes wrong, counted here instead of in GameErrors.</summary>
    public static int Harmless;
    private static object? _releaseInfo;
    // In a class of its own: the game's types cannot be found yet when GameBoot itself is set up.
    private static class Memory { public static readonly MockGodotFileIo Files = new("user://sim"); }
    private static System.Collections.IDictionary? _loadCounts;

    /// <summary>For checks only: write the progress file as the game does.</summary>
    public static bool KeepSaves = Environment.GetEnvironmentVariable("SIM_KEEP_SAVES") == "1";

    /// <summary>The game's test tools note every file call and every past game. Without this a long training fills the memory.</summary>
    public static void Forget()
    {
        Memory.Files.Calls.Clear();
        _loadCounts ??= (System.Collections.IDictionary)typeof(MegaCrit.Sts2.Core.Multiplayer.Game.NetLoadingHandle).GetField("_loadCounts", Any)!.GetValue(null)!;
        _loadCounts.Clear();
    }

    public static void Start()
    {
        EngineStub.Install();
        ReplaceEngineCalls();

        TestMode.TurnOnInternal();
        Set(typeof(ModManager), null, "State", ModManagerState.Skipped);
        Logger.GlobalLogLevel = LogLevel.Error;
        foreach (var t in Enum.GetValues<LogType>()) Logger.SetLogLevelForType(t, LogLevel.Error);

        // Saves live in memory only. The player's real save files are never opened.
        var saves = new SaveManager(Memory.Files, forceSynchronous: true);
        SaveManager.MockInstanceForTesting(saves);
        saves.InitProfileId(1);
        saves.InitSettingsDataForTest();
        saves.InitPrefsDataForTest();

        LoadText();
        AssemblyInfo.Init();
        ModelDb.Init();
        ModelIdSerializationCache.Init();
        ModelDb.InitIds();
        MessageTypes.Initialize();
        ActionTypes.Initialize();
    }

    /// <summary>Engine functions the rules still touch in test mode, answered with neutral values.</summary>
    private static void ReplaceEngineCalls()
    {
        var harmony = new Harmony("simhost");
        void Patch(MethodBase? target, string prefix) => harmony.Patch(
            target ?? throw new MissingMethodException("Target for " + prefix),
            prefix: new HarmonyMethod(typeof(GameBoot).GetMethod(prefix, Any)));

        Patch(AccessTools.Method(typeof(Godot.OS), "GetCmdlineArgs"), nameof(NoArgs));
        Patch(AccessTools.Method(typeof(Godot.OS), "HasFeature"), nameof(No));
        Patch(AccessTools.Method(typeof(Godot.Time), "GetTicksMsec"), nameof(ZeroTicks));
        Patch(AccessTools.Method(typeof(Godot.FileAccess), "FileExists", [typeof(string)]), nameof(No));
        Patch(AccessTools.Method(typeof(Godot.ResourceLoader), "Exists", [typeof(string), typeof(string)]), nameof(No));
        Patch(typeof(Godot.ResourceLoader).GetMethods().Single(m => m.Name == "Load" && !m.IsGenericMethod), nameof(NoResource));
        Patch(AccessTools.Method(typeof(Godot.Callable), "CallDeferred"), nameof(RunDeferred));
        Patch(AccessTools.Method(typeof(ConsoleLogPrinter), "Print"), nameof(CollectLog));
        Patch(typeof(NullPlatformUtilStrategy).GetConstructor(Type.EmptyTypes), nameof(PlainPlatform));

        Patch(AccessTools.Method(typeof(SaveManager), "SaveProgressFile"), nameof(NoProgressFile));

        var load = AccessTools.Method(typeof(ReleaseInfoManager), "LoadConfig");
        _releaseInfo = JsonSerializer.Deserialize(File.ReadAllText(Path.Combine(GameDir, "release_info.json")), load.ReturnType);
        Patch(load, nameof(GiveReleaseInfo));
    }

    // Nothing reads the progress file here, and writing it after every fight costs time and memory.
    private static bool NoProgressFile() => KeepSaves;

    private static bool NoArgs(ref string[] __result) { __result = []; return false; }
    private static bool No(ref bool __result) { __result = false; return false; }
    private static bool ZeroTicks(ref ulong __result) { __result = 0; return false; }
    private static bool NoResource(ref Godot.Resource? __result) { __result = null; return false; }
    private static bool GiveReleaseInfo(ref ReleaseInfo __result) { __result = (ReleaseInfo)_releaseInfo!; return false; }

    private static bool PlainPlatform(NullPlatformUtilStrategy __instance)
    {
        typeof(NullPlatformUtilStrategy).GetField("<LocalPlayerId>k__BackingField", Any)!.SetValue(__instance, 1UL);
        return false;
    }

    private static bool RunDeferred(ref Godot.Callable __instance)
    {
        if (__instance.Delegate is { } call && call.Method.GetParameters().Length == 0)
            SynchronizationContext.Current!.Post(_ => call.DynamicInvoke(), null);
        return false;
    }

    private static bool CollectLog(LogLevel logLevel, string text)
    {
        if (logLevel != LogLevel.Error) return false;
        if (IsHarmless(text)) { Harmless++; return false; }
        GameErrors++;
        FirstGameError ??= Where == "" ? text : $"[{Where}] {text}";  // in front, so that a shortened message still has it
        var kind = Numbers.Replace(text.Split('\n')[0], "");
        Errors[kind] = Errors.GetValueOrDefault(kind) + 1;
        return false;
    }

    private static readonly System.Text.RegularExpressions.Regex Numbers = new(@" \(\d+\)");

    /// <summary>A card that kills its own player is left on the game's stack of choices, and the game then logs an error about the next item
    /// on that stack. The run is over by then, so nothing goes wrong (seen with the Whispering Earring playing Monarch's Gaze).</summary>
    private static bool IsHarmless(string text) =>
        text.StartsWith("Tried to pop model", StringComparison.Ordinal) && FullRun.Current?.PlayerDead == true;

    /// <summary>Gives the game its own English text, read from files instead of through the engine.</summary>
    private static void LoadText()
    {
        var tables = new Dictionary<string, LocTable>();
        int entries = 0;
        foreach (var file in Directory.GetFiles(Path.Combine(GameDir, "loc"), "*.json"))
        {
            var rows = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(file))!;
            var name = Path.GetFileNameWithoutExtension(file);
            tables[name] = new LocTable(name, rows, null);
            entries += rows.Count;
        }
        var loc = (LocManager)RuntimeHelpers.GetUninitializedObject(typeof(LocManager));
        var english = CultureInfo.GetCultureInfo("en");
        Set(typeof(LocManager), loc, "_tables", tables);
        Set(typeof(LocManager), loc, "_engTables", tables);
        Set(typeof(LocManager), loc, "_languageKeyCount", new Dictionary<string, int> { ["eng"] = entries });
        var callbacks = typeof(LocManager).GetField("_localeChangeCallbacks", Any)!;
        callbacks.SetValue(loc, Activator.CreateInstance(callbacks.FieldType));
        Set(typeof(LocManager), loc, "CultureInfo", english);
        Set(typeof(LocManager), loc, "Language", "eng");
        Set(typeof(LocManager), loc, "StringComparer", StringComparer.Create(english, CompareOptions.None));
        Set(typeof(LocManager), loc, "ValidationErrors", Array.Empty<LocValidationError>());
        Set(typeof(LocManager), null, "Instance", loc);
        typeof(LocManager).GetMethod("LoadLocFormatters", Any)!.Invoke(loc, null);
    }

    private static void Set(Type type, object? target, string name, object value)
    {
        if (type.GetField(name, Any) is { } field) field.SetValue(target, value);
        else type.GetProperty(name, Any)!.GetSetMethod(true)!.Invoke(target, [value]);
    }
}
