using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes;
using SimHost;

namespace SpireCoach;

/// <summary>The game calls Init once at startup. Errors are logged, never thrown into the game.</summary>
[ModInitializer(nameof(Init))]
public static class Entry
{
    private static CoachPanel? _panel;

    public static void Init()
    {
        GD.Print("[SpireCoach] init");
        Callable.From(() => { _ = StartAsync(); }).CallDeferred();
    }

    private static async Task StartAsync()
    {
        try
        {
            SceneTree tree = (SceneTree)Engine.GetMainLoop();
            while (NGame.Instance == null)
            {
                await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
            }

            string version = ReleaseInfoManager.Instance?.ReleaseInfo?.Version ?? "unknown";
            var (advisor, about) = LoadModel(version);
            _panel = new CoachPanel(tree, advisor, about);
            GD.Print($"[SpireCoach] panel ready, game {version}: {about.Replace('\n', ' ')}");
        }
        catch (Exception e)
        {
            GD.PrintErr($"[SpireCoach] start failed: {e}");
        }
    }

    /// <summary>Reads model.bin and model.json from the mod's folder (written by training/export_model.py).</summary>
    private static (Advisor? Advisor, string About) LoadModel(string version)
    {
        string head = $"Spire Coach · game {version}";
        try
        {
            // The mod's own folder; if the game loaded the mod from memory, the usual place in the game's folder.
            string? folder = new[] { Path.GetDirectoryName(typeof(Entry).Assembly.Location), Path.Combine(Path.GetDirectoryName(OS.GetExecutablePath()) ?? ".", "mods", "SpireCoach") }
                .FirstOrDefault(f => !string.IsNullOrEmpty(f) && File.Exists(Path.Combine(f, "model.bin")) && File.Exists(Path.Combine(f, "model.json")));
            if (folder == null) return (null, head + "\nNo model: put model.bin and model.json next to the mod.");
            string bin = Path.Combine(folder, "model.bin"), json = Path.Combine(folder, "model.json");
            GD.Print($"[SpireCoach] model from {folder}");
            using var meta = JsonDocument.Parse(File.ReadAllText(json));
            int unknown = Vocabulary.Load(meta.RootElement);
            var net = new EitherNet(); // regent's design or the bigger one: the file's size says which
            var weights = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(bin));
            net.Load(weights);
            LiveRules.Install();
            var root = meta.RootElement;
            string about = head + $"\nModel: {root.GetProperty("decisions").GetInt64() / 1e6:N0} M decisions";
            if (root.TryGetProperty("tested", out var tested) && tested.ValueKind == JsonValueKind.Object)
                about += $", wins {tested.GetProperty("won").GetDouble():P0} at Ascension {tested.GetProperty("ascension").GetInt32()}";
            if (unknown > 0) about += $"\nNote: {unknown} things in this game are new to the model.";
            return (new Advisor(net), about);
        }
        catch (Exception e)
        {
            GD.PrintErr($"[SpireCoach] model not loaded: {e}");
            return (null, head + "\nThe model could not be loaded (see the log).");
        }
    }
}
