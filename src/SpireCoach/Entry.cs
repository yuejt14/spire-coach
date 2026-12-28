using System;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes;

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
            _panel = new CoachPanel(tree, version);
            GD.Print($"[SpireCoach] panel ready, game {version}");
        }
        catch (Exception e)
        {
            GD.PrintErr($"[SpireCoach] start failed: {e}");
        }
    }
}