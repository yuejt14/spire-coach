using Godot;

namespace SpireCoach;

/// <summary>A small on-screen panel with the model's advice. It ignores the mouse, so it can never block a click.</summary>
public sealed class CoachPanel
{
    // spire-advisor uses F6-F11; stay clear so both can run side by side later.
    private const Key ToggleKey = Key.F3;
    private const int Shown = 4;
    private const double Every = 0.2;

    private readonly CanvasLayer _layer;
    private readonly Label _text;
    private readonly Advisor? _advisor;
    private readonly string _about;
    private bool _keyWasDown;
    private double _waited;
    private string? _failed;

    public CoachPanel(SceneTree tree, Advisor? advisor, string about)
    {
        _advisor = advisor;
        _about = about;
        _layer = new CanvasLayer { Name = "SpireCoach", Layer = 80 };

        PanelContainer panel = new() { Position = new Vector2(24, 140), MouseFilter = Control.MouseFilterEnum.Ignore };
        StyleBoxFlat style = new() { BgColor = new Color(0.07f, 0.08f, 0.12f, 0.88f), BorderColor = new Color(0.85f, 0.68f, 0.3f) };
        style.SetBorderWidthAll(2);
        style.SetCornerRadiusAll(8);
        style.SetContentMarginAll(14);
        panel.AddThemeStyleboxOverride("panel", style);

        _text = new Label { Text = about, MouseFilter = Control.MouseFilterEnum.Ignore };
        _text.AddThemeFontSizeOverride("font_size", 20);

        panel.AddChild(_text);
        _layer.AddChild(panel);
        tree.Root.AddChild(_layer);
        tree.Connect(SceneTree.SignalName.ProcessFrame, Callable.From(() => OnFrame(tree)));
    }

    private void OnFrame(SceneTree tree)
    {
        bool down = Input.IsKeyPressed(ToggleKey);
        if (down && !_keyWasDown)
        {
            _layer.Visible = !_layer.Visible;
            GD.Print($"[SpireCoach] panel visible: {_layer.Visible}");
        }
        _keyWasDown = down;

        _waited += tree.Root.GetProcessDeltaTime();
        if (_waited < Every || !_layer.Visible || _advisor == null) return;
        _waited = 0;
        try
        {
            _text.Text = Show(_advisor.Look());
            _failed = null;
        }
        catch (Exception e)
        {
            // Never into the game: the panel says it, the log keeps the details once.
            string kind = e.GetType().Name + ": " + e.Message;
            if (_failed != kind) GD.PrintErr($"[SpireCoach] advice failed: {e}");
            _failed = kind;
            _text.Text = $"{_about}\n\nNo advice here (an error, see the log).";
        }
    }

    private string Show(Advice? advice)
    {
        if (advice == null) return _about + "\n\nNothing to decide right now.";
        var lines = new List<string> { $"{advice.Place}: win chance {advice.WinChance:P0}" };
        foreach (var tip in advice.Tips.Take(Shown)) lines.Add($"{tip.Chance,4:P0}  {tip.Label}");
        if (advice.Options > Shown) lines.Add($"      ({advice.Options - Shown} more)");
        return string.Join("\n", lines);
    }
}
