using Godot;

namespace SpireCoach;

/// <summary>A small on-screen panel. It ignores the mouse, so it can never block a click.</summary>
public sealed class CoachPanel
{
    // spire-advisor uses F6-F11; stay clear so both can run side by side later.
    private const Key ToggleKey = Key.F3;

    private readonly CanvasLayer _layer;
    private bool _keyWasDown;

    public CoachPanel(SceneTree tree, string gameVersion)
    {
        _layer = new CanvasLayer { Name = "SpireCoach", Layer = 80 };

        PanelContainer panel = new() { Position = new Vector2(24, 140), MouseFilter = Control.MouseFilterEnum.Ignore };
        StyleBoxFlat style = new() { BgColor = new Color(0.07f, 0.08f, 0.12f, 0.88f), BorderColor = new Color(0.85f, 0.68f, 0.3f) };
        style.SetBorderWidthAll(2);
        style.SetCornerRadiusAll(8);
        style.SetContentMarginAll(14);
        panel.AddThemeStyleboxOverride("panel", style);

        Label text = new()
        {
            Text = $"Spire Coach is running\nGame {gameVersion}\n{ToggleKey}: show / hide",
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        text.AddThemeFontSizeOverride("font_size", 22);

        panel.AddChild(text);
        _layer.AddChild(panel);
        tree.Root.AddChild(_layer);
        tree.Connect(SceneTree.SignalName.ProcessFrame, Callable.From(OnFrame));
    }

    private void OnFrame()
    {
        bool down = Input.IsKeyPressed(ToggleKey);
        if (down && !_keyWasDown)
        {
            _layer.Visible = !_layer.Visible;
            GD.Print($"[SpireCoach] panel visible: {_layer.Visible}");
        }
        _keyWasDown = down;
    }
}