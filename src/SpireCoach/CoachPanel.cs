using Godot;
using MegaCrit.Sts2.addons.mega_text;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;

namespace SpireCoach;

/// <summary>The mod's colours.</summary>
public static class Look
{
    public static readonly Color Gold = new(0.89f, 0.72f, 0.37f), DimGold = new(0.62f, 0.50f, 0.30f), Cream = new(0.95f, 0.91f, 0.82f), Muted = new(0.66f, 0.64f, 0.60f);
    public static readonly Color Green = new(0.42f, 0.86f, 0.55f), Red = new(0.92f, 0.43f, 0.35f), DarkRed = new(0.50f, 0.16f, 0.13f, 0.94f), Blue = new(0.36f, 0.70f, 0.80f);
    public static readonly Color Dark = new(0.05f, 0.065f, 0.09f, 0.90f), Tag = new(0.07f, 0.09f, 0.12f, 0.90f), Ink = new(0.09f, 0.07f, 0.04f);

    public static Color ForChance(float win) => win >= 0.6f ? Green : win >= 0.3f ? Gold : Red;
}

/// <summary>
/// The overlay: chances on the options themselves (Marks) and a panel with the win chance and the best choices.
/// F3 shows or hides the hints, F4 starts or stops AI play. Only the panel's title line takes the mouse, to drag it.
/// </summary>
public sealed class CoachPanel
{
    // spire-advisor uses F6-F11; stay clear so both can run side by side.
    private const Key HintKey = Key.F3, PlayKey = Key.F4;
    private const int Shown = 4;
    private const float BarWidth = 110;
    private const double Every = 0.2;
    private const string PlaceFile = "user://spire_coach_place.txt";

    private sealed record Row(PanelContainer Root, StyleBoxFlat Back, Label Rank, Label Text, ColorRect Fill, Label Chance);

    private readonly CanvasLayer _layer = new() { Name = "SpireCoach", Layer = 80 };
    private readonly PanelContainer _panel = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
    private readonly VBoxContainer _hints = new() { MouseFilter = Control.MouseFilterEnum.Ignore };
    private readonly Control _title;
    private readonly Label _win, _where, _note, _keys, _play;
    private readonly List<Row> _rows = [];
    private readonly List<Label> _labels = [];
    private readonly Marks _marks;
    private readonly Advisor? _advisor;
    private readonly AutoPlay? _auto;
    private readonly string _about;
    private Font? _font;
    private bool _hintWasDown, _playWasDown, _show = true;
    private double _waited, _fontWait, _news;
    private string _said = "";
    private Vector2? _dragFrom;
    private Vector2? _place; // where the player dragged it: the distance from the right edge, and from the top
    private string? _failed;
    private int _failures;

    public CoachPanel(SceneTree tree, Advisor? advisor, string about)
    {
        _advisor = advisor;
        _auto = advisor == null ? null : new AutoPlay(advisor);
        _about = about;
        _marks = new Marks(tree.Root);

        var style = new StyleBoxFlat { BgColor = Look.Dark, BorderColor = new Color(Look.Gold, 0.85f), ShadowColor = new Color(0, 0, 0, 0.45f), ShadowSize = 10 };
        style.SetBorderWidthAll(2);
        style.SetCornerRadiusAll(10);
        style.SetContentMarginAll(12);
        _panel.AddThemeStyleboxOverride("panel", style);
        var all = Column(_panel, 4);

        var head = Line(all, 10);
        head.MouseFilter = Control.MouseFilterEnum.Stop;
        head.MouseDefaultCursorShape = Control.CursorShape.Drag;
        head.GuiInput += Drag;
        _title = head;
        Text(head, "Spire Coach", 21, Look.Gold);
        _play = Text(head, "", 16, Look.Green);
        _play.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _play.HorizontalAlignment = HorizontalAlignment.Right;

        _hints.AddThemeConstantOverride("separation", 4);
        all.AddChild(_hints);
        _win = Text(_hints, "", 22, Look.Cream);
        _where = Text(_hints, "", 16, Look.Gold);
        var rule = new HSeparator { MouseFilter = Control.MouseFilterEnum.Ignore };
        rule.AddThemeStyleboxOverride("separator", new StyleBoxLine { Color = new Color(Look.Gold, 0.4f), Thickness = 1 });
        _hints.AddChild(rule);
        for (int i = 0; i < Shown; i++) _rows.Add(MakeRow());
        _note = Text(_hints, about, 16, Look.Muted);
        _keys = Text(_hints, "F3 hints · F4 let the AI play", 14, Look.DimGold);

        _layer.AddChild(_panel);
        tree.Root.AddChild(_layer);
        _panel.CustomMinimumSize = new Vector2(430, 0);
        _place = ReadPlace();
        Place();
        Show(null);
        tree.Connect(SceneTree.SignalName.ProcessFrame, Callable.From(() => OnFrame(tree)));
    }

    // ---- every frame ----

    private void OnFrame(SceneTree tree)
    {
        double passed = tree.Root.GetProcessDeltaTime();
        try
        {
            bool alt = Input.IsKeyPressed(Key.Alt);
            if (Pressed(HintKey, ref _hintWasDown))
            {
                _show = !_show;
                GD.Print($"[SpireCoach] hints: {_show}");
                if (!_show) _marks.Clear();
                _waited = Every;
            }
            if (Pressed(PlayKey, ref _playWasDown) && !alt) { _auto?.Toggle(); _waited = Every; }
            FindFont(tree, passed);
            _marks.Follow(passed);
            Place();

            _waited += passed;
            if (_waited < Every) return;
            double since = _waited;
            _waited = 0;
            bool playing = _auto?.On == true;
            _hints.Visible = _show;
            if (_advisor != null && (_show || playing))
            {
                var advice = _advisor.Look();
                if (_show)
                {
                    Show(advice);
                    if (advice != null && !_advisor.Covered) _marks.Show(advice, _font); else _marks.Clear();
                }
                _auto!.Step(advice, since);
            }
            _play.Text = _auto == null ? "" : _auto.On ? _auto.Status + " · F4 stops" : _auto.Status;
            _play.AddThemeColorOverride("font_color", _auto?.On == true ? Look.Green : Look.Muted);
            // With the hints off the panel still tells for a while why AI play stopped or cannot start.
            _news = _play.Text == _said ? _news - since : 6;
            _said = _play.Text;
            _panel.Visible = _show || playing || _news > 0 && _said.Length > 0;
            _panel.ResetSize();
            Place();
            _failed = null;
            _failures = 0;
        }
        catch (Exception e)
        {
            // Never into the game: the panel says it, the log keeps the details once.
            string kind = e.GetType().Name + ": " + e.Message;
            if (_failed != kind) GD.PrintErr($"[SpireCoach] failed: {e}");
            _failed = kind;
            _marks.Clear();
            if (++_failures >= 10) _auto?.Stop("AI play stopped: an error, see the log"); // a room that is still being built can fail for a moment
            Show(null);
            _note.Text = "No advice here (an error, see the log).";
        }
    }

    private static bool Pressed(Key key, ref bool was)
    {
        bool down = Input.IsKeyPressed(key), now = down && !was;
        was = down;
        return now;
    }

    // ---- what the panel says ----

    private void Show(Advice? advice)
    {
        _win.Visible = _where.Visible = advice != null;
        _note.Visible = advice == null;
        _note.Text = _about + (_advisor == null ? "" : "\nNothing to decide right now.");
        if (advice != null)
        {
            _win.Text = $"Win chance {advice.WinChance * 100:0}%";
            _win.AddThemeColorOverride("font_color", Look.ForChance(advice.WinChance));
            _where.Text = $"{advice.Place} · {advice.Where}";
        }
        for (int i = 0; i < Shown; i++)
        {
            var (root, back, rank, text, fill, chance) = _rows[i];
            var tip = advice != null && i < advice.Tips.Count ? advice.Tips[i] : null;
            root.Visible = tip != null;
            if (tip == null) continue;
            var ink = i == 0 ? Look.Gold : Look.Cream;
            back.BgColor = i == 0 ? new Color(Look.Gold, 0.14f) : new Color(0, 0, 0, 0);
            rank.Text = $"{i + 1}";
            text.Text = tip.Label + (tip.Same > 1 ? $" (x{tip.Same})" : "");
            text.AddThemeColorOverride("font_color", ink);
            fill.Color = i == 0 ? Look.Gold : Look.Blue;
            fill.Size = new Vector2(Math.Max(2, BarWidth * tip.Chance), 10);
            chance.Text = Marks.Percent(tip.Chance);
            chance.AddThemeColorOverride("font_color", ink);
        }
    }

    // ---- building blocks ----

    private Row MakeRow()
    {
        var back = new StyleBoxFlat();
        back.SetCornerRadiusAll(5);
        back.ContentMarginLeft = back.ContentMarginRight = 6;
        back.ContentMarginTop = back.ContentMarginBottom = 1;
        var root = new PanelContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        root.AddThemeStyleboxOverride("panel", back);
        _hints.AddChild(root);
        var line = Line(root, 8);
        var rank = Text(line, "", 15, Look.DimGold);
        rank.CustomMinimumSize = new Vector2(16, 0);
        var text = Text(line, "", 17, Look.Cream);
        text.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        text.ClipText = true;
        text.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;
        var bar = new Control { CustomMinimumSize = new Vector2(BarWidth, 10), SizeFlagsVertical = Control.SizeFlags.ShrinkCenter, MouseFilter = Control.MouseFilterEnum.Ignore };
        bar.AddChild(new ColorRect { Color = new Color(1, 1, 1, 0.09f), Size = new Vector2(BarWidth, 10), MouseFilter = Control.MouseFilterEnum.Ignore });
        var fill = new ColorRect { MouseFilter = Control.MouseFilterEnum.Ignore };
        bar.AddChild(fill);
        line.AddChild(bar);
        var chance = Text(line, "", 17, Look.Cream);
        chance.CustomMinimumSize = new Vector2(52, 0);
        chance.HorizontalAlignment = HorizontalAlignment.Right;
        return new Row(root, back, rank, text, fill, chance);
    }

    private static VBoxContainer Column(Control parent, int space)
    {
        var box = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        box.AddThemeConstantOverride("separation", space);
        parent.AddChild(box);
        return box;
    }

    private static HBoxContainer Line(Control parent, int space)
    {
        var box = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        box.AddThemeConstantOverride("separation", space);
        parent.AddChild(box);
        return box;
    }

    private Label Text(Control parent, string text, int size, Color color)
    {
        var label = new Label { Text = text, MouseFilter = Control.MouseFilterEnum.Ignore, VerticalAlignment = VerticalAlignment.Center };
        label.AddThemeFontSizeOverride("font_size", size);
        label.AddThemeColorOverride("font_color", color);
        label.AddThemeColorOverride("font_outline_color", new Color(0, 0, 0, 0.85f));
        label.AddThemeConstantOverride("outline_size", 3);
        parent.AddChild(label);
        _labels.Add(label);
        return label;
    }

    /// <summary>Borrows the game's own font from one of its labels, once there is one.</summary>
    private void FindFont(SceneTree tree, double passed)
    {
        if (_font != null || (_fontWait += passed) < 1) return;
        _fontWait = 0;
        if (Buttons.All<MegaLabel>(tree.Root).FirstOrDefault(l => l.IsVisibleInTree() && l.HasThemeFontOverride("font")) is not { } label) return;
        _font = label.GetThemeFont("font");
        foreach (var mine in _labels) mine.AddThemeFontOverride("font", _font);
    }

    // ---- moving the panel ----

    private void Drag(InputEvent e)
    {
        if (e is InputEventMouseButton { ButtonIndex: MouseButton.Left } button)
        {
            if (button.Pressed) _dragFrom = button.GlobalPosition - _panel.Position;
            else if (_dragFrom != null)
            {
                _dragFrom = null;
                using var file = Godot.FileAccess.Open(PlaceFile, Godot.FileAccess.ModeFlags.Write);
                if (_place is { } place) file?.StoreString($"{(int)place.X} {(int)place.Y}");
            }
            _title.AcceptEvent();
        }
        else if (e is InputEventMouseMotion move && _dragFrom is { } from)
        {
            var at = move.GlobalPosition - from;
            _place = new Vector2(_panel.GetViewportRect().Size.X - at.X - _panel.Size.X, at.Y);
            Place();
            _title.AcceptEvent();
        }
    }

    /// <summary>Hangs the panel from the right edge, away from the game's own displays on the left. A long text makes it wider to the left.</summary>
    private void Place()
    {
        var screen = _panel.GetViewportRect().Size;
        // On the map the legend is in that corner, ending 203 below the middle; the panel goes under it.
        var (right, top) = _place ?? new Vector2(24, NMapScreen.Instance is { IsOpen: true } ? screen.Y / 2 + 212 : 140);
        var most = (screen - _panel.Size).Max(Vector2.Zero);
        _panel.Position = new Vector2(most.X - right, top).Clamp(Vector2.Zero, most);
    }

    private static Vector2? ReadPlace()
    {
        try
        {
            if (Godot.FileAccess.FileExists(PlaceFile))
            {
                using var file = Godot.FileAccess.Open(PlaceFile, Godot.FileAccess.ModeFlags.Read);
                if (file?.GetAsText().Split(' ') is [var x, var y]) return new Vector2(int.Parse(x), int.Parse(y));
            }
        }
        catch (Exception e) { GD.PrintErr($"[SpireCoach] the panel's place could not be read: {e.Message}"); }
        return null;
    }
}
