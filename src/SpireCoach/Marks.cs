using Godot;
using SimHost;

namespace SpireCoach;

/// <summary>
/// Writes the model's chance next to every option on screen: a gold outline around its favourite, a small tag on the others,
/// and red corners around the enemy it would aim at. Everything lets the mouse through and follows the game's own nodes.
/// </summary>
public sealed class Marks
{
    private const int Most = 14;

    private sealed class Mark
    {
        public required StyleBoxFlat Back;
        public required Label Tag;
        public Control? On;
        public Outline? Line;
    }

    private readonly CanvasLayer _layer = new() { Name = "SpireCoachMarks", Layer = 79 };
    private readonly List<Mark> _marks = [];
    private readonly Outline _best, _enemy;
    private readonly Dictionary<Tip, Control> _known = new(ReferenceEqualityComparer.Instance);
    private Advice? _advice;
    private int _used;
    private double _time;

    public Marks(Node parent)
    {
        parent.AddChild(_layer);
        _best = new Outline(_layer, Look.Gold);
        _enemy = new Outline(_layer, Look.Red);
    }

    public void Clear()
    {
        foreach (var m in _marks) { m.On = null; m.Tag.Visible = false; }
        _used = 0;
        _best.Follow(false, default, 0);
        _enemy.Follow(false, default, 0);
    }

    public void Show(Advice advice, Font? font)
    {
        if (!ReferenceEquals(advice, _advice)) { _known.Clear(); _advice = advice; }
        Clear();
        var taken = new HashSet<ulong>();
        // The Crystal Sphere has a choice for every cell: only the best few get a tag there.
        int most = advice.All[0].Between?.Kind == RunOptionKind.Dig ? 3 : Most;
        var best = advice.All[0];
        foreach (var tip in advice.All)
        {
            if (_used >= most) break;
            if (!_known.TryGetValue(tip, out var on) || !Buttons.Alive(on) || !on.IsVisibleInTree())
            {
                if (Buttons.Of(tip) is not { } found || !Buttons.Alive(found)) continue;
                _known[tip] = on = found;
            }
            if (!taken.Add(on.GetInstanceId())) continue; // the same card aimed at another enemy: its best target counts
            bool first = ReferenceEquals(tip, best);
            Put(on, Percent(tip.Chance), first ? _best : null, first ? Look.Gold : Look.Tag, first ? Look.Ink : Look.Cream, font);
            if (first) _best.Around(on);
        }
        if (Buttons.Enemy(best) is { } enemy && Buttons.Alive(enemy))
        {
            Put(enemy, "target", _enemy, Look.DarkRed, Look.Cream, font);
            _enemy.Around(enemy, corners: true);
        }
        Follow(0);
    }

    public static string Percent(float chance) => chance >= 0.995f ? "100%" : chance < 0.01f ? "<1%" : $"{chance * 100:0}%";

    private void Put(Control on, string text, Outline? line, Color back, Color ink, Font? font)
    {
        if (_used == _marks.Count) _marks.Add(Make());
        var m = _marks[_used++];
        (m.On, m.Line) = (on, line);
        m.Tag.Text = text;
        m.Back.BgColor = back;
        m.Tag.AddThemeColorOverride("font_color", ink);
        if (font != null) m.Tag.AddThemeFontOverride("font", font);
        m.Tag.AddThemeFontSizeOverride("font_size", line == _best ? 24 : 20);
    }

    private Mark Make()
    {
        var back = new StyleBoxFlat { BorderColor = new Color(Look.Gold, 0.6f) };
        back.SetBorderWidthAll(1);
        back.SetCornerRadiusAll(7);
        back.ContentMarginLeft = back.ContentMarginRight = 9;
        back.ContentMarginTop = back.ContentMarginBottom = 2;
        var tag = new Label { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false, ZIndex = 1 };
        tag.AddThemeStyleboxOverride("normal", back);
        _layer.AddChild(tag);
        return new Mark { Back = back, Tag = tag };
    }

    /// <summary>Every frame: cards move and the map scrolls, so the marks go along.</summary>
    public void Follow(double passed)
    {
        _time += passed;
        float glow = 0.75f + 0.25f * MathF.Sin((float)_time * 4);
        for (int i = 0; i < _used; i++)
        {
            var m = _marks[i];
            Rect2 r = default;
            bool seen = Buttons.Alive(m.On) && m.On!.IsVisibleInTree() && (r = Area(m.On)).Size is { X: >= 4, Y: >= 4 } && m.On.GetViewportRect().Intersects(r);
            m.Line?.Follow(seen, r, glow);
            m.Tag.Visible = seen;
            if (!seen) continue;
            var screen = m.On!.GetViewportRect().Size;
            bool row = r.Size.X > 380 && r.Size.X > 2.5f * r.Size.Y; // wide buttons are stacked: stay inside them
            const float space = 10; // room for the outline
            m.Tag.ResetSize();
            var size = m.Tag.Size;
            // A card in the hand is turned: its tag sits over the middle of its own upper edge.
            var where = m.On!.GetGlobalTransformWithCanvas();
            var top = Math.Abs(where.Rotation) is > 0.01f and < 1 ? where * new Vector2(m.On.Size.X / 2, 0) : new Vector2(r.Position.X + r.Size.X / 2, r.Position.Y);
            var at = row ? new Vector2(r.End.X - size.X - 14, r.Position.Y + (r.Size.Y - size.Y) / 2) : new Vector2(top.X - size.X / 2, top.Y - space - size.Y);
            if (at.Y < 0) at.Y = r.End.Y + space; // the potions at the top edge
            m.Tag.Position = new Vector2(Math.Clamp(at.X, 0, Math.Max(0, screen.X - size.X)), Math.Clamp(at.Y, 0, Math.Max(0, screen.Y - size.Y)));
        }
    }

    /// <summary>Where a node is on screen, turned and scaled as it is. Some holders have no size of their own: then their children count.</summary>
    private static Rect2 Area(Control c, int depth = 0)
    {
        var where = c.GetGlobalTransformWithCanvas();
        var r = new Rect2(where * Vector2.Zero, Vector2.Zero).Expand(where * new Vector2(c.Size.X, 0)).Expand(where * new Vector2(0, c.Size.Y)).Expand(where * c.Size);
        if (r.Size is { X: >= 4, Y: >= 4 } || depth > 3) return r;
        Rect2? all = null;
        foreach (var child in c.GetChildren().OfType<Control>())
            if (child.IsVisibleInTree() && Area(child, depth + 1) is { Size: { X: >= 4, Y: >= 4 } } part) all = all?.Merge(part) ?? part;
        return all ?? r;
    }
}
