using Godot;
using MegaCrit.Sts2.Core.Nodes.Cards;

namespace SpireCoach;

/// <summary>
/// A glowing line around an option that follows the shape of its own picture: a copy of the picture is drawn into a group
/// and a shader keeps only the rim. What has no plain picture (an enemy, the boss on the map) gets four corners instead.
/// </summary>
public sealed class Outline
{
    // The rim is measured in game pixels; "unit" is how many screen pixels one of them takes.
    private const string Code = """
        shader_type canvas_item;
        render_mode unshaded;
        uniform sampler2D screen : hint_screen_texture, repeat_disable, filter_linear;
        uniform vec4 tint : source_color = vec4(1.0, 0.8, 0.35, 1.0);
        uniform float unit = 1.0;
        uniform float glow = 1.0;
        float ring(vec2 at, vec2 px, float r, float turn) {
            float a = 0.0;
            for (int i = 0; i < 16; i++) {
                float w = (float(i) + turn) * TAU / 16.0;
                a = max(a, textureLod(screen, at + vec2(cos(w), sin(w)) * r * unit * px, 0.0).a);
            }
            return a;
        }
        void fragment() {
            float inside = smoothstep(0.25, 0.6, textureLod(screen, SCREEN_UV, 0.0).a);
            float line = smoothstep(0.25, 0.6, max(ring(SCREEN_UV, SCREEN_PIXEL_SIZE, 2.0, 0.0), ring(SCREEN_UV, SCREEN_PIXEL_SIZE, 4.0, 0.5)));
            float soft = 0.0;
            for (int i = 1; i <= 5; i++) soft += smoothstep(0.25, 0.6, ring(SCREEN_UV, SCREEN_PIXEL_SIZE, 4.0 + 2.4 * float(i), 0.5 * float(i))) / 5.0;
            float a = max(line, soft * soft * 0.55 * glow) * (1.0 - inside);
            COLOR = vec4(tint.rgb, a * tint.a);
        }
        """;

    private static readonly string[] CardParts = ["Frame", "TitleBanner", "AncientBanner", "EnergyIcon", "StarIcon"];
    private static readonly string[] Pictures = ["Background", "Image", "Icon", "Visual"];

    private readonly CanvasGroup _group = new() { FitMargin = 24, ClearMargin = 24, Visible = false };
    private readonly ShaderMaterial _shader = new() { Shader = new Shader { Code = Code } };
    private readonly List<Line2D> _corners = [];
    private readonly List<(CanvasItem From, Node2D Holder, CanvasItem Copy)> _parts = [];
    private Control? _on;

    public Outline(Node layer, Color color)
    {
        _shader.SetShaderParameter("tint", color);
        _group.Material = _shader;
        layer.AddChild(_group);
        for (int i = 0; i < 4; i++)
        {
            var line = new Line2D
            {
                Width = 5, DefaultColor = color, Visible = false, Antialiased = true, JointMode = Line2D.LineJointMode.Round,
                BeginCapMode = Line2D.LineCapMode.Round, EndCapMode = Line2D.LineCapMode.Round,
            };
            layer.AddChild(line);
            _corners.Add(line);
        }
    }

    /// <summary>Goes around this option from now on, or around nothing.</summary>
    public void Around(Control? on, bool corners = false)
    {
        _on = on;
        var from = on == null || corners ? [] : Shape(on);
        if (from.Count == _parts.Count && from.Zip(_parts).All(p => ReferenceEquals(p.First, p.Second.From) && Buttons.Alive(p.Second.From))) return;
        foreach (var (_, holder, _) in _parts) holder.QueueFree();
        _parts.Clear();
        foreach (var part in from)
        {
            CanvasItem copy = part switch
            {
                NinePatchRect n => new NinePatchRect
                {
                    RegionRect = n.RegionRect, PatchMarginLeft = n.PatchMarginLeft, PatchMarginTop = n.PatchMarginTop,
                    PatchMarginRight = n.PatchMarginRight, PatchMarginBottom = n.PatchMarginBottom, MouseFilter = Control.MouseFilterEnum.Ignore,
                },
                TextureRect t => new TextureRect
                {
                    ExpandMode = TextureRect.ExpandModeEnum.IgnoreSize, StretchMode = t.StretchMode, FlipH = t.FlipH, FlipV = t.FlipV,
                    MouseFilter = Control.MouseFilterEnum.Ignore,
                },
                Sprite2D s => new Sprite2D { Centered = s.Centered, Offset = s.Offset },
                _ => throw new InvalidOperationException(part.GetType().Name),
            };
            if (part.Name == "Frame")
            {
                // The frame is open where the card's art is: close it, or the line would run around the opening too.
                var art = new ColorRect { MouseFilter = Control.MouseFilterEnum.Ignore };
                copy.AddChild(art);
                art.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect, Control.LayoutPresetMode.Minsize, 14);
            }
            var holder = new Node2D();
            holder.AddChild(copy);
            _group.AddChild(holder);
            _parts.Add((part, holder, copy));
        }
    }

    /// <summary>Every frame: moves along with the option. The rectangle is the option's place on screen.</summary>
    public void Follow(bool seen, Rect2 area, float glow)
    {
        bool traced = _parts.Count > 0;
        _group.Visible = seen && traced;
        foreach (var line in _corners) line.Visible = seen && !traced;
        if (!seen || _on == null) return;
        if (!traced)
        {
            float arm = Math.Clamp(Math.Min(area.Size.X, area.Size.Y) * 0.2f, 10, 34);
            var box = area.Grow(6);
            for (int i = 0; i < 4; i++)
            {
                int x = i % 2, y = i / 2;
                var corner = box.Position + box.Size * new Vector2(x, y);
                _corners[i].Points = [corner + new Vector2(0, y == 0 ? arm : -arm), corner, corner + new Vector2(x == 0 ? arm : -arm, 0)];
                _corners[i].Modulate = new Color(1, 1, 1, 0.55f + 0.45f * glow);
            }
            return;
        }
        _shader.SetShaderParameter("glow", glow);
        _shader.SetShaderParameter("unit", _group.GetViewport().GetFinalTransform().Scale.X);
        foreach (var (from, holder, copy) in _parts)
        {
            holder.Visible = Buttons.Alive(from);
            if (!holder.Visible) continue;
            holder.Transform = from.GetGlobalTransformWithCanvas();
            switch (from)
            {
                case NinePatchRect n: ((NinePatchRect)copy).Texture = n.Texture; ((Control)copy).Size = n.Size; break;
                case TextureRect t: ((TextureRect)copy).Texture = t.Texture; ((Control)copy).Size = t.Size; break;
                case Sprite2D s: ((Sprite2D)copy).Texture = s.Texture; break;
            }
        }
    }

    /// <summary>The pictures that make up the option's shape.</summary>
    private static List<CanvasItem> Shape(Control on)
    {
        Node root = on.Name == "Hitbox" && on.GetParent() is { } holder ? holder : on;
        var cards = Buttons.All<NCard>(root).Where(c => c.IsVisibleInTree()).ToList();
        if (cards.Count > 0)
            // The frame counts even where the game hides it, on the Ancients' cards: those are of the same size.
            return cards.SelectMany(c => Buttons.All<TextureRect>(c).Where(t => CardParts.Contains(t.Name.ToString()) && t.Texture != null && (t.Name == "Frame" || t.IsVisibleInTree())))
                .Cast<CanvasItem>().ToList();
        var all = Buttons.All<CanvasItem>(root).Where(c => c.IsVisibleInTree() && c is TextureRect { Texture: not null } or NinePatchRect { Texture: not null } or Sprite2D { Texture: not null }).ToList();
        foreach (var name in Pictures)
            if (all.FirstOrDefault(c => c.Name == name) is { } picture) return [picture];
        return [];
    }
}
