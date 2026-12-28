using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Runs;

namespace SimHost;

/// <summary>
/// Sums up what lies ahead on the map, as a player would by tracing the lines: for every kind of room
/// the fewest and most a route can still visit, and how soon the next campfire, shop and elite can come.
/// </summary>
public sealed class MapView
{
    public const int Size = 16;
    private const int Kinds = 6, Far = 20;
    private static readonly MapPointType[] Counted = [MapPointType.Monster, MapPointType.Elite, MapPointType.RestSite, MapPointType.Shop, MapPointType.Treasure, MapPointType.Unknown];
    private static readonly int[] Awaited = [2, 3, 1]; // campfire, shop, elite

    private sealed class Ahead
    {
        public readonly int[] Fewest = new int[Kinds], Most = new int[Kinds], Next = [Far, Far, Far];
        public int Floors;
    }

    private readonly Dictionary<MapPoint, Ahead> _known = [];
    private ActMap? _map;
    private int _floor = -1;

    private void Refresh(RunState state)
    {
        if (ReferenceEquals(_map, state.Map) && _floor == state.TotalFloor) return;
        _known.Clear();
        _map = state.Map;
        _floor = state.TotalFloor;
    }

    /// <summary>The way ahead from where the player stands.</summary>
    public void Here(RunState state, Span<float> to)
    {
        if (state.Map == null) return;
        Refresh(state);
        if (state.CurrentMapPoint is { } here) Write(Beyond(here), to);
        else if (state.Map.StartingMapPoint is { } start) Write(From(start), to);
    }

    /// <summary>The way ahead if the player goes to this point, including the point itself.</summary>
    public void Via(RunState state, MapPoint point, Span<float> to)
    {
        Refresh(state);
        Write(From(point), to);
    }

    private Ahead From(MapPoint point)
    {
        if (_known.TryGetValue(point, out var known)) return known;
        var ahead = Beyond(point);
        int kind = Array.IndexOf(Counted, point.PointType);
        for (int i = 0; i < 3; i++) ahead.Next[i] = Awaited[i] == kind ? 0 : Math.Min(Far, ahead.Next[i] + 1);
        if (kind >= 0) { ahead.Fewest[kind]++; ahead.Most[kind]++; }
        ahead.Floors++;
        return _known[point] = ahead;
    }

    private Ahead Beyond(MapPoint point)
    {
        var all = new Ahead();
        bool first = true;
        foreach (var child in point.Children)
        {
            var one = From(child);
            for (int i = 0; i < Kinds; i++)
            {
                all.Fewest[i] = first ? one.Fewest[i] : Math.Min(all.Fewest[i], one.Fewest[i]);
                all.Most[i] = Math.Max(all.Most[i], one.Most[i]);
            }
            for (int i = 0; i < 3; i++) all.Next[i] = Math.Min(all.Next[i], one.Next[i]);
            all.Floors = Math.Max(all.Floors, one.Floors);
            first = false;
        }
        return all;
    }

    private static void Write(Ahead a, Span<float> to)
    {
        for (int i = 0; i < Kinds; i++) { to[i] = a.Fewest[i] / 4f; to[Kinds + i] = a.Most[i] / 4f; }
        for (int i = 0; i < 3; i++) to[2 * Kinds + i] = a.Next[i] / 10f;
        to[15] = a.Floors / 16f;
    }
}
