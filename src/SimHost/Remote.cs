using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;

namespace SimHost;

/// <summary>Something that scores the options of a decision: the model in this process, or one on the graphics card.</summary>
public interface IScorer
{
    void Run(Observation o);
    float[] Scores { get; }
    /// <summary>How much more the run is expected to bring, and the chance to win it.</summary>
    float Value { get; }
    float WinChance { get; }
}

/// <summary>
/// Asks the trainer to score a decision. Many games ask at once and the graphics card answers them together.
/// The question goes through memory both programs share: one slot per game. The layout must match training/actor.py.
/// </summary>
public sealed unsafe class Remote : IScorer
{
    public const int Head = 16, Cards = 160, Enemies = 16, Relics = 80, Powers = 80, Piles = 320, Options = 320, Words = 32, Links = 640, SlotsAt = 4096;
    public const int SlotNumbers = Head + 2 * Cards + Enemies + Relics + 2 * Powers + 3 * Piles + 4 * Options + Words + 2 * Links
        + Observation.GlobalSize + Cards * Observation.CardSize + Enemies * Observation.EnemySize + Powers + Relics + Options * Observation.OptionSize + Options + 2;

    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private readonly Semaphore _ready;
    private readonly EventWaitHandle _go;
    private readonly int* _state;
    private readonly int* _slot;
    private int _at;

    public float[] Scores { get; } = new float[Options];
    public float Value { get; private set; }
    public float WinChance { get; private set; }

    public Remote(string name, int slot)
    {
        _file = MemoryMappedFile.OpenExisting(name);
        _view = _file.CreateViewAccessor();
        _ready = Semaphore.OpenExisting(name + "-ready");
        _go = EventWaitHandle.OpenExisting($"{name}-go{slot}");
        byte* start = null;
        _view.SafeMemoryMappedViewHandle.AcquirePointer(ref start);
        _state = (int*)start + slot;
        _slot = (int*)(start + SlotsAt) + slot * SlotNumbers;
    }

    public void Run(Observation o)
    {
        int cards = o.CardIds.Count, options = o.OptionKinds.Count;
        int* counts = _slot;
        counts[0] = cards; counts[1] = o.EnemyIds.Count; counts[2] = o.RelicIds.Count; counts[3] = o.PowerIds.Count; counts[4] = o.PileCards.Count; counts[5] = options; counts[6] = o.Words.Count; counts[7] = o.LinkCards.Count;
        _at = Head;
        Put(o.CardIds, Cards); Put(o.CardMarks, Cards); Put(o.EnemyIds, Enemies); Put(o.RelicIds, Relics); Put(o.PowerOwners, Powers); Put(o.PowerIds, Powers);
        Put(o.PileKinds, Piles); Put(o.PileCards, Piles); Put(o.PileMarks, Piles);
        Put(o.OptionKinds, Options); Put(o.OptionWords, Options); Put(o.OptionRelics, Options); Put(o.OptionEnemies, Options); Put(o.Words, Words); Put(o.LinkOptions, Links); Put(o.LinkCards, Links);
        o.Globals.CopyTo(new Span<float>(_slot + _at, Observation.GlobalSize)); _at += Observation.GlobalSize;
        Put(o.CardData, Cards * Observation.CardSize); Put(o.EnemyData, Enemies * Observation.EnemySize); Put(o.PowerAmounts, Powers); Put(o.RelicAmounts, Relics); Put(o.OptionData, Options * Observation.OptionSize);
        Volatile.Write(ref *_state, 1);
        _ready.Release();
        if (!_go.WaitOne(120_000)) throw new TimeoutException("The trainer did not answer.");
        var answer = new Span<float>(_slot + _at, Options + 2);
        answer[..options].CopyTo(Scores);
        Value = answer[Options]; WinChance = answer[Options + 1];
    }

    private void Put<T>(List<T> list, int room) where T : unmanaged
    {
        if (list.Count > room) throw new InvalidOperationException($"A decision is too big for its slot ({list.Count} of {room}).");
        MemoryMarshal.Cast<T, int>(CollectionsMarshal.AsSpan(list)).CopyTo(new Span<int>(_slot + _at, room));
        _at += room;
    }
}