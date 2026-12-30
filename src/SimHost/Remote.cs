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
/// On Windows the memory has a name and the two sides wake each other with named signals. Elsewhere (a Mac) the memory
/// is a file, and the signals are pipes: a byte into NAME.ready says a question waits, a byte from NAME.goN that its answer is there.
/// A pipe wakes the waiting side at once, without polling (on a Mac, a sleep of 1 ms often lasts much longer).
/// </summary>
public sealed unsafe class Remote : IScorer
{
    public const int Head = 16, Cards = 160, Enemies = 16, Relics = 80, Powers = 80, Piles = 320, Options = 320, Words = 32, Links = 640, SlotsAt = 4096;
    public const int SlotNumbers = Head + 2 * Cards + Enemies + Relics + 2 * Powers + 3 * Piles + 4 * Options + Words + 2 * Links
        + Observation.GlobalSize + Cards * Observation.CardSize + Enemies * Observation.EnemySize + Powers + Relics + Options * Observation.OptionSize + Options + 2;

    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private readonly Semaphore? _ready;
    private readonly EventWaitHandle? _go;
    private readonly FileStream? _readyPipe, _goPipe;
    private readonly byte[] _byte = new byte[1];
    private readonly int* _state;
    private readonly int* _slot;
    private int _at;

    public float[] Scores { get; } = new float[Options];
    public float Value { get; private set; }
    public float WinChance { get; private set; }

    public Remote(string name, int slot)
    {
        if (OperatingSystem.IsWindows())
        {
            _file = MemoryMappedFile.OpenExisting(name);
            _ready = Semaphore.OpenExisting(name + "-ready");
            _go = EventWaitHandle.OpenExisting($"{name}-go{slot}");
        }
        else
        {
            _file = MemoryMappedFile.CreateFromFile(name, FileMode.Open, null, 0, MemoryMappedFileAccess.ReadWrite);
            // The trainer holds both ends of every pipe open, so opening them here never blocks.
            _readyPipe = new FileStream(name + ".ready", FileMode.Open, FileAccess.Write, FileShare.ReadWrite, 1);
            _goPipe = new FileStream($"{name}.go{slot}", FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1);
        }
        _view = _file.CreateViewAccessor();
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
        Volatile.Write(ref *_state, 1); // after the question, as all writes before it
        if (_ready != null)
        {
            _ready.Release();
            if (!_go!.WaitOne(120_000)) throw new TimeoutException("The trainer did not answer.");
        }
        else Await();
        var answer = new Span<float>(_slot + _at, Options + 2);
        answer[..options].CopyTo(Scores);
        Value = answer[Options]; WinChance = answer[Options + 1];
    }

    /// <summary>Says a question waits, and sleeps until the trainer sends the byte that says the answer is written.
    /// A byte may be left over from a game copy that ran in this slot before and was ended while it waited: so a byte is
    /// only a hint, and the state decides. Without the trainer this copy has nothing more to do, so it ends.</summary>
    private void Await()
    {
        try
        {
            _readyPipe!.Write(_byte, 0, 1);
            _readyPipe.Flush();
            do
            {
                if (_goPipe!.Read(_byte, 0, 1) != 1) TrainerGone("its pipe closed");
            } while (Volatile.Read(ref *_state) != 0);
        }
        catch (IOException e) { TrainerGone(e.Message); }
    }

    private static void TrainerGone(string why)
    {
        // Not an exception: a run that breaks is followed by the next one, and this copy would spin on without end.
        Console.Error.WriteLine($"The trainer that answered for this game copy is gone ({why}); ending.");
        Environment.Exit(3);
    }

    private void Put<T>(List<T> list, int room) where T : unmanaged
    {
        if (list.Count > room) throw new InvalidOperationException($"A decision is too big for its slot ({list.Count} of {room}).");
        MemoryMarshal.Cast<T, int>(CollectionsMarshal.AsSpan(list)).CopyTo(new Span<int>(_slot + _at, room));
        _at += room;
    }
}