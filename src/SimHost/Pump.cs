using System.Collections.Concurrent;

namespace SimHost;

/// <summary>
/// Replaces Godot's main loop: every continuation of the game's async code is queued here and run on
/// the one simulator thread, in order.
/// </summary>
public sealed class Pump : SynchronizationContext
{
    private readonly ConcurrentQueue<(SendOrPostCallback Call, object? State)> _queue = new();
    private readonly int _thread = Environment.CurrentManagedThreadId;

    /// <summary>Continuations that arrived from another thread. Should stay 0: they would make runs unrepeatable.</summary>
    public int ForeignPosts;

    public override void Post(SendOrPostCallback d, object? state)
    {
        if (Environment.CurrentManagedThreadId != _thread) Interlocked.Increment(ref ForeignPosts);
        _queue.Enqueue((d, state));
    }

    public override void Send(SendOrPostCallback d, object? state) => d(state);

    public override SynchronizationContext CreateCopy() => this;

    /// <summary>Runs queued work until there is none left.</summary>
    public void Drain()
    {
        int guard = 0;
        while (_queue.TryDequeue(out var item))
        {
            item.Call(item.State);
            if (++guard > 1_000_000) throw new InvalidOperationException("The game keeps queueing work without reaching a decision.");
        }
    }

    /// <summary>Drains until the task is done. Throws if it can no longer make progress.</summary>
    public void Finish(Task task, string what)
    {
        Drain();
        if (!task.IsCompleted) throw new InvalidOperationException($"{what} is waiting for something that never happens.");
        task.GetAwaiter().GetResult();
    }
}
