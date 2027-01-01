using System.Runtime.InteropServices;
using System.Text.Json;
using MegaCrit.Sts2.Core.Models;

namespace SimHost;

/// <summary>Plays with the model, in fights and between them: sampling while it learns, always its favourite when it is tested.</summary>
public class ModelBrain(IScorer net, Random? sample) : IBrain, IRunBrain
{
    protected readonly Observation Seen = new();
    protected readonly IScorer Net = net;
    protected float LogProb;

    public virtual int Pick(Decision d) { Seen.Read(d); return Choose(d.Options.Count); }
    public virtual int Pick(RunDecision d) { Seen.Read(d); return Choose(d.Options.Count); }

    protected virtual int Choose(int count)
    {
        Net.Run(Seen);
        return Draw(count);
    }

    protected int Draw(int count)
    {
        int best = 0;
        var scores = Net.Scores;
        for (int i = 1; i < count; i++) if (scores[i] > scores[best]) best = i;
        if (sample == null) return best;
        double total = 0;
        for (int i = 0; i < count; i++) total += Math.Exp(scores[i] - scores[best]);
        double left = sample.NextDouble() * total;
        int pick = count - 1;
        for (int i = 0; i < count; i++) { left -= Math.Exp(scores[i] - scores[best]); if (left < 0) { pick = i; break; } }
        LogProb = (float)(scores[pick] - scores[best] - Math.Log(total));
        return pick;
    }
}

/// <summary>
/// Takes orders from the trainer over standard input and answers on standard output.
/// It plays one run after another. When enough decisions are collected it hands them over in the middle of the run,
/// gets the improved model, and plays on from the same spot.
/// </summary>
public sealed class Worker(Pump pump, CharacterModel hero, Stream input, Stream output, IScorer? remote = null)
{
    private readonly EitherNet _net = new(); // regent's design, or the bigger one when its weights come
    /// <summary>Who scores the options: the model on the graphics card if there is one, else the one in here.</summary>
    private IScorer Scorer => remote ?? _net;
    private readonly BinaryReader _from = new(input);
    private readonly BinaryWriter _to = new(new BufferedStream(output, 1 << 20));
    private readonly Dictionary<string, int> _problems = [];
    private List<float> _results = [];
    private Batch _batch = new(), _run = new();
    private int _target, _nextSeed, _level;
    private float _lambda;

    /// <summary>An order that has to wait until the current run is out of the way.</summary>
    private byte? _waiting;

    private sealed class Student(Worker worker, Random random) : ModelBrain(worker.Scorer, random)
    {
        public override int Pick(Decision d) => worker._waiting != null ? d.Options.Count - 1 : base.Pick(d);
        public override int Pick(RunDecision d) => worker._waiting != null ? d.Options.Count - 1 : base.Pick(d);

        protected override int Choose(int count)
        {
            Net.Run(Seen);
            if (worker._batch.Count + worker._run.Count >= worker._target)
            {
                worker.HandOver(Net.Value, Net.WinChance);
                if (worker._waiting != null) return count - 1;
                Net.Run(Seen); // the improved model looks again
            }
            int pick = Draw(count);
            worker._run.Add(Seen, pick, LogProb, Net.Value, Net.WinChance);
            return pick;
        }
    }

    public void Serve()
    {
        var hello = JsonSerializer.SerializeToUtf8Bytes(new
        {
            cards = Vocabulary.Cards, marks = Vocabulary.Marks, powers = Vocabulary.Powers, monsters = Vocabulary.Monsters, relics = Vocabulary.Relics, potions = Vocabulary.Potions, words = Vocabulary.Words,
            cardRows = Vocabulary.CardRows, kinds = Observation.Kinds, fightKinds = Observation.FightKinds, inFightAt = Observation.InFightAt,
            globalSize = Observation.GlobalSize, cardSize = Observation.CardSize, enemySize = Observation.EnemySize, optionSize = Observation.OptionSize, weights = _net.Size,
            noHeal = NoHeal, // so that a trainer can tell that its game copies really play the experiment it asked for
        });
        _to.Write(hello.Length); _to.Write(hello); _to.Flush();
        while (true)
        {
            byte order = _waiting ?? Next();
            _waiting = null;
            switch (order)
            {
                case 0: return;
                case 1: LoadWeights(); break;
                case 2: ReadCollect(); PlayRuns(); break;
                case 3: Test(_from.ReadInt32(), _from.ReadInt32(), _from.ReadInt32(), _from.ReadInt32()); break;
            }
        }
    }

    /// <summary>The next order. A trainer that is gone counts as "stop", or this copy would play on forever.</summary>
    private byte Next()
    {
        try { return _from.ReadByte(); }
        catch (EndOfStreamException) { return 0; }
    }

    private void LoadWeights() => _net.Load(MemoryMarshal.Cast<byte, float>(_from.ReadBytes(_from.ReadInt32())));

    private void ReadCollect()
    {
        _target = _from.ReadInt32();
        int seed = _from.ReadInt32();
        if (_nextSeed == 0) _nextSeed = seed;
        _level = _from.ReadInt32();
        _lambda = _from.ReadSingle();
    }

    /// <summary>
    /// For experiments only: SIM_NO_HEAL=0.5 takes healing away at that share of the rest sites of practice runs (FullRun.NoHealShare).
    /// Test runs are played by the game's own rules. Not set: nothing changes.
    /// </summary>
    private static readonly double NoHeal = double.TryParse(Environment.GetEnvironmentVariable("SIM_NO_HEAL"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double share) ? Math.Clamp(share, 0, 1) : 0;

    /// <summary>Plays until the trainer wants something else than more play.</summary>
    private void PlayRuns()
    {
        while (_waiting == null)
        {
            int seed = _nextSeed++;
            var random = new Random(seed);
            // Mostly the level being learned, sometimes an easier one so those are not forgotten.
            int ascension = _level == 0 || random.NextDouble() < 0.8 ? _level : random.Next(_level);
            var brain = new Student(this, random);
            GameBoot.Where = $"ascension {ascension} seed {seed}";
            _run = new Batch();
            try
            {
                var run = new FullRun(pump, hero, ascension, seed) { FightBrain = brain, RunBrain = brain, NoHealShare = NoHeal, Reached = (what, share) => _run.Earn(Reward(what, share), what == Milestone.Won) };
                var result = run.Play();
                if (_waiting != null) return; // only wound down
                _run.Finish(0, 0, _lambda);
                _batch.Append(_run);
                Report(result, ascension, seed);
            }
            catch (Exception e)
            {
                // A run that breaks leaves nothing behind but this note.
                if (_waiting == null) Note(e);
            }
            _run = new Batch();
        }
    }

    /// <summary>
    /// What the model is after: winning the run counts most. Bosses and floors on the way count a little,
    /// so that there is something to learn from long before the first win.
    /// </summary>
    private static float Reward(Milestone what, float share) => what switch
    {
        Milestone.Floor => 0.01f,
        Milestone.Act1Boss => 0.05f,
        Milestone.Act2Boss => 0.15f,
        Milestone.FirstOfTwoBosses => 0.3f,
        Milestone.Won => 1f,
        _ => 0.01f * share, // lost, but this much of the fight was done
    };

    private void HandOver(float value, float winChance)
    {
        _run.Finish(value, winChance, _lambda);
        _batch.Append(_run);
        _batch.Write(_to);
        Finish();
        _batch = new Batch();
        _run = new Batch();
        while (true)
        {
            byte order = Next();
            if (order == 1) { LoadWeights(); continue; }
            if (order == 2) { ReadCollect(); return; }
            _waiting = order;
            return;
        }
    }

    /// <summary>Plays a fixed set of runs: 0 the model, 1 random moves, 2 rule-based fights with random choices between them.</summary>
    private void Test(int player, int ascension, int firstSeed, int count)
    {
        for (int seed = firstSeed; seed < firstSeed + count; seed++)
        {
            var run = new FullRun(pump, hero, ascension, seed);
            GameBoot.Where = $"test, ascension {ascension} seed {seed}";
            if (player == 0) { var brain = new ModelBrain(Scorer, null); run.FightBrain = brain; run.RunBrain = brain; }
            if (player == 2) run.FightBrain = new RuleBrain(seed);
            try { Report(run.Play(), ascension, seed); }
            catch (Exception e) { Note(e); }
        }
        Finish();
    }

    private void Note(Exception e)
    {
        var key = $"{e.GetBaseException().GetType().Name}: {e.GetBaseException().Message.Split('\n')[0]}";
        _problems[key] = _problems.GetValueOrDefault(key) + 1;
        if (_problems[key] == 1) Console.Error.WriteLine($"{key}\n{e}");
    }

    private void Report(RunResult r, int ascension, int seed) =>
        _results.AddRange([r.Won ? 1 : 0, r.Act, r.Floor, r.FightsWon, r.FightDecisions, r.RunDecisions, ascension, r.DeckSize, r.Relics, r.Potions]);

    private void Finish()
    {
        Batch.Block(_to, _results);
        _results = [];
        // Errors since the last report, like the problems, so that the trainer can add up the reports.
        var text = JsonSerializer.SerializeToUtf8Bytes(new { problems = _problems, unknownWords = Vocabulary.UnknownWords, gameErrors = GameBoot.GameErrors, firstError = GameBoot.FirstGameError,
            errorKinds = GameBoot.Errors, harmlessErrors = GameBoot.Harmless, foreignPosts = pump.ForeignPosts, memoryMb = Environment.WorkingSet / 1048576 });
        _problems.Clear();
        GameBoot.GameErrors = 0; GameBoot.FirstGameError = null; GameBoot.Errors.Clear(); GameBoot.Harmless = 0;
        _to.Write(text.Length); _to.Write(text); _to.Flush();
    }
}
