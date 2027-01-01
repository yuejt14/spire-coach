using MegaCrit.Sts2.Core.Commands;
using System.Diagnostics;
using System.Text.Json;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using SimHost;

// SimHost trace [seed]                       one fight, printed move by move
// SimHost bench <seconds> <firstSeed> [warm] random fights for that long, one JSON line at the end
var mode = args.Length > 0 ? args[0] : "trace";
if (mode == "worker") Console.SetOut(Console.Error); // only answers may go to standard output
var game = Path.GetFullPath(GameBoot.GameDir);
System.Runtime.Loader.AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    var file = Path.Combine(game, name.Name + ".dll");
    return File.Exists(file) ? context.LoadFromAssemblyPath(file) : null;
};
return Runner.Run(mode, args);

internal static class Runner
{
    private static Fight With(this Fight fight, Action<Fight> change) { change(fight); return fight; }

    public static int Run(string mode, string[] args)
    {
        var clock = Stopwatch.StartNew();
        var pump = new Pump();
        SynchronizationContext.SetSynchronizationContext(pump);
        GameBoot.Start();
        var boot = clock.Elapsed.TotalSeconds;

        var hero = ModelDb.Character<Regent>();
        var encounters = ModelDb.ActsByIndex[0].SelectMany(Fight.InAct).ToList();
        var maker = new RunMaker(hero);
        Fight Prepared(int seed)
        {
            var encounter = encounters[seed % encounters.Count];
            return new Fight(pump, hero, encounter, 0, seed) { Setup = (player, state) => maker.Prepare(player, state, RunMaker.Kind(encounter), new Random(seed)) };
        }

        if (mode == "trace")
        {
            int seed = args.Length > 1 ? int.Parse(args[1]) : 1;
            Console.WriteLine($"boot {boot:F1}s, {EngineStub.Count} engine stubs, {encounters.Count} Act 1 encounters, {ModelDb.AllCards.Count()} cards");
            var result = Prepared(seed).With(f => f.Trace = Console.WriteLine).Play();
            Console.WriteLine(result);
            Console.WriteLine($"game errors {GameBoot.GameErrors}: {GameBoot.FirstGameError}");
            return 0;
        }

        if (mode == "replay")
        {
            MegaCrit.Sts2.Core.Multiplayer.Replay.CombatReplay recording;
            try { recording = ReplayCheck.Load(args[1]); }
            catch (Exception e)
            {
                Console.WriteLine("UNREADABLE: probably recorded on a different game version. " + e.GetBaseException().Message.Split('\n')[0]);
                return 2;
            }
            return ReplayCheck.Run(pump, recording, Console.WriteLine, [1UL, .. args.Skip(2).Select(ulong.Parse)]) ? 0 : 1;
        }
        if (mode == "realrun")
        {
            LiveRules.Install();
            MissingScreens.Install();
            RealRunCheck.Run(pump, ReplayCheck.Load(args[1]), Console.WriteLine);
            Console.WriteLine($"game errors {GameBoot.GameErrors}: {GameBoot.FirstGameError}");
            return 0;
        }
        if (mode == "selfcheck")
        {
            // Our own recordings must replay cleanly, and a tampered one must not.
            int count = int.Parse(args[1]), good = 0, potions = 0, picks = 0;
            for (int i = 1; i <= count; i++)
            {
                // Half with the starting deck, half with the deck, relics and potions of a run under way.
                var (recording, picked) = ReplayCheck.Record(pump, hero, 0, i, i % 2 == 0 ? maker : null);
                picks += picked.Count;
                using var _ = CardSelectCmd.UseSelector(new PickRepeater(picked));
                potions += recording.events.Count(e => e.action?.GetType().Name.Contains("Potion") == true);
                var notes = new List<string>();
                if (ReplayCheck.Run(pump, recording, notes.Add)) good++;
                else Console.WriteLine($"--- seed {i}, relics {string.Join(" ", recording.serializableRun.Players[0].Relics.Select(r => r.Id!.Entry))}\n{string.Join("\n", notes)}");
            }
            Console.WriteLine($"in those fights: {potions} potions used, {picks} times cards were picked from a list");
            int errors = GameBoot.GameErrors; // the tampered replay below logs errors on purpose
            var (broken, _) = ReplayCheck.Record(pump, hero, 0, 1);
            broken.events.RemoveAt(1);
            bool caught = !ReplayCheck.Run(pump, broken, _ => { });
            Console.WriteLine($"self-check: {good} of {count} replays match, tampered replay caught: {caught}, game errors {errors}");
            return good == count && caught && errors == 0 ? 0 : 1;
        }
        if (mode == "worker")
        {
            LiveRules.Install();
            MissingScreens.Install();
            new Worker(pump, hero, Console.OpenStandardInput(), Console.OpenStandardOutput(), args.Length > 2 ? new Remote(args[1], int.Parse(args[2])) : null).Serve();
            return 0;
        }
        if (mode == "hiddentest")
        {
            // hiddentest <weights file> <ascension> <firstSeed> <seconds> [unsorted]: does the model see anything a player cannot?
            LiveRules.Install();
            MissingScreens.Install();
            var player = new EitherNet(); // either design: the file's size says which
            player.Load(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[1])));
            Observation.SortPiles = !args.Contains("unsorted");
            var time = System.Diagnostics.Stopwatch.StartNew();
            int runs = 0, broke = 0, floors = 0, same = 0;
            for (int seed = int.Parse(args[3]); time.Elapsed.TotalSeconds < double.Parse(args[4]); seed++)
            {
                try
                {
                    var brain = new HiddenCheck(player, seed);
                    var checkedRun = new FullRun(pump, hero, int.Parse(args[2]), seed) { FightBrain = brain, RunBrain = brain }.Play();
                    // The scrambling must leave no trace either: the same run without it has to end the same way.
                    var plain = new ModelBrain(player, new Random(seed));
                    if (checkedRun.ToString() == new FullRun(pump, hero, int.Parse(args[2]), seed) { FightBrain = plain, RunBrain = plain }.Play().ToString()) same++;
                    runs++; floors += checkedRun.Floor;
                }
                catch (Exception e) { broke++; if (broke == 1) Console.WriteLine(e); }
                GameBoot.Forget();
            }
            Console.WriteLine($"{runs} runs (average floor {floors / Math.Max(1.0, runs):F1}), {broke} broken, {same} unchanged by the check; {HiddenCheck.Looks} decisions; scrambled: draw pile {HiddenCheck.DrawShuffles}, dice {HiddenCheck.DiceSwapped}, lists of what is to come {HiddenCheck.ListsShuffled}");
            Console.WriteLine(HiddenCheck.Leaks.Count == 0 ? "NOTHING HIDDEN WAS SEEN" : "LEAKS: " + string.Join(", ", HiddenCheck.Leaks.Select(l => $"{l.Key} {l.Value}")));
            return HiddenCheck.Leaks.Count == 0 ? 0 : 1;
        }
        if (mode == "catalog")
        {
            foreach (var a in ModelDb.ActsByIndex[0]) Console.WriteLine($"act {a.Id.Entry}: {a.AllWeakEncounters.Count()} weak, {a.AllRegularEncounters.Count()} regular, {a.AllEliteEncounters.Count()} elite, {a.AllBossEncounters.Count()} boss");
            var regentRelics = hero.RelicPool.AllRelics.Select(r => r.Id).ToHashSet();
            var otherHeroes = ModelDb.AllCharacterRelicPools.SelectMany(q => q.AllRelics).Select(r => r.Id).Where(i => !regentRelics.Contains(i)).ToHashSet();
            foreach (var g in ModelDb.AllRelics.Where(r => !otherHeroes.Contains(r.Id)).GroupBy(r => (r.Rarity, r.HasUponPickupEffect)).OrderBy(g => g.Key.ToString()))
                Console.WriteLine($"relics {g.Key.Rarity}{(g.Key.HasUponPickupEffect ? " (one-time effect)" : "")} {g.Count()}: {string.Join(" ", g.Select(r => r.Id.Entry))}");
            var heroPotions = ModelDb.AllCharacterPotionPools.Where(q => q != hero.PotionPool).SelectMany(q => q.AllPotions).Select(q => q.Id).ToHashSet();
            foreach (var g in ModelDb.AllPotions.Where(q => !heroPotions.Contains(q.Id)).GroupBy(q => (q.Rarity, q.Usage, q.TargetType)).OrderBy(g => g.Key.ToString()))
                Console.WriteLine($"potions {g.Key.Rarity} {g.Key.Usage} {g.Key.TargetType} {g.Count()}: {string.Join(" ", g.Select(q => q.Id.Entry))}");
            return 0;
        }
        if (mode == "cooptest")
        {
            var heroes = ModelDb.AllCharacters.Where(h => h.Id != hero.Id).Prepend(hero).ToList();
            var outcomes = new Dictionary<string, int>();
            var watch = Stopwatch.StartNew();
            for (int seed = 1; seed <= int.Parse(args[1]); seed++)
            {
                var random = new Random(seed);
                var team = new List<CharacterModel> { hero };
                for (int friends = 1 + seed % 3; friends > 0; friends--) team.Add(heroes[random.Next(heroes.Count)]);
                var outcome = $"{team.Count} players " + CoopProbe.Play(pump, team, encounters[seed % encounters.Count], seed, seed <= 1 ? Console.WriteLine : null);
                outcomes[outcome] = outcomes.GetValueOrDefault(outcome) + 1;
            }
            foreach (var (what, times) in outcomes.OrderBy(o => o.Key)) Console.WriteLine($"{times} x {what}");
            Console.WriteLine($"{watch.Elapsed.TotalSeconds:F1}s, game errors {GameBoot.GameErrors}: {GameBoot.FirstGameError?.Split('\n')[0]}");
            return 0;
        }
        if (mode == "runtest")
        {
            // runtest <runs> <ascension> [firstSeed] [trace]: whole runs with random choices
            var setup = Stopwatch.StartNew();
            LiveRules.Install();
            MissingScreens.Install();
            Console.WriteLine($"{MissingScreens.Count} methods made safe in {setup.Elapsed.TotalSeconds:F1}s; not changeable: {string.Join(", ", MissingScreens.Skipped)}");
            if (args.Contains("trace")) Console.WriteLine("pauses outside cards and events: " + string.Join(", ", MissingScreens.Outside));
            int asc = int.Parse(args[2]), first = args.Length > 3 ? int.Parse(args[3]) : 1;
            var endings = new Dictionary<string, int>();
            var results = new List<RunResult>();
            var watch = Stopwatch.StartNew();
            int told = 0;
            var latest = new Queue<string>();
            void Remember(string line) { lock (latest) { latest.Enqueue(line); if (latest.Count > 6) latest.Dequeue(); } }
            void Summary()
            {
                foreach (var g in results.GroupBy(r => (r.Won, r.Act)).OrderBy(g => g.Key)) Console.WriteLine($"{g.Count()} x {(g.Key.Won ? "won" : "lost")} in act {g.Key.Act}");
                foreach (var (why, times) in endings.OrderByDescending(x => x.Value)) Console.WriteLine($"{times} x {(why.StartsWith("SAME") ? "" : "BROKEN ")}{why}");
            }
            new Thread(() =>
            {
                Thread.Sleep(50_000);
                lock (latest) Console.WriteLine($"HANGS after:\n{string.Join("\n", latest)}");
                Summary();
                Console.Out.Flush();
                Environment.Exit(3);
            }) { IsBackground = true }.Start();
            for (int seed = first; seed < first + int.Parse(args[1]) && watch.Elapsed.TotalSeconds < 35; seed++)
            {
                Remember($"--- seed {seed}");
                GameBoot.FirstGameError = null;
                if (args.Contains("twice"))
                {
                    // The same seed must give the same run, move by move.
                    string Story()
                    {
                        var lines = new System.Text.StringBuilder();
                        // "look" also compares a run where the model reads every decision with one where it does not.
                        bool look = args.Contains("look") && ++told % 2 == 0;
                        lines.Append(new FullRun(pump, hero, asc, seed) { Trace = t => lines.AppendLine(t), TestHealth = 9000, FightBrain = look ? new LookingBrain(new RuleBrain(seed), null) : new RuleBrain(seed), RunBrain = look ? new LookingBrain(null, new RandomRunBrain(seed)) : new RandomRunBrain(seed) }.Play());
                        return lines.ToString();
                    }
                    var (one, two) = (Story(), Story());
                    var verdict = one == two ? "SAME both times" : "DIFFERENT";
                    if (one != two)
                    {
                        var (a, b) = (one.Split('\n'), two.Split('\n'));
                        int at = Enumerable.Range(0, Math.Min(a.Length, b.Length)).FirstOrDefault(i => a[i] != b[i]);
                        Console.WriteLine($"seed {seed} line {at}\n  {a[at]}\n  {b[at]}");
                    }
                    endings[verdict] = endings.GetValueOrDefault(verdict) + 1;
                    continue;
                }
                try { results.Add(new FullRun(pump, hero, asc, seed) { Trace = args.Contains("trace") ? Console.WriteLine : Remember, TestHealth = args.Contains("sturdy") ? 9000 : 0, TestFoulPotion = args.Contains("foul"), FightBrain = new RuleBrain(seed) }.Play()); }
                catch (Exception e)
                {
                    var why = $"{e.GetBaseException().GetType().Name}: {e.GetBaseException().Message.Split('\n')[0]}";
                    endings[why] = endings.GetValueOrDefault(why) + 1;
                    if (endings[why] == 1) Console.WriteLine($"seed {seed} {why}\n   game error: {(GameBoot.FirstGameError == null ? "none" : string.Join(" | ", GameBoot.FirstGameError.Split('\n').Where(l => !l.Contains("System.Runtime")).Take(4)))}\n{string.Join("\n", latest.TakeLast(3))}");
                }
            }
            Summary();
            foreach (var g in results.Where(r => !r.Won && args.Contains("sturdy")).GroupBy(r => r.EndedAt).OrderByDescending(g => g.Count()).Take(6)) Console.WriteLine($"   {g.Count()} ended at {g.Key}");
            foreach (var (why, times) in endings.OrderByDescending(x => x.Value)) Console.WriteLine($"{times} x {(why.StartsWith("SAME") ? "" : "BROKEN ")}{why}");
            if (results.Count > 0) Console.WriteLine($"average floor {results.Average(r => r.Floor):F1}, fights won {results.Average(r => r.FightsWon):F1}, choices in fights {results.Average(r => r.FightDecisions):F0}, between fights {results.Average(r => r.RunDecisions):F0}");
            File.WriteAllLines(Path.Combine(GameBoot.GameDir, "..", "logs", $"seen_{first}.txt"), FullRun.Seen);
            foreach (var no in FullRun.Seen.Where(s => s.StartsWith("REFUSED")).Take(5)) Console.WriteLine(no);
            File.WriteAllLines(Path.Combine(GameBoot.GameDir, "..", "logs", "exists.txt." + first), ModelDb.AllEvents.Select(x => "Event " + x.Id.Entry).Concat(ModelDb.ActsByIndex.SelectMany(x => x).SelectMany(Fight.InAct).Select(x => $"{x.RoomType} {x.Id.Entry}")).Distinct());
            Console.WriteLine($"{results.Count + endings.Values.Sum()} runs in {watch.Elapsed.TotalSeconds:F1}s, game errors {GameBoot.GameErrors}, answers from outside the simulator {pump.ForeignPosts}");
            if (Vocabulary.UnknownWords.Count > 0) Console.WriteLine("UNKNOWN WORDS " + string.Join(", ", Vocabulary.UnknownWords.Select(w => $"{w.Value} x {w.Key}")));
            foreach (var (text, times) in GameBoot.Errors.OrderByDescending(x => x.Value).Take(12)) Console.WriteLine($"ERROR {times} x {string.Join("\n   ", text.Split('\n').Where(l => !l.Contains("System.Runtime") && !l.Contains("--- End")).Take(7))}");
            return 0;
        }
        if (mode == "credittest")
        {
            // Compares the credit given to each decision with the textbook formula, worked out the slow way.
            var random = new Random(5);
            double worst = 0;
            for (int round = 0; round < 500; round++)
            {
                int n = 1 + random.Next(40);
                var (fight, value, reward) = (new bool[n], new float[n], new float[n]);
                float last = random.NextSingle();
                var batch = new Batch();
                for (int i = 0; i < n; i++)
                {
                    (fight[i], value[i], reward[i]) = (random.Next(4) > 0, random.NextSingle(), random.Next(5) == 0 ? random.NextSingle() : 0);
                    var o = new Observation();
                    o.Globals[Observation.InFightAt] = fight[i] ? 1 : 0;
                    batch.Add(o, 0, 0, value[i], 0);
                    if (reward[i] != 0) batch.Earn(reward[i], false);
                }
                batch.Finish(last, 0, 0.9f);
                for (int i = 0; i < n; i++)
                {
                    // A fight move steps through every decision, a run choice only through run choices.
                    var steps = Enumerable.Range(i, n - i).Where(k => fight[i] || !fight[k]).ToList();
                    double credit = 0;
                    for (int s = 0; s < steps.Count; s++)
                    {
                        int from = steps[s], to = s + 1 < steps.Count ? steps[s + 1] : n;
                        double earned = Enumerable.Range(from, to - from).Sum(k => (double)reward[k]);
                        credit += Math.Pow(0.9, s) * (earned + (to < n ? value[to] : last) - value[from]);
                    }
                    worst = Math.Max(worst, Math.Abs(credit - batch.Advantages[i]));
                    worst = Math.Max(worst, Math.Abs(credit + value[i] - batch.Returns[i]));
                }
            }
            Console.WriteLine($"credit for 500 made-up runs: largest difference from the formula {worst:E1}");
            return worst < 1e-4 ? 0 : 1;
        }
        if (mode == "play")
        {
            // play <weights file> <ascension> <firstSeed> <seconds> [explore]: the trained model plays; stops at the first run that hangs
            LiveRules.Install();
            MissingScreens.Install();
            var net = new Net();
            net.Load(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[1])));
            int asc = int.Parse(args[2]), seed = int.Parse(args[3]), played = 0, won = 0;
            var recent = new Queue<string>();
            var alive = Stopwatch.StartNew();
            var total = Stopwatch.StartNew();
            new Thread(() =>
            {
                while (alive.Elapsed.TotalSeconds < 15) Thread.Sleep(500);
                lock (recent) Console.WriteLine($"HANGS at seed {seed} after:\n{string.Join("\n", recent.TakeLast(14))}");
                Console.Out.Flush();
                Environment.Exit(3);
            }) { IsBackground = true }.Start();
            var seen = new Dictionary<string, int>();
            for (; total.Elapsed.TotalSeconds < double.Parse(args[4]); seed++)
            {
                lock (recent) recent.Clear();
                alive.Restart();
                var brain = new ModelBrain(net, args.Contains("explore") ? new Random(seed) : null);
                try { if (new FullRun(pump, hero, asc, seed) { FightBrain = brain, RunBrain = brain, Trace = t => { lock (recent) { recent.Enqueue(t); if (recent.Count > 40) recent.Dequeue(); } } }.Play().Won) won++; played++; }
                catch (Exception e)
                {
                    var why = e.GetBaseException().Message.Split('\n')[0];
                    seen[why] = seen.GetValueOrDefault(why) + 1;
                    if (seen[why] <= 2) Console.WriteLine($"BROKEN seed {seed}: {why}\n{string.Join("\n", recent.TakeLast(9).Select(l => l.Length > 260 ? l[..260] : l))}");
                }
            }
            foreach (var no in FullRun.Seen.Where(s => s.StartsWith("REFUSED")).Take(4)) Console.WriteLine(no);
            Console.WriteLine($"{played} runs, {won} won; broken: {string.Join(", ", seen.Select(s => $"{s.Value} x {s.Key}"))}; memory {Environment.WorkingSet >> 20} MB, managed {GC.GetTotalMemory(true) >> 20} MB");
            return 0;
        }
        if (mode == "history")
        {
            // history <weights file or random> <ascension> <firstSeed> <seconds> <output> [favourite] [runs=N] [take=CARD,CARD share=0.5]: writes run records in the format of the game's own .run files, one per line.
            // favourite: the model takes its best option, as in the tests and the mod, instead of drawing from its chances. runs: stops after that many.
            // take: the model has to take these cards in that share of the times they are offered (TakingBrain). See training/stats.py
            // noheal=0.5: at that share of the rest sites healing is not offered while there is something else to do, as in a training with SIM_NO_HEAL.
            // norest=0.4-0.8: at rest sites with its health in that range, the model must not heal in that share of the times (NoRestBrain).
            LiveRules.Install();
            MissingScreens.Install();
            LiveRules.KeepFullHistory();
            bool random = args[1] == "random"; // random choices with huge health, to visit as much as possible
            var net = new EitherNet();
            if (!random) net.Load(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[1])));
            File.WriteAllLines(args[5] + ".rarity", ModelDb.AllCards.Select(q => $"{q.Id.Entry} {q.Rarity} {q.Pool.Id.Entry}").Concat(ModelDb.ActsByIndex.SelectMany((acts, at) => acts.SelectMany(q => Fight.InAct(q).Select(e => $"ENCOUNTER:{e.Id.Entry} {e.RoomType} act{at + 1}")))).Distinct());
            bool favourite = args.Contains("favourite");
            int most = args.FirstOrDefault(a => a.StartsWith("runs=")) is { } limit ? int.Parse(limit[5..]) : int.MaxValue;
            var take = args.FirstOrDefault(a => a.StartsWith("take="))?[5..].Split(',').ToHashSet();
            double share = args.FirstOrDefault(a => a.StartsWith("share=")) is { } part ? double.Parse(part[6..], System.Globalization.CultureInfo.InvariantCulture) : 0.5;
            if (take?.FirstOrDefault(c => ModelDb.AllCards.All(q => q.Id.Entry != c)) is { } unknown) { Console.WriteLine($"There is no card called {unknown}."); return 1; }
            var norest = args.FirstOrDefault(a => a.StartsWith("norest="))?[7..].Split('-').Select(x => double.Parse(x, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            if (norest != null && (norest.Length != 2 || take != null)) { Console.WriteLine("norest= takes a range such as 0.4-0.8, and not together with take=."); return 1; }
            double noHeal = args.FirstOrDefault(a => a.StartsWith("noheal=")) is { } ban ? double.Parse(ban[7..], System.Globalization.CultureInfo.InvariantCulture) : 0;
            if (noHeal < 0 || noHeal > 1 || noHeal > 0 && (take != null || norest != null)) { Console.WriteLine("noheal= takes a share from 0 to 1, and not together with take= or norest=."); return 1; }
            int asc = int.Parse(args[2]), first = int.Parse(args[3]), broken = 0, count = 0;
            var watch = Stopwatch.StartNew();
            using var file = new StreamWriter(args[5]);
            for (int seed = first; seed - first < most && watch.Elapsed.TotalSeconds < double.Parse(args[4]); seed++)
            {
                var dice = favourite ? null : new Random(seed);
                IBrain player = random ? new RuleBrain(seed) : norest != null ? new NoRestBrain(net, dice, norest[0], norest[1], share, seed) : take == null ? new ModelBrain(net, dice) : new TakingBrain(net, dice, take, share, seed);
                try
                {
                    FullRun? playing = null;
                    playing = new FullRun(pump, hero, asc, seed)
                    {
                        FightBrain = player, RunBrain = player as IRunBrain ?? new RandomRunBrain(seed), TestHealth = random ? 9000 : 0, NoHealShare = noHeal,
                        Ended = (state, won) =>
                        {
                            var record = new MegaCrit.Sts2.Core.Runs.RunHistory
                            {
                                Win = won, Seed = seed.ToString(), Ascension = asc, BuildId = "simulator", Acts = state.Acts.Select(a => a.Id).ToList(), Players = [], Modifiers = [],
                                MapPointHistory = state.MapPointHistory.Select(a => a.ToList()).ToList(),
                            };
                            var text = MegaCrit.Sts2.Core.Saves.JsonSerializationUtility.ToJson(record);
                            // What the game's record leaves out here: how the run ended and what the player had then.
                            var node = System.Text.Json.Nodes.JsonNode.Parse(text)!;
                            var me = state.Players[0];
                            var room = state.CurrentRoom;
                            node["final_deck"] = Names(me.Deck.Cards.Select(c => c.Id.Entry + (c.IsUpgraded ? "+" : "")));
                            node["final_relics"] = Names(me.Relics.Select(q => q.Id.Entry));
                            node["last_room"] = room?.ModelId?.Entry;
                            node["last_type"] = room?.RoomType.ToString();
                            node["last_act"] = state.CurrentActIndex + 1;
                            node["at_second_boss"] = state.Map.SecondBossMapPoint != null && state.CurrentMapPoint == state.Map.SecondBossMapPoint;
                            if (player is TakingBrain taking) (node["offers"], node["used"]) = (taking.Offers, taking.Used);
                            if (player is NoRestBrain resting) node["rests"] = resting.Rests;
                            if (noHeal > 0) node["no_heal_floors"] = new System.Text.Json.Nodes.JsonArray(playing!.NoHealFloors.Select(f => (System.Text.Json.Nodes.JsonNode?)f).ToArray());
                            file.WriteLine(node.ToJsonString());
                            file.Flush();
                            static System.Text.Json.Nodes.JsonArray Names(IEnumerable<string> names) => new(names.Select(n => (System.Text.Json.Nodes.JsonNode?)n).ToArray());
                        },
                    };
                    playing.Play();
                    count++;
                }
                catch (Exception e) { if (++broken < 3) Console.WriteLine($"BROKEN seed {seed}: {e.GetBaseException()}"); }
            }
            Console.WriteLine($"{count} runs written, {broken} broken, game errors {GameBoot.GameErrors} {GameBoot.FirstGameError}");
            return 0;
        }
        if (mode == "leak")
        {
            // leak <runs>: plays runs, then shows what still holds on to them
            LiveRules.Install();
            MissingScreens.Install();
            Net? net = null;
            if (args.Length > 2) { net = new Net(); net.Load(System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(args[2]))); }
            var tracked = new List<(string What, WeakReference Ref)>();
            for (int seed = 1; seed <= int.Parse(args[1]); seed++)
            {
                Console.WriteLine("RUN " + LeakFinder.PlayTracked(pump, hero, seed, net, tracked));
                if (seed % (int.Parse(args[1]) / 4) != 0) continue;
                GC.Collect(); GC.WaitForPendingFinalizers();
                Console.WriteLine($"after {seed} runs: managed {GC.GetTotalMemory(true) >> 20} MB, process {Environment.WorkingSet >> 20} MB, still alive: {string.Join(", ", tracked.GroupBy(t => t.What).Select(g => $"{g.Key} {g.Count(t => t.Ref.IsAlive)}/{g.Count()}"))}");
            }
            LeakFinder.Print();
            return 0;
        }
        if (mode == "speed")
        {
            // Where the time goes while the model plays whole runs.
            LiveRules.Install();
            MissingScreens.Install();
            var net = new Net();
            var noise = new Random(1);
            net.Load(Enumerable.Range(0, net.Size).Select(_ => (noise.NextSingle() - 0.5f) * 0.1f).ToArray());
            for (int part = 0; part < 3; part++)
            {
                var brain = new TimedBrain(net, new Random(part), int.Parse(args[1]) > 0 ? new RuleBrain(1) : null);
                var watch = Stopwatch.StartNew();
                int runs = 0;
                while (watch.Elapsed.TotalSeconds < 9) new FullRun(pump, hero, 0, 1000 * part + ++runs) { FightBrain = brain, RunBrain = brain, TestHealth = int.Parse(args[1]) }.Play();
                double all = watch.Elapsed.TotalMicroseconds;
                Console.WriteLine($"{brain.Count / watch.Elapsed.TotalSeconds:F0} decisions/s, {runs} runs of {brain.Count / runs}; per decision: look {brain.Look.Elapsed.TotalMicroseconds / brain.Count:F0} us, think {brain.Think.Elapsed.TotalMicroseconds / brain.Count:F0} us, game {(all - brain.Look.Elapsed.TotalMicroseconds - brain.Think.Elapsed.TotalMicroseconds) / brain.Count:F0} us; accelerated {System.Runtime.Intrinsics.Vector512.IsHardwareAccelerated}");
            }
            return 0;
        }
        if (mode == "looktest")
        {
            // Reading the state must not change the fight: same moves with and without looking.
            int count = int.Parse(args[1]), same = 0;
            for (int seed = 1; seed <= count; seed++)
            {
                var plain = Prepared(seed).Play();
                var watched = Prepared(seed).With(f => f.Brain = new LookingBrain(new RandomBrain(seed), null)).Play();
                if (plain == watched) same++;
            }
            Console.WriteLine($"looking changes nothing: {same} of {count} fights identical, game errors {GameBoot.GameErrors}: {GameBoot.FirstGameError?.Split('\n')[0]}");
            return same == count ? 0 : 1;
        }
        double seconds = double.Parse(args[1]);
        int next = int.Parse(args[2]);
        double warm = args.Length > 3 ? double.Parse(args[3]) : 0;
        var failures = new Dictionary<string, int>();
        long fights = 0, decisions = 0, wins = 0, turns = 0;
        var end = Stopwatch.StartNew();
        bool measuring = warm == 0;
        double started = 0;
        var cpu = Process.GetCurrentProcess().TotalProcessorTime;
        while (end.Elapsed.TotalSeconds < warm + seconds)
        {
            if (!measuring && end.Elapsed.TotalSeconds >= warm)
            {
                // Start counting only once the just-in-time compiler has settled.
                measuring = true;
                fights = decisions = wins = turns = 0;
                started = end.Elapsed.TotalSeconds;
                cpu = Process.GetCurrentProcess().TotalProcessorTime;
            }
            int seed = next++;
            var encounter = encounters[seed % encounters.Count];
            try
            {
                var r = new Fight(pump, hero, encounter, 0, seed).Play();
                fights++;
                decisions += r.Decisions;
                turns += r.Turns;
                if (r.Won) wins++;
            }
            catch (Exception e)
            {
                var key = encounter.Id.Entry + ": " + e.GetBaseException().Message.Split('\n')[0];
                failures[key] = failures.GetValueOrDefault(key) + 1;
            }
        }
        double took = end.Elapsed.TotalSeconds - started;
        var me = Process.GetCurrentProcess();
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            boot = Math.Round(boot, 2), took = Math.Round(took, 2), fights, decisions, wins, turns,
            fightsPerSec = Math.Round(fights / took, 1), decisionsPerSec = Math.Round(decisions / took, 1),
            cpuShare = Math.Round((me.TotalProcessorTime - cpu).TotalSeconds / took, 2),
            memoryMb = me.WorkingSet64 / 1048576, failures, gameErrors = GameBoot.GameErrors, firstError = GameBoot.FirstGameError,
            foreignPosts = pump.ForeignPosts,
        }));
        return 0;
    }
}

/// <summary>Measures how long the model looks and thinks. With a helper, the helper's fight moves are played instead.</summary>
internal sealed class TimedBrain(Net net, Random random, IBrain? helper) : IBrain, IRunBrain
{
    private readonly Observation _seen = new();
    public readonly Stopwatch Look = new(), Think = new();
    public long Count;

    public int Pick(Decision d)
    {
        Look.Start(); _seen.Read(d); Look.Stop();
        Think.Start(); net.Run(_seen); Think.Stop();
        Count++;
        return helper?.Pick(d) ?? random.Next(d.Options.Count);
    }

    public int Pick(RunDecision d)
    {
        Look.Start(); _seen.Read(d); Look.Stop();
        Think.Start(); net.Run(_seen); Think.Stop();
        Count++;
        return random.Next(d.Options.Count);
    }
}

/// <summary>Reads every decision the way the model does, then lets another player decide.</summary>
internal sealed class LookingBrain(IBrain? fights, IRunBrain? runs) : IBrain, IRunBrain
{
    private readonly Observation _seen = new();

    public int Pick(Decision d) { _seen.Read(d); return fights!.Pick(d); }
    public int Pick(RunDecision d) { _seen.Read(d); return runs!.Pick(d); }
}
