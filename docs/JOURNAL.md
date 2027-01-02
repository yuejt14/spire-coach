# Project journal

What we tried, what we decided and why, and what it did to the model's strength. The newest entries are at the bottom of
each section. Code changes are in the git history; this file keeps the reasons and the results that the history doesn't.

**How to add to it** (every session, every computer):
- One entry per decision or result: date, what was decided or found, why, the evidence, and who decided (the owner decides
  anything that changes training; sessions only propose).
- Give strength as the Ascension 10 (A10) win rate of the favourite-option test, with its range or the number of runs.
  One 480-run test is about ±4 points; don't call a change real on one test.
- Plain words. No keys, computer names, addresses or personal details: this repository is public.
- Pull before editing, commit and push after.

## Scoreboard

Strength at A10, Regent, solo, playing its favourite option. "Level" is the mean over many tests, not the best single test
(the best of many tests on the same seeds reads high).

```
Model / run                      When          Level at A10           Notes
regent (small design)            to 12-30      58.1% best test        paused at 2,083 M decisions
card by card, copying regent     12-30 04:30   55.3% (480 runs)       learned by copying regent's choices
selfplay-cards-ppo (PPO, no pull) 12-30 15:10  60.8% -> 51.5%         collapsed, stopped
selfplay-cards-ppo2, pull on     12-30/31      about 65-66%           best.pt 69.2% (a lucky high test)
selfplay-cards-ppo2, pull off    12-31         about 64%, sliding     stopped 19:17
selfplay-cards-ppo3, no pull     from 12-31    about 64.8% flat       slower average 66.3%, ~68% lately
design-cards-control (desktop)   01-01         65.7% (3,360 runs)     from ppo3-155m, stopped at 27 M
design-cards-rest50 (desktop)    01-01         64.2% (3,840 runs)     less healing in practice, stopped at 55 M
coach-0.3.4 in the mod           12-31         about 66%              = ppo2 best.pt
Yardstick: SpireNet Regent                     93.4% (1,000 runs)     goal: 99%, solo and co-op
```

## Timeline

### 2026-12-28: the Mac becomes the main learning computer
- The MacBook (M5 Pro, 64 GB) takes over learning from the desktop; the laptop's helper plays games over the network, the
  desktop stays free. Regent (the small design) practises at A9; A10 tests 1.5-3.1% won at 126-149 M decisions.
- Speed work: decisions of similar size learned together (much less padding); helpers play without waiting; `--nonstop`
  keeps the Mac's game copies playing while it learns; game copies run on the Mac (arm64), checked against 400 reference runs.
- Games and tests carry a fingerprint of the game rules, and the hub refuses games from another build (a mixed build had
  slipped 43 old errors into one round).
- ~21:00 new standard settings (owner's OK): 2 epochs, bigger rounds, ~17,500 decisions/s. Regent moved to A10 practice
  at ~339 M decisions.
- Prepared the bigger "card by card" design (6.3 M weights) to learn by copying regent's recorded games. Running the
  copying beside regent slowed regent too much, so it waited.

### 2026-12-29: the mod
- Spire Coach mod: the trained model advises at every decision (fights, rewards, map, shop, events, rest, chest). Owner's
  choices: advise on everything, publish the model in a public GitHub release. 0.2.0 released; in the game without graphics
  the model won 54% at A10. 0.3.x added chances on every option, F3 to hide hints, F4 AI play.
- Regent's A10 rose from ~8% (338 M) to 42-44% (877-1,038 M), then stalled.
- `carry_over.py`: a training can continue on a new game version whose lists of cards, relics etc. changed.

### 2026-12-30 night: switch to the bigger design
- Owner: "yes" to teaching the bigger design from regent, with the Mac's graphics chip playing for it. Regent paused at
  2,083 M decisions (best A10 58.1%, still creeping up ~0.5 points/hour).
- The bigger design in C# (`CardNet.cs`) for the game copies and the mod, matching PyTorch to 2e-5. The Mac's graphics chip
  answers for 64 game copies (MLX).
- Copying regent stopped at 48 M decisions taught (matching regent in 81% of fights, 92% of other choices). A10: 55.3%.
  Above the agreed 54%, so self-play started.

### 2026-12-30 day: self-play, and a bug that hid it
- First self-play at learning rate 1e-4: 66.0% after 1 h, then drifted down to ~59%. Restarted at 3e-5, keeping the
  best-scoring model automatically (`best.pt`).
- **Bug:** the learner had been copying regent all along instead of learning from its own games (the design session found
  it). Fixed, plus a memory cap (slowdowns came from ~51 GB held and swapping).
- Real PPO self-play (`selfplay-cards-ppo`) from 60.8%: once the early guidance towards regent faded, it **collapsed** to
  51.5% in 9.7 M decisions (practice wins 42% to 19%, between-fight randomness 0.42 to 0.56). Stopped on the owner's word.
  Learned: practice wins and between-fight randomness are the early warning signs.
- The laptop's graphics card (64 game copies) plays for the bigger design via `--helpers`; ~2,800-3,000 decisions/s.

### 2026-12-30 afternoon: the laptop's helper crashed after 6 minutes, fixed
- With 64 game copies, a counter of waiting questions grew until it reached its limit, and the helper stopped. Windows
  only; fixed in `training/actor.py`, game build unchanged (owner's OK).
- Evidence: 20 minutes and 2.46 million questions without an error, then about 25 hours of real play for ppo2 at about
  3,000 decisions/s.
- 64 copies stay the setting: 96 did not fit in the laptop's 32 GB of memory (stopped at 86, with 2.8 GB free).

### 2026-12-30 18:05 to 12-31 19:17: ppo2, with a pull towards the start model
- Settings: lr 3e-5, 1 epoch, a lasting small pull (0.1) towards the 60.8% start model. Research behind the pull:
  kickstarting, AlphaStar's pull towards its supervised model, SPIRE.
- Rose from 60.8% to about 65-66% within ~10 hours, then flat. `best.pt` 69.2% at 179 M decisions was a lucky high test.
- 12-31 12:38, owner's go-ahead: pull switched off to see if it was holding the model back. Tests slid slowly
  (3-test average 66.9% to 62.7%); practice wins fell from 49% to 45-46%.
- The design session's mixed-model test (1,440 runs): the loss without the pull was in **fight** decisions (-2.8 ±1.6);
  between-fight choices were not worse.
- 12-31 15:05: **coach-0.3.4** released with ppo2's `best.pt` (about 66% level). Installed on the desktop, 68.2% in 66 runs.
- The 12 cards the model never takes: the desktop's forced-pick test showed forcing them costs -5.8 points per card
  (-8.0 to -3.7). They are weak for this model; no training change.
- 12-31 19:17, owner's decision: ppo2 stopped for good. **The pull towards a reference model is not used any more, in
  any form.**

### 2026-12-31 20:28 onwards: ppo3, no pull, with instruments
- Start from ppo2's final save (61.7%), same settings, no pull. New: an hourly tracker of what the model tends to choose
  (`habits.py`), practice figures at A10 alone, and a second, slower average of the model tested beside the usual one.
- Rose to ~65% in the first hour, then **flat for 15 hours** at about 64.5% (usual) and 65.3% (slower). Healthy throughout:
  fight randomness within 5% of the start, no collapse. One dip in practice (03:00-05:00, between-fight randomness up)
  recovered by itself.
- The slower average has been ahead in 5 of the last 6 tests (66.4% against 64.7%), not yet beyond luck.
- 2027-01-01, owner: skip the paired test of coach-0.3.4 against ppo3; keep 0.3.4 in the mod; focus on breaking the plateau.

### 2027-01-01: where the runs are lost (desktop studies, ppo3 at 155 M)
- **Where:** about two thirds of lost runs end at act 3's two bosses in a row, mostly the second (21-22% of runs that reach
  it lose there). If every last fight were won, 81-84% of runs would be won.
- **Health on arrival matters, but less than it looks:** leaving the first of the two bosses with 50+ health, the last fight
  is won 94%; under 50, 53%. With health set at random (so deck strength can't explain it), 90%+ health won only 78% at the
  last boss. Deck strength and play explain the rest.
- **The model values its health correctly** (random-health test, within ~±1.5 points per 10% health). A damage penalty
  would teach it what it already knows. Ruled out.
- **Its rest-site choices are right:** forbidding a heal it wanted costs 7.7 points; forbidding it elsewhere costs nothing.
  Ruled out.
- Possible weak spot: AEONGLASS lost 19.9% for ppo3 against 11.3% for coach-0.3.4 (different runs, ~2.8 standard errors).
- ppo3's taste drifted without the pull (more BEGONE, CRUSH_UNDER; less ORBIT, COMET) without gaining strength.
- Conclusion so far: the room is in **how the two final boss fights are played and prepared for**.
- Short trials on the desktop (f28ff52) all worked: less resting in practice (`--no-heal`) and 64 game copies per computer
  (play ~1.8x faster).
- ~12:00, owner's yes on the desktop: two long trainings side by side from the same starting model, `design-cards-control`
  and `design-cards-rest50` (healing withheld at half the rest sites in practice). Opening tests (480 runs) 63.7% and 66.0%:
  chance, not an effect. The graphics card serves rest50 about twice as fast (54 s of play a round against 119 s), so
  compare them at equal decisions, not equal hours. Result pending.
- **Interim, 20:04 (both still running, no decision):** control 65.7% over 7 tests (3,360 runs, ±1.6): flat. rest50
  64.0% over 7 tests: fell from 67.9% to about 62% after 27 M decisions, a possible decline, not proven. At equal
  decisions (3 pairs, to 21 M) control 64.3%, rest50 66.3%, no clear winner; control's tests at ~28 M and ~35 M will be
  the first matches for rest50's weaker stretch. A lead, picked after looking: rest50 gets past act 2 more often (89.9%
  against 87.6%) but wins less often from there (71.2% against 75.0%). Desktop's suggestion: let both run until control
  reaches ~34 M.
- **Finished, ~20:25, owner's decision on the desktop** (no reason given, no next step chosen): both stopped cleanly,
  saves kept. **No gain from either, and no clear difference.** Start 64.9% (960 runs, ±3.0); control 65.7% (3,360 runs,
  ±1.6); rest50 64.2% (3,840 runs, ±1.5). At equal decisions (3 pairs, to 21 M): control 64.3%, rest50 66.3%, ±3.5.
  rest50's later dip was not a decline: its last test, at 54.5 M, was 66.0%; its five tests from 27 M average 63.0% (±1.9).
  Control stopped before the matching tests. The act 2 / act 3 split stays a lead only.
  Reading: less resting in practice didn't lift the plateau. This is the third training from the ~65% level that stayed
  flat (with ppo3 and control), which points away from practice-rule tweaks.
- ppo3 on the Mac at 19:31 (286 M, 22 tests): usual average 64.8%, slower average 66.3%. Since 09:00 the slower one has
  been ahead in 10 of 11 tests, by ~3 points (about 68.4% against 65.2% over the last six). Same seeds every test, so
  not yet confirmed on new seeds.

### 2027-01-02 03:35: ppo3 restarted with a barrier against "never"
- **What:** on the owner's word, ppo3 was stopped cleanly (saved at 385.0 M decisions, copied to
  `keep-before-barrier.pt`) and restarted from that save with three new switches (commit 142172a):
  `--open-cards 0.003`, `--open-shops 0.003`, `--open-events 0.001`. At card rewards, in shops, at events and relic
  choices, the less likely the model finds an offered option, the harder its chance is pushed back up (SpireNet's
  uniform_kl term at its published strengths). Rest sites, paths and fights are left alone. Still no pull (`--guide 0`).
  The save does not remember the switches: they go on every start command from now on.
- **Why:** the tracker showed options the model had all but given up on (over the 6 hours before the restart: 8 card
  rewards, 62 shop items and 28 event options under 1%; relics at events such as GLASS_EYE, SEA_GLASS, NEOWS_BONES,
  PAELS_EYE and FUR_COAT at 0.01-0.05% and falling). Exploring one decision at a time almost never gives them a fair
  trial, so the model can't find out whether they are good.
- **Baselines** (before the restart): A10 practice over the last 400 rounds 44.7%; fight randomness 0.764; slower
  average over the last 16 tests 67.8%.
- **Tripwires** (set before the change; if one trips the run is not touched, the owner decides): fast: A10 practice over
  the newest 200 rounds more than 5 points under 44.7%, or fight randomness more than 5% from 0.764. Slow: after 3 ignored
  tests, the slower average's mean over the next 8 tests more than 1.5 points under 67.8% (checked again over 16).
  Going back means restoring `keep-before-barrier.pt` and the old command.
- First checks: the run went on from the save, the switches show in every log line, the laptop delivered from the first
  rounds, learning time ~30 s a round as before. Result pending.

## Lessons about method
- One 480-run test is ±4.3 points. Judge by the mean of several tests, a pooled range, or a paired test on the same runs.
- The best of many tests on the same seeds reads high (selection): best.pt's 69.2% was really ~66%.
- Practice wins are lower than test wins by design (practice draws its moves at random to learn); use them as a health
  gauge, not a score.
- Warning signs of a collapse: practice wins falling while between-fight randomness rises.
- Decide the rules for stopping or going back before a change, not after seeing the results.
