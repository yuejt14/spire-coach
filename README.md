# Spire Coach

An AI for Slay the Spire 2, trained from scratch by playing: the goal is a mod that advises the player, first for the Regent, later also in co-op.
This is a hobby project, not connected to Mega Crit. It contains none of the game's files; you need your own copy of the game (v0.111.1) in Steam.

## How it works
- `src/SimHost`: runs the game's own rules without graphics, so many games can be played at once. The model sees only what a player can see; `hiddentest` checks that.
- `training/train.py`: the model plays whole runs, learns from them, and moves up through the Ascension levels.
- `training/hub.py`, `training/helper.py`: any number of other PCs at home can play along.
- `training/designs.py`, `training/nets.py`: compares larger model designs.
- `src/SpireCoach`: the mod itself. A panel shows what the trained model would do at every choice: in fights, card rewards, the map, shops, events, rest sites and chests. `F3` shows or hides the hints. `F4` lets the model play through the game's own buttons, in solo runs only; it is off until the key is pressed. The look follows [Spire Advisor](https://github.com/YuuLuo/spire-advisor) (MIT); the code is our own. `training/export_model.py` writes the model for it (`model.bin`, `model.json`), which goes next to the mod.

## Main PC
Needs Windows, an NVIDIA graphics card, the .NET 9 SDK, and Python 3.13 with numpy and PyTorch in `lab\venv`.
1. `lab\venv\Scripts\python training\get_game.py` copies what is needed from your Steam folder to `lab\game`.
2. Copy the files in `src\SimHost` to `lab\SimHostRun` and to `lab\SimHostGpu`, and in each run `dotnet build -c Release -p:GameDir=<this folder>\lab\game`.
3. `start-training.cmd` starts or continues, `stop-training.cmd` stops and saves.

## What a model likes and where it loses
`training/stats.py` lets a model play 480 numbered Ascension 10 runs and counts them: cards taken and skipped, relics chosen, and the share of fights lost for every boss and elite. It needs a computer with the game.
- `lab\venv\Scripts\python training\stats.py play NAME --model DIR` plays and shows the counts. `DIR` holds `model.bin`, for example the mod's folder.
- `lab\venv\Scripts\python training\stats.py show NAME OTHER` puts two models side by side.
- `... stats.py play NAME --model DIR --take CARD,CARD` makes the model take these cards in half of the times they are offered, and shows whether it then wins more or less.
- `... stats.py play NAME --model DIR --no-rest 0-100` rules out healing at half of the rest sites where the model could also do something else (upgrade a card, or what a relic adds), and shows whether it then wins more or less, by act and by its health. `stats.py norest NAME` shows that again. The model plays as it learned to, so this does not show what a model trained to heal less would do.
- `... stats.py last NAME` looks at the run's last fight, the second of act 3's two bosses: health on arrival, potions used on the way, deck and relics, for the fights won and the fights lost.
- `... stats.py first NAME` looks at the boss before it, where the health for the last fight is kept or lost: health lost by boss, by the fight's length, by the health before it and by what the deck holds.

## An experiment: less resting in practice
`training/designs.py train cards --guide 0 --no-heal 0.5 --tag=-rest` trains the bigger model on a Windows PC with an NVIDIA card, and at half of the rest sites of its practice runs healing is not offered while there is something else to do there (upgrade a card, or what a relic adds). Tests are played by the game's own rules. It is off unless asked for, and a training started with it can only go on with it.
- The changed game side is built into a folder of its own, `lab\SimHostGpu-rest` (as step 2 under "Main PC", into that folder), and `set SIM_BUILD=-rest` in the window that starts the training makes the game copies come from there. `lab\SimHostRun` and `lab\SimHostGpu`, which the helpers must match, stay as they are.
- A second training without `--no-heal`, with another `--tag` and the same build, is what to compare it with: `tests.jsonl` of both, by decisions.
- `... stats.py play NAME --model DIR --no-heal 1` lets a model play numbered runs under the same rule.

## What a training's model tends to choose, hour by hour
`training/mac/selfplay.py` asks the tested model for its chances on a round of its practice games every ten minutes and writes the sums once an hour into the run's `habits.jsonl`. `lab/venv/bin/python training/habits.py RUN` shows the last six hours next to the run's first six: how random the choices are for every kind of decision, and for cards, shop items, relics, rest sites, paths and events the chance to take each when it is offered. Alarms come first: a kind of decision that became much more or less random, and anything offered often that the model all but never takes.

`--open-cards 0.003 --open-shops 0.003 --open-events 0.001` (selfplay.py and `designs.py train`; each off unless given) act on the second kind of alarm at card rewards, in shops, and at events and relic choices (so also for the relics an event offers): the less likely the model finds an option it is offered there, the harder its chance is pushed back up, so nothing is given up for good and everything is still tried now and then in practice. Rest sites and paths are left alone. The strengths are those of SpireNet's published Regent settings. The save does not remember the switches: give them again at every start; with them, `log.jsonl` says `open_cards`, `open_shops` and `open_events` in every line.

## Helper PCs
Download the helper from Releases, unpack it, and double-click `start-helper.cmd`. It asks for the address and key that `show-join-info.cmd` shows on the main PC.
Start the training on the main PC with `--helpers`. `lab\hub.json` holds the port, the key, and whether other PCs may connect (`listen`: `127.0.0.1` = no, `0.0.0.0` = yes); the firewall must let them in too.
Helpers can come and go at any time.

## A main computer without the game (for example a Mac)
It only learns; the helper PCs play the games and the tests. It needs this repository and Python 3.12 or newer with numpy and PyTorch in `lab/venv`.
A training is started on a PC with the game, and then moved:
1. On the PC that has it: `stop-training.cmd`, then `lab\venv\Scripts\python training\move.py give regent`.
2. On the new main computer: `lab/venv/bin/python training/move.py fetch regent`. It asks for the address and the key that `show-join-info.cmd` shows.
3. `lab/venv/bin/python training/same_learning.py check` compares the learning with the old computer's (made there with `same_learning.py record regent`).
4. `./start-training.sh` starts or continues, `./stop-training.sh` stops and saves.
5. Put the new main computer's address into `main_pc` in every `helper-settings.json`. A list such as `["address 1", "address 2"]` lets helpers follow the training to whichever computer runs it.

The same steps in the other direction bring it back.
