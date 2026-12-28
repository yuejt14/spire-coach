# Spire Coach

An AI for Slay the Spire 2, trained from scratch by playing: the goal is a mod that advises the player, first for the Regent, later also in co-op.
This is a hobby project, not connected to Mega Crit. It contains none of the game's files; you need your own copy of the game (v0.111.1) in Steam.

## How it works
- `src/SimHost`: runs the game's own rules without graphics, so many games can be played at once. The model sees only what a player can see; `hiddentest` checks that.
- `training/train.py`: the model plays whole runs, learns from them, and moves up through the Ascension levels.
- `training/hub.py`, `training/helper.py`: any number of other PCs at home can play along.
- `training/designs.py`, `training/nets.py`: compares larger model designs.
- `src/SpireCoach`: the mod itself, so far only an empty panel.

## Main PC
Needs Windows, an NVIDIA graphics card, the .NET 9 SDK, and Python 3.13 with numpy and PyTorch in `lab\venv`.
1. `lab\venv\Scripts\python training\get_game.py` copies what is needed from your Steam folder to `lab\game`.
2. Copy the files in `src\SimHost` to `lab\SimHostRun` and to `lab\SimHostGpu`, and in each run `dotnet build -c Release -p:GameDir=<this folder>\lab\game`.
3. `start-training.cmd` starts or continues, `stop-training.cmd` stops and saves.

## Helper PCs
Download the helper from Releases, unpack it, and double-click `start-helper.cmd`. It asks for the address and key that `show-join-info.cmd` shows on the main PC.
Start the training on the main PC with `--helpers`. `lab\hub.json` holds the port, the key, and whether other PCs may connect (`listen`: `127.0.0.1` = no, `0.0.0.0` = yes); the firewall must let them in too.
Helpers can come and go at any time.
