#!/bin/sh
# For a main computer without the game, such as a Mac: it learns, the helper PCs play. Stops with Ctrl+C or ./stop-training.sh, and continues where it stopped.
cd "$(dirname "$0")" || exit 1
exec "${PYTHON:-lab/venv/bin/python}" -u training/train.py "${1:-regent}" --minutes 0 --workers 0 --helpers --decisions 196608
