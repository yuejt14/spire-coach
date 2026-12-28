#!/bin/sh
# For a main computer without the game, such as a Mac: it learns, the helper PCs play. Stops with Ctrl+C or ./stop-training.sh, and continues where it stopped.
# Anything after the name goes to train.py as well, for example: ./start-training.sh regent --lessons 64
cd "$(dirname "$0")" || exit 1
RUN="${1:-regent}"
[ $# -gt 0 ] && shift
exec "${PYTHON:-lab/venv/bin/python}" -u training/train.py "$RUN" --minutes 0 --workers 0 --helpers --decisions 196608 "$@"
