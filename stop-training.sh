#!/bin/sh
# Asks the training to finish its round, save and stop.
cd "$(dirname "$0")" || exit 1
RUN="${1:-regent}"
if [ -d "lab/runs/$RUN" ]; then touch "lab/runs/$RUN/STOP" && echo "Asked the training to save and stop."; else echo "There is no training named $RUN."; fi
