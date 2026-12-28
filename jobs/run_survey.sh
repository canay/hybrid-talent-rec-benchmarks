#!/bin/bash
# The test with goals that people had stated in advance. Ten test folds in two lanes, the exchanged goals, the claims N1 to N5, then every fold again with the engine of the study.
# usage: run_survey.sh <folder of the repository>    needs small.csv, names.txt and household.csv of nlsy_columns.py
set -u
cd "$1" || exit 1
O="${STATED_OUT:-$PWD/out/stated}"
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-4}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
mkdir -p "$O/run" "$O/logs" results/stated_goals
python src/stated.py careers "$O/careers.npz" || exit 1
# a part that fails leaves its name in the file, and the script stops after the stage with an exit code of its own
BAD="$O/logs/failed.txt"
lane() { for k in "$@"; do python src/stated.py "$MODE" "$O/careers.npz" "$O/run" "$k" > "$O/logs/${MODE}_$k.txt" 2>&1 || echo "$MODE $k" >> "$BAD"; done; }
done_or_stop() { wait; [ ! -s "$BAD" ] || { echo "STOP, failed:"; cat "$BAD"; exit 3; }; }
rm -f "$BAD"
MODE=fold; lane 0 2 4 6 8 & lane 1 3 5 7 9 & done_or_stop
MODE=shuffle; lane 1979 & lane 1982 & done_or_stop
python src/stated.py look "$O/careers.npz" "$O/run" results/stated_goals/result.json || exit 1
cp "$O"/run/fold_*.json results/stated_goals/ || exit 1
MODE=engine; lane 0 2 4 6 8 & lane 1 3 5 7 9 & done_or_stop
cat "$O"/logs/engine_*.txt
