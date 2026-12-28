#!/bin/bash
# The count of the pair (G11), the worked example and the estimates that were added after the test (marked with a diamond in the paper).
# usage: run_additions.sh <folder of the repository>    after goal_tables.py
set -eu
cd "$1"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
A="${GOAL_DATA:-$PWD/data/goal}"; O="${GOAL_OUT:-$PWD/out}"; R="$PWD/results/additions"; P="$O/panel"; T="$O/panel_train"; C="$O/choose.json"
mkdir -p "$R" "$P" "$T"
python additions/pair_count.py choose "$A" "$C" "$R/pair_chosen.json"
python additions/pair_count.py test "$A" "$O" "$R/pair_chosen.json" "$R/pair.json"
python additions/make_example.py "$A/jobhop_fit.npz" "$A/jobhop_test.npz" "$C" jobhop "$R/example.json"
python additions/upward_look.py "$O" "$A" "$R/upward.json"
python additions/list_change.py "$A" "$C" "$R/list_change.json"
python additions/after_test.py "$O" "$A" "$R/after_test.json"
python additions/path_look.py "$O" "$A" "$R/path_look.json"
python additions/tie_cover.py "$A" "$C" "$R/tie_cover.json"
python additions/arrival_pairs.py "$A" "$R/arrival_pairs.json"
python additions/exclusions.py "$R/exclusions.json"
for s in jobhop karrierewege; do python additions/panel_back.py "$A" $s; done
python additions/panel_gpu.py choose "$A" "$C" "$P/chosen.json"
cp "$P/chosen.json" "$R/panel_chosen.json"
for s in jobhop karrierewege; do python additions/panel_gpu.py lists "$A" "$C" "$P/chosen.json" $s "$P/${s}_lists.npz"; done
for s in jobhop karrierewege; do python additions/panel_gpu.py balance "$A" "$C" $s "$P/${s}_balance.npz"; done
for s in jobhop karrierewege; do
  python additions/panel_train.py grid "$A" "$C" $s "$T"
  for k in -1 0 1 2 3 4 5 6 7 8 9; do python additions/panel_train.py part "$A" "$C" $s "$T" $k; done
done
python additions/panel_look.py "$O" "$A" "$P" "$T" "$R/panel_look.json"
python additions/panel_steps.py "$A" "$C" "$R" "$R/panel_steps.json"
