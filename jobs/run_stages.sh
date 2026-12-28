#!/bin/bash
# Runs the units of the named stages one stage after the other, with low priority.
# usage: run_stages.sh <folder of the run> <parallel units> <stage> [<stage> ...]
# Finished units are skipped, so the same command goes on after a stop. Before a unit starts the card is looked at, and as long as another user computes on it nothing new starts.
set -u
cd "$1" || exit 1
P=$2; shift 2
export GOAL_DATA="${GOAL_DATA:-$PWD/data/goal}" GOAL_OUT="${GOAL_OUT:-$PWD/out}" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs "$GOAL_OUT"
# nothing starts without a written plan. protocol.md states what will be tested, LOCK holds its SHA-256
if [ "${GOAL_SMALL:-1}" = 1 ]; then
  [ -s protocol.md ] && [ -s LOCK ] || { echo "STOP, protocol.md or LOCK is missing or empty"; exit 5; }
  now=$(sha256sum protocol.md | cut -d' ' -f1)
  [ "${#now}" = 64 ] && [ "$now" = "$(tr -d '[:space:]' < LOCK)" ] || { echo "STOP, protocol.md is not the locked text"; exit 5; }
fi
LOCK="$GOAL_OUT/.supervisor"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then echo "another supervisor works here ($(cat "$LOCK"))"; exit 2; fi
echo $$ > "$LOCK"; trap 'rm -f "$LOCK"' EXIT
others() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do u=$(ps -o user= -p "$p" 2>/dev/null); [ -n "$u" ] && [ "$u" != "$(id -un)" ] && return 0; done; return 1; }
one() {
  while others; do echo "$(date -Is) WAIT, another user computes on the card" >> logs/supervisor.log; sleep 60; done
  n=$(echo "$1" | tr / _)
  nice -n 10 timeout 18000 python3 src/goal_run.py run "$1" >> "logs/$n.log" 2>&1; rc=$?
  echo "$(date -Is) rc=$rc $1" >> logs/supervisor.log
}
export -f one others
for s in "$@"; do
  echo "$(date -Is) STAGE $s" >> logs/supervisor.log
  k=$P; [ "$s" = look ] || [ "$s" = test ] && k=1
  python3 src/goal_run.py open "$s" > "$GOAL_OUT/.open" || { echo "$(date -Is) STOP, stage $s cannot be planned" >> logs/supervisor.log; exit 4; }
  xargs -r -P "$k" -I{} bash -c 'one "$@"' _ {} < "$GOAL_OUT/.open"
  python3 src/goal_run.py open "$s" > "$GOAL_OUT/.open" || exit 4
  left=$(wc -l < "$GOAL_OUT/.open")
  echo "$(date -Is) STAGE $s open units left $left" >> logs/supervisor.log
  [ "$left" -gt 0 ] && { echo "$(date -Is) STOP, stage $s is not complete" >> logs/supervisor.log; exit 3; }
done
echo "$(date -Is) END" >> logs/supervisor.log
