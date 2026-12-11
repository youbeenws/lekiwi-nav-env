#!/bin/bash
# Sequential GPU job queue (one Isaac process at a time: parallel processes lower total throughput, STATUS decision 15).
# Usage: nohup thesis/scripts/run_queue.sh thesis/configs/queue.txt > thesis/logs/queue_<ts>.log 2>&1 &
# Queue file lines: "<name> <script> <args...>"  (blank / # lines ignored). The file is re-read after every job, so
# lines can be appended while the queue runs. Finished names go to <queue>.done; a job is skipped if listed there.
# Results are resumable JSONL, so a killed job simply resumes when re-queued.
cd "$(dirname "$0")/../.."
Q="$1"
DONE="$Q.done"
touch "$DONE"
while true; do
  line=$(grep -v '^\s*#' "$Q" | grep -v '^\s*$' | while read -r n rest; do grep -qx "$n" "$DONE" || { echo "$n $rest"; break; }; done)
  [ -z "$line" ] && { echo "[queue] empty $(date '+%F %T')"; break; }
  name=${line%% *}; cmd=${line#* }
  log="thesis/logs/${name}_$(date +%Y%m%d_%H%M%S).log"
  echo "[queue] start $name $(date '+%F %T') -> $log"
  thesis/scripts/run_isaac601.sh $cmd > "$log" 2>&1
  echo "[queue] end $name exit=$? $(date '+%F %T')"
  echo "$name" >> "$DONE"
done
