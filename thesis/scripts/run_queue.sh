#!/bin/bash
# Sequential GPU job queue (one Isaac process at a time: parallel processes lower total throughput, STATUS decision 15).
# Usage: nohup thesis/scripts/run_queue.sh thesis/configs/queue.txt > thesis/logs/queue_<ts>.log 2>&1 &
# Queue file lines: "<name> <script> <args...>"  (blank / # lines ignored). The file is re-read after every job, so
# lines can be appended while the queue runs. Finished names go to <queue>.done; a job is skipped if listed there.
# Crash handling (Isaac Sim 6.0.1 can crash on this driver): every job runs in its own process group under a watchdog;
# a job whose log has not grown for QUEUE_STALL_S seconds (default 1800) is killed (whole group, incl. a local VLM
# server child). A non-zero exit or a kill is retried up to QUEUE_MAX_TRY times (default 3): results are resumable
# JSONL, so a retry continues with the seeds not yet written. Jobs that fail every try go to <queue>.failed.
cd "$(dirname "$0")/../.."
Q="$1"
DONE="$Q.done"
FAILED="$Q.failed"
STALL=${QUEUE_STALL_S:-1800}
MAXTRY=${QUEUE_MAX_TRY:-3}
touch "$DONE"
while true; do
  line=$(grep -v '^\s*#' "$Q" | grep -v '^\s*$' | while read -r n rest; do grep -qx "$n" "$DONE" || { echo "$n $rest"; break; }; done)
  [ -z "$line" ] && { echo "[queue] empty $(date '+%F %T')"; break; }
  name=${line%% *}; cmd=${line#* }
  ok=0
  for try in $(seq 1 "$MAXTRY"); do
    log="thesis/logs/${name}_$(date +%Y%m%d_%H%M%S).log"
    echo "[queue] start $name try $try $(date '+%F %T') -> $log"
    setsid thesis/scripts/run_isaac601.sh $cmd > "$log" 2>&1 &
    pid=$!
    size=-1; last=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
      sleep 30
      s=$(stat -c %s "$log" 2>/dev/null || echo 0); now=$(date +%s)
      if [ "$s" != "$size" ]; then size=$s; last=$now; fi
      if [ $((now - last)) -ge "$STALL" ]; then
        echo "[queue] $name: log silent for ${STALL}s -> killing process group $pid $(date '+%F %T')"
        kill -TERM -- -"$pid" 2>/dev/null; sleep 20; kill -KILL -- -"$pid" 2>/dev/null
        break
      fi
    done
    wait "$pid"; rc=$?
    echo "[queue] end $name try $try exit=$rc $(date '+%F %T')"
    [ "$rc" -eq 0 ] && { ok=1; break; }
    sleep 30
  done
  [ "$ok" -eq 1 ] || { echo "[queue] $name FAILED after $MAXTRY tries"; echo "$name" >> "$FAILED"; }
  echo "$name" >> "$DONE"
done
