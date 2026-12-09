#!/usr/bin/env bash
# Shared-NPU guard (2026-11-13). Every 10 s: while another user is present on the NPS (npu_presence.sh: running a
# program, or logged in; idle connections older than 4 h are ignored) or today is listed in
# ~/photonic_MLIP/npu_reserved_days.txt (one YYYY-MM-DD per line, # comments), the reason is written into
# ~/photonic_MLIP/NPU_YIELD. Our NPU runs then end their segment within one step (photomlip.npu_yield; state saved) and
# no new segment starts (run_nps.sh, queues). 10 min after the last sign of another user, outside reserved days, the
# flag is emptied and the queues continue. One instance (flock). No arguments; log ~/photonic_MLIP/logs/npu_guard.log
# (anonymous: no records of individual users).
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
FLAG=$HOME/photonic_MLIP/NPU_YIELD
DAYS=$HOME/photonic_MLIP/npu_reserved_days.txt
LOG=$HOME/photonic_MLIP/logs/npu_guard.log
QUIET=${NPU_GUARD_QUIET_S:-600}
EVERY=${NPU_GUARD_EVERY_S:-10}
mkdir -p "$HOME/photonic_MLIP/logs"
exec 9> "$HOME/photonic_MLIP/.npu_guard.lock"
flock -n 9 || { echo "npu_guard already running"; exit 0; }
touch "$FLAG"
[ -f "$DAYS" ] || printf '# NPU reserved for other users on these days (YYYY-MM-DD, one per line); our runs pause all day.\n' > "$DAYS"
last=$(date +%s)
note=""
echo "$(date '+%F %T') guard started (flag: '$(cat "$FLAG")', idle connections ignored after $((NPU_IDLE_S / 3600)) h)" >> "$LOG"
while true; do
    now=$(date +%s)
    scan=$(_npu_scan)
    reason=$(sed -n 's/^block //p' <<< "$scan" | sort | tr '\n' ';' | sed 's/;$//; s/;/; /g')
    ignored=$(sed -n 's/^ignore //p' <<< "$scan")
    if [ "$ignored" != "$note" ]; then
        echo "$(date '+%F %T') ${ignored:-no idle connection ignored any more}${ignored:+: ignored}" >> "$LOG"
        note=$ignored
    fi
    if grep -v '^[[:space:]]*#' "$DAYS" | grep -q "^$(date +%F)"; then
        reason="reserved day $(date +%F)${reason:+; $reason}"
    fi
    if [ -n "$reason" ]; then
        last=$now
        if [ "$(cat "$FLAG")" != "$reason" ]; then
            echo "$(date '+%F %T') raised: $reason" >> "$LOG"
            echo "$reason" > "$FLAG"
        fi
    elif [ -s "$FLAG" ] && [ $((now - last)) -ge "$QUIET" ]; then
        echo "$(date '+%F %T') lowered: nobody else for $((QUIET / 60)) min" >> "$LOG"
        : > "$FLAG"
    fi
    sleep "$EVERY"
done
