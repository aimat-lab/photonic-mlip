# Shared-NPU presence check (2026-11-13), sourced by run_nps.sh, npu_guard.sh and the queues.
# npu_others prints what kind of presence there is ("another user running a program", "another user logged in"; no
# user names or programs: no records of individual users, 2026-11-13), nothing if the NPS is free. Users: uid >= 1000
# except ourselves.
# - Running a program always counts (user rule 2026-11-13: activity is never ignored), also after logout. Not counted
#   as programs: the systemd user manager, VS Code server programs and their terminal shells, bare shells, sleep.
# - A login (an "sshd: <user>@..." process, which includes a VS Code remote connection) counts while the user's newest
#   connection is younger than NPU_IDLE_S (4 h) or another user ran a program within the last NPU_IDLE_S. Idle
#   connections older than that are ignored (user rule 2026-11-13); npu_ignored then prints a note.
# The time another user last ran a program is kept in ~/photonic_MLIP/.npu_other_activity (one epoch number, no user
# identity); every check updates it. Without that file the 4 h count from the first check (conservative).
NPU_IDLE_S=${NPU_IDLE_S:-14400}
NPU_ACTIVITY=$HOME/photonic_MLIP/.npu_other_activity
_npu_scan() {  # lines "block <reason>" and "ignore <note>"
    local now last out
    now=$(date +%s)
    last=$(cat "$NPU_ACTIVITY" 2>/dev/null || true)
    [[ $last =~ ^[0-9]+$ ]] || { last=$now; echo "$now" > "$NPU_ACTIVITY"; }
    out=$(ps -eo uid=,etimes=,user:32=,args= | awk -v me="$USER" -v idle="$NPU_IDLE_S" -v since=$((now - last)) '
        $1 >= 1000 && $1 < 60000 && $3 != me {
            u = $3; t = $2; a = $0; sub(/^ *[0-9]+ +[0-9]+ +[^ ]+ +/, "", a)
            if (index(a, "sshd: " u) == 1) { if (!(u in conn) || t < conn[u]) conn[u] = t; next }
            if (a ~ /^\/usr\/lib\/systemd\/systemd --user/ || a ~ /^\(sd-pam\)/ || a ~ /\/\.vscode-server\// ||
                a ~ /^\/usr\/(bin|lib|libexec)\/(dbus-daemon|pipewire|wireplumber|gvfsd|at-spi)/ ||
                a ~ /^(-?bash|-?sh|bash -l|sleep [0-9.]+)$/) next
            busy = 1
        }
        END {
            if (busy) { print "block another user running a program"; since = 0 }
            for (u in conn) if (conn[u] < idle || since < idle) recent = 1; else old = 1
            if (recent) print "block another user logged in"
            else if (old) printf "ignore idle connection older than %g h\n", idle / 3600
        }')
    if [[ $out == *"running a program"* ]]; then
        echo "$now" > "$NPU_ACTIVITY.$$" && mv -f "$NPU_ACTIVITY.$$" "$NPU_ACTIVITY"
    fi
    [ -n "$out" ] && printf '%s\n' "$out"
    return 0
}
npu_others() { _npu_scan | sed -n 's/^block //p'; }
npu_ignored() { _npu_scan | sed -n 's/^ignore //p'; }
