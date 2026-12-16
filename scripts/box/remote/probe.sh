# Runs on a box under `bash -s`, after the lines want=, stage=, hf=, mode= (each %q-quoted by the sender).
# Prints only lines tagged BOXPROBE, since a box may print a login banner on the same stream:
#   BOXID <id in /root/box_id>      the rest is printed only when it equals $want
#   JOB <name>|none                 the job last started by job.sh (setup or stage)
#   ALIVE 1|0|x                     its wrapper process lives (x: cannot tell)
#   EXIT <code>|none                its exit code, once it ended
#   AGE <s>                         seconds since the last unit of work: the newest line of the progress file
#                                   (written once per unit of work done, never on a timer) or the newest write
#                                   in the weights download folder; the job's start when there is neither
#   PROMPTS <n> TOKENS <n>          the work counted in the progress file
# mode=stop first stops the job's whole process group (TERM, then KILL).
got=$(tr -d '[:space:]' < /root/box_id 2>/dev/null)
echo "BOXPROBE BOXID ${got:-none}"
[ "$got" = "$want" ] || exit 0
job=$(tr -d '[:space:]' < "$stage/current" 2>/dev/null)
echo "BOXPROBE JOB ${job:-none}"
[ -n "$job" ] || exit 0
pid=$(tr -d '[:space:]' < "$stage/$job.pid" 2>/dev/null)
alive() {
  case "$pid" in ''|*[!0-9]*) echo x; return ;; esac
  if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'job\.sh'; then echo 1
  elif [ -d /proc/1 ]; then echo 0
  else echo x; fi
}
if [ "$mode" = stop ] && [ "$(alive)" = 1 ]; then
  kill -TERM -- "-$pid" 2>/dev/null; sleep 15; kill -KILL -- "-$pid" 2>/dev/null; sleep 2
fi
echo "BOXPROBE ALIVE $(alive)"
code=$(tr -d '[:space:]' < "$stage/$job.exit" 2>/dev/null)
echo "BOXPROBE EXIT ${code:-none}"
newest=$( { [ -f "$stage/progress.tsv" ] && stat -c %Y "$stage/progress.tsv"
            [ -d "$hf" ] && find "$hf" -type f -printf '%T@\n' 2>/dev/null
            [ -f "$stage/$job.pid" ] && stat -c %Y "$stage/$job.pid"; } | sort -n | tail -1)
now=$(date +%s); newest=${newest%.*}; [ -n "$newest" ] || newest=$now
echo "BOXPROBE AGE $(( now > newest ? now - newest : 0 ))"
awk -F '\t' '{p += $2; t += $3} END {printf "BOXPROBE PROMPTS %d TOKENS %d\n", p, t}' \
  "$stage/progress.tsv" 2>/dev/null \
  || echo "BOXPROBE PROMPTS 0 TOKENS 0"
