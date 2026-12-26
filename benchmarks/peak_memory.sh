#!/usr/bin/env bash
# Run a command and report the peak resident memory (MB) of it and all its children, sampled every 0.5 s.
"$@" &
pid=$!
peak=0
while kill -0 "$pid" 2>/dev/null; do
  now=$(ps -eo pid=,ppid=,rss= | awk -v root="$pid" '
    { parent[$1] = $2; rss[$1] = $3 }
    END { for (p in rss) { q = p; while (q > 1 && q != root) q = parent[q]; if (q == root) total += rss[p] } print int(total / 1024) }')
  if [ "${now:-0}" -gt "$peak" ]; then peak=$now; fi
  sleep 0.5
done
wait "$pid"; status=$?
echo "peak_rss_mb=$peak" >&2
exit $status
