#!/usr/bin/env bash
# Every 10 s: time, thermal pressure, GPU residency and power. Ctrl-C stops.
# powermetrics reads the SMC, so it needs sudo. BSD awk has no strftime, hence the shell loop.
sudo powermetrics --samplers thermal,gpu_power -i 10000 2>/dev/null |
  awk '
    /pressure/            { p = $NF }
    /GPU HW active resid/ { a = $NF }
    /GPU Power/           { print p, a, $(NF-1), $NF; fflush() }' |
  while read -r p a w u; do
    printf '%s  pressure %-9s  gpu active %-7s  %s %s\n' "$(date +%H:%M:%S)" "$p" "$a" "$w" "$u"
  done
