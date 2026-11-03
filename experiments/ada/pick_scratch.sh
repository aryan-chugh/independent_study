#!/bin/bash
# Print a node-local working dir with at least $1 GB free (default 40).
# ADA nodes differ: some have a full /ssd_scratch, so fall back to /scratch and /tmp.
NEED_GB=${1:-40}
for base in /ssd_scratch /scratch /tmp; do
  dir=$base/$USER/isdub
  if [ -d "$dir" ] && [ -f "$dir/.env-v3-done" ]; then echo "$dir"; exit 0; fi  # reuse a built env
done
for base in /ssd_scratch /scratch /tmp; do
  [ -d "$base" ] || continue
  free=$(df -BG --output=avail "$base" 2>/dev/null | tail -1 | tr -dc 0-9)
  if [ "${free:-0}" -ge "$NEED_GB" ] && mkdir -p "$base/$USER/isdub" 2>/dev/null; then
    echo "$base/$USER/isdub"; exit 0
  fi
done
echo "no local disk with ${NEED_GB}G free on $(hostname)" >&2
exit 1
