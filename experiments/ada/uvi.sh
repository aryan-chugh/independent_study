# Sourced by setup_env.sh, setup_parler.sh and run_cpu.sbatch.
#
# uvi = `uv pip install` that cannot hang. Downloads from files.pythonhosted.org crawl on ADA
# (55-80 KB/s measured 2026-11-14, vs 3 MB/s from Hugging Face) and a connection can stall outright:
# jobs 76819 and 76997-77003 sat 70-90 min on one idle socket. A wall-clock limit is wrong here
# (a 114 MB wheel needs ~30 min at that speed), so uv is restarted only when the uv cache, which
# it unpacks into while downloading, has not grown for UV_STALL_LIMIT seconds. Finished wheels stay
# cached, so a restart resumes rather than starts over.
#
# Optional mirror: if ~/.isdub_pypi_mirror exists, its first line (a simple-index URL) replaces
# PyPI as the default index; explicit --index-url arguments (the PyTorch index) still win. It is
# read on every attempt, so a running job switches at its next restart. Off unless that file exists.
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-120}
_uv_cache_kb() { du -sk "${UV_CACHE_DIR:-$HOME/.cache/uv}" 2>/dev/null | cut -f1 || true; }
uvi() {
  local a pid last now idle rc
  for a in 1 2 3 4 5; do
    if [ -s "$HOME/.isdub_pypi_mirror" ]; then
      export UV_DEFAULT_INDEX; UV_DEFAULT_INDEX=$(head -n1 "$HOME/.isdub_pypi_mirror")
      echo "[setup] PyPI mirror $UV_DEFAULT_INDEX" >&2
    fi
    uv pip install "$@" & pid=$!
    last=""; idle=0
    while kill -0 "$pid" 2>/dev/null; do
      sleep 30
      now=$(_uv_cache_kb)
      if [ "$now" = "$last" ]; then idle=$((idle + 30)); else idle=0; last=$now; fi
      if [ "$idle" -ge "${UV_STALL_LIMIT:-600}" ]; then
        echo "[setup] uv downloaded nothing for ${idle}s; restarting it" >&2
        kill "$pid" 2>/dev/null; sleep 5; kill -9 "$pid" 2>/dev/null
      fi
    done
    rc=0; wait "$pid" || rc=$?
    [ "$rc" = 0 ] && return 0
    echo "[setup] uv pip install failed or stalled (attempt $a/5, rc=$rc)" >&2
    sleep 20
  done
  return 1
}
