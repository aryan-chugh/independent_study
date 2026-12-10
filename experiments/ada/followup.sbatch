#!/bin/bash
#SBATCH -J isdub-fu
#SBATCH -A cvit
#SBATCH -p u22
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 06:00:00
#SBATCH -o isdub-fu-%j.out
# Follow-up studies on a CPU node with the demo environment (NLLB, MMS-TTS, EasyOCR):
#   p2_tts_terms.py (Latin vs native kept terms in MMS-TTS) and rt_profile.py (per-stage speed).
#   CPU_TAG=p5g-cpu sbatch -w gnode023 --export=ALL experiments/ada/followup.sbatch
set -uo pipefail
REPO=${REPO:-$HOME/isdub_src}
SCR=$(bash "$REPO/experiments/ada/pick_scratch.sh" 25) || exit 1
SCR=${SCR%/isdub}/isdub-cpu${CPU_TAG:+-$CPU_TAG}; mkdir -p "$SCR"
echo "[fu] $(hostname) scratch $SCR"
export TORCH_FLAVOR=${TORCH_FLAVOR:-cpu}
bash "$REPO/experiments/ada/setup_env.sh" "$SCR" || { echo "[fu] setup failed"; exit 1; }
source "$SCR/env.sh"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} ISDUB_TORCH_THREADS=${SLURM_CPUS_PER_TASK:-8} CUDA_VISIBLE_DEVICES=""
export NUMBA_CACHE_DIR="$SCR/numba-cache-$SLURM_JOB_ID"
cd "$REPO"
OUT=$HOME/isdub_results/$SLURM_JOB_ID; mkdir -p "$OUT"
python -c "import faster_whisper" 2>/dev/null || uv pip install --python "$(command -v python)" -q faster-whisper || echo "[fu] faster-whisper install failed"
python experiments/p2_tts_terms.py --out "$OUT/p2_tts_terms" 2>&1 | tee "$OUT/p2-tts-terms.log"
python experiments/rt_profile.py --video "$HOME/demo_tmp/cut/struct_190_260.mp4" --video-offset 190 \
  --sentences "$HOME/demo_tmp/structural/sentences.json" --lecture-audio "$HOME/demo_tmp/structural/audio.wav" \
  --out "$OUT/rt_profile" 2>&1 | tee "$OUT/rt-profile.log"
echo "[fu] done"; ls -R "$OUT" | head -20
