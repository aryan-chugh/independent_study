#!/bin/bash
#SBATCH -J isdub-reel
#SBATCH -A cvit
#SBATCH -p u22
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o isdub-reel-%j.out
# Showcase demo (experiments/demo_dub.py) on a CPU node that already has an isdub env.
#   CPU_TAG=p5g-cpu sbatch -w gnode042 --export=ALL experiments/ada/demo.sbatch
set -uo pipefail
REPO=${REPO:-$HOME/isdub_src}
SCR=$(bash "$REPO/experiments/ada/pick_scratch.sh" 25) || exit 1
SCR=${SCR%/isdub}/isdub-cpu${CPU_TAG:+-$CPU_TAG}; mkdir -p "$SCR"
echo "[demo] $(hostname) scratch $SCR"
export TORCH_FLAVOR=${TORCH_FLAVOR:-cpu}
bash "$REPO/experiments/ada/setup_env.sh" "$SCR" || { echo "[demo] setup failed"; exit 1; }
source "$SCR/env.sh"
[ -f "$HOME/.isdub_keys" ] && source "$HOME/.isdub_keys"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} CUDA_VISIBLE_DEVICES=""
export NUMBA_CACHE_DIR="$SCR/numba-cache-$SLURM_JOB_ID"
cd "$REPO"
python -c "import PIL.features as f, imageio_ffmpeg, easyocr, cv2; print('[demo] raqm', f.check('raqm'), imageio_ffmpeg.get_ffmpeg_exe())"
OUT=$HOME/isdub_results/$SLURM_JOB_ID/reel; mkdir -p "$OUT"; cd $HOME/demo_tmp/reel_in
python "$REPO/experiments/demo_reel.py" spec.json "$OUT/reel_before_after.mp4"
echo "[reel] rc=$?"; ls -la "$OUT"
