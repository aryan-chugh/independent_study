#!/bin/bash
#SBATCH -J isdub-smoke
#SBATCH -A cvit
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o isdub-smoke-%j.out
#
# Quick check before a long run: builds the node env, then checks GPU, imports,
# the offline test suite, YouTube access for lectures.txt and Vulkan (for RIFE).
REPO=${REPO:-$HOME/isdub_src}
SCR=$(bash "$REPO/experiments/ada/pick_scratch.sh" 40) || exit 1
echo "[job] scratch $SCR ($(df -h --output=avail "$SCR" | tail -1) free)"
echo "[smoke] $(hostname) $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
t0=$SECONDS
bash "$REPO/experiments/ada/setup_env.sh" "$SCR" || { echo "[smoke] SETUP FAILED"; exit 1; }
echo "[smoke] setup took $((SECONDS - t0))s"
source "$SCR/env.sh"
cd "$REPO"
echo "[smoke] $(which ffmpeg) $(ffmpeg -version | head -1)"
echo "[smoke] ffmpeg libx264: $(ffmpeg -hide_banner -encoders 2>/dev/null | grep -c libx264) ass filter: $(ffmpeg -hide_banner -filters 2>/dev/null | grep -cw ass) ffprobe: $(which ffprobe)"
python - <<'PY'
import torch
ok = torch.cuda.is_available()
print("[smoke] torch", torch.__version__, "cuda", ok, torch.cuda.get_device_name(0) if ok else "")
if ok:
    x = torch.randn(1024, 1024, device="cuda")
    print("[smoke] cuda matmul ok", bool(torch.isfinite(x @ x).all()))
for m in ["parler_tts", "faster_whisper", "easyocr", "simple_lama_inpainting", "demucs", "spacy", "wordfreq",
          "transformers", "yt_dlp"]:
    try:
        mod = __import__(m)
        print("[smoke] import", m, getattr(mod, "__version__", "ok"))
    except Exception as e:
        print("[smoke] import FAILED", m, type(e).__name__, e)
PY
python -m pytest -q -m "not slow" 2>&1 | tail -3
echo "[smoke] yt-dlp:"
while IFS='|' read -r N S M; do
  [[ -z "$N" || "$N" == \#* ]] && continue
  python -m yt_dlp --skip-download --no-playlist --print "$N | %(id)s | %(title)s | %(duration_string)s | %(license)s" "$S" < /dev/null 2>&1 | tail -2
done < experiments/ada/lectures.txt
# End-to-end on one minute of the first lecture: download, ASR, 4-bit LLM MT + style tags, Parler dubs.
FIRST=$(grep -v '^#' experiments/ada/lectures.txt | head -1)
IFS='|' read -r N S M <<< "$FIRST"
rm -rf "$SCR/smoke-lecture"
python experiments/ada/prepare_lecture.py --source "$S" --minutes 1 --out "$SCR/smoke-lecture"     --llm "${LLM:-hf:Qwen/Qwen3-8B@4bit}" 2>&1 | grep -vE "it/s|s/it|%\|" | tail -25
ls -la "$SCR/smoke-lecture" 2>&1 | tail -20
head -3 "$SCR/smoke-lecture/translations.txt" 2>/dev/null
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "[smoke] vulkan: $(vulkaninfo --summary >/dev/null 2>&1 && echo yes || echo no)"
echo "[smoke] done in $((SECONDS - t0))s"
