#!/bin/bash
#SBATCH -J isdub-real
#SBATCH -A cvit
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o isdub-real-%j.out
#
# Real-lecture benchmark of every IS solution path on one ADA GPU node.
#
#   sbatch --export=ALL,REPO=$HOME/isdub_src experiments/ada/run_real.sbatch
#
# LECTURES: file with "name|source|minutes" lines (source = URL, ytsearch1:query or
# a video path). LLM: Ollama model tag. ONLY: space-separated problem ids to run.
# Results (JSONL, REPORT.md and small artifacts) are copied to ~/isdub_results/<job id>.
set -uo pipefail
REPO=${REPO:-$HOME/isdub_src}
SCR=/ssd_scratch/$USER/isdub
LLM_TAG=${LLM:-qwen2.5:7b-instruct}
STUDENT_TAG=${STUDENT_LLM:-llama3.2:3b}
ONLY=${ONLY:-"p1 p2 p3 p4 p5 p6"}
LECTURES=${LECTURES:-$REPO/experiments/ada/lectures.txt}
OUT=$SCR/runs/$SLURM_JOB_ID
RESULTS=$HOME/isdub_results/$SLURM_JOB_ID

echo "[job] $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
bash "$REPO/experiments/ada/setup_env.sh" "$SCR" || { echo "[job] setup failed"; exit 1; }
source "$SCR/env.sh"
cd "$REPO"
python -c "import torch; print('[job] torch', torch.__version__, 'cuda', torch.cuda.is_available())"

ollama serve > "$SCR/ollama.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null' EXIT
for _ in $(seq 60); do curl -sf http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
ollama pull "$LLM_TAG" && ollama pull "$STUDENT_TAG" || { echo "[job] ollama pull failed"; exit 1; }
LLM_SPEC=openai:$LLM_TAG
RIFE=""
if rife-ncnn-vulkan -h >/dev/null 2>&1 && vulkaninfo --summary >/dev/null 2>&1; then RIFE=",rife"; fi
echo "[job] LLM=$LLM_SPEC student=$STUDENT_TAG rife=${RIFE:-no}"

mkdir -p "$OUT" "$RESULTS"
step() {  # step <problem> <name> <cmd...>: run, keep going on failure, log timing
  local pid=$1 name=$2; shift 2
  [[ " $ONLY " == *" $pid "* ]] || return 0
  echo "[job] >>> $name"; local t0=$SECONDS
  "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  echo "[job] <<< $name rc=$rc $((SECONDS - t0))s"; tail -n 25 "$OUT/$name.log"
}

while IFS='|' read -r NAME SOURCE MINUTES; do
  [[ -z "$NAME" || "$NAME" == \#* ]] && continue
  L=$SCR/data/$NAME; R=$OUT/$NAME; mkdir -p "$R"
  echo "[job] ===== lecture $NAME ($SOURCE, ${MINUTES} min)"
  python experiments/ada/prepare_lecture.py --source "$SOURCE" --minutes "$MINUTES" --out "$L" \
      --llm "$LLM_SPEC" 2>&1 | tee "$R/prepare.log" | grep -E "^\[prepare\]|Error|error" || true
  [ -f "$L/segments.json" ] || { echo "[job] prepare failed for $NAME"; continue; }

  step p1 "$NAME-p1" python experiments/p1_isochrony.py --video "$L/video.mp4" --segments "$L/segments.json" \
      --llm "$LLM_SPEC" --backends "dis,linear,ffmpeg-mci$RIFE" --out "$R/p1" --log "$R/p1.jsonl"
  step p2 "$NAME-p2" python experiments/p2_codemix.py --sentences "$L/sentences.txt" --translator "$LLM_SPEC" \
      --llm "$LLM_SPEC" --student-llm "openai:$STUDENT_TAG" --out "$R/p2" --log "$R/p2.jsonl"
  step p3 "$NAME-p3" python experiments/p3_prosody.py --audio "$L/audio.wav" --words "$L/words.json" \
      --translations "$L/translations.txt" --llm "$LLM_SPEC" \
      --tts-audio "$L/dub_flat.wav" "$L/dub_expressive.wav" \
      --tts-words "$L/dub_flat_words.json" "$L/dub_expressive_words.json" \
      $([ "${ACCEPT_COQUI_CPML:-0}" = 1 ] && echo --clone) --out "$R/p3"
  for LM in distilgpt2 HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B; do
    step p4 "$NAME-p4-${LM//\//_}" python experiments/p4_chunking.py --words "$L/words.json" --audio "$L/audio.wav" \
        --lm "$LM" --out "$R/p4" --log "$R/p4.jsonl"
  done
  step p5 "$NAME-p5" python experiments/p5_onscreen.py --video "$L/video.mp4" --detector easyocr \
      --translator "$LLM_SPEC" --inpaint telea,ns,lama --burn-in --out "$R/p5" --log "$R/p5.jsonl"
  step p6 "$NAME-p6" python experiments/p6_ambience.py --audio "$L/video.mp4" --dub "$L/dub_flat.wav" --demucs \
      --out "$R/p6"
  # The P2 gold set gives a reference-based view of the same models.
  step p2 "$NAME-p2-gold" python experiments/p2_codemix.py --translator "$LLM_SPEC" --llm "$LLM_SPEC" \
      --student-llm "openai:$STUDENT_TAG" --out "$R/p2-gold" --log "$R/p2-gold.jsonl"
done < "$LECTURES"

echo "[job] collecting results"
python - "$OUT" <<'EOF'
import glob, os, sys
sys.path.insert(0, ".")
from isdub.core.bench import load_results, markdown_table
out = sys.argv[1]
lines = ["# Real-lecture results\n"]
for lec in sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))):
    lines.append(f"\n## {lec}\n")
    for log in sorted(glob.glob(os.path.join(out, lec, "**", "*.jsonl"), recursive=True)):
        rows = load_results(log)
        if rows:
            lines.append(f"\n### {os.path.relpath(log, os.path.join(out, lec))}\n\n{markdown_table(rows)}\n")
open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8").write("\n".join(lines))
EOF
# Small files only: home quota is tight. Videos/audio stay on the node's scratch.
rsync -a --prune-empty-dirs --include='*/' \
  --include='*.jsonl' --include='*.json' --include='*.md' --include='*.log' --include='*.txt' \
  --include='*.ass' --include='*.html' --include='*.pdf' --include='*.ssml' --include='*.xml' \
  --exclude='*' "$OUT/" "$RESULTS/"
for lec in "$SCR"/data/*/; do
  n=$(basename "$lec"); mkdir -p "$RESULTS/data/$n"
  cp "$lec"/{sentences.txt,translations.txt,styles.json,segments.json} "$RESULTS/data/$n/" 2>/dev/null || true
done
echo "[job] done -> $RESULTS (artifacts on $(hostname):$OUT)"
