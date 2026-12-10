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
# a video path). LLM / STUDENT_LLM: isdub LLM specs. ONLY: space-separated problem ids to run.
# Results (JSONL, REPORT.md and small artifacts) are copied to ~/isdub_results/<job id>.
set -uo pipefail
REPO=${REPO:-$HOME/isdub_src}
SCR=$(bash "$REPO/experiments/ada/pick_scratch.sh" 40) || exit 1
echo "[job] scratch $SCR ($(df -h --output=avail "$SCR" | tail -1) free)"
# Models run in-process via transformers (hf: specs); openai: specs need a server you start yourself.
# Qwen3-8B: Apache-2.0, not gated, far better Hindi than Qwen2.5-7B (which mistranslated in smoke runs).
LLM_SPEC=${LLM:-hf:Qwen/Qwen3-8B@4bit}
STUDENT_SPEC=${STUDENT_LLM:-hf:Qwen/Qwen2.5-3B-Instruct@4bit}
ONLY=${ONLY:-"p1 p2 p3 p4 p5 p6"}
LECTURES=${LECTURES:-$REPO/experiments/ada/lectures.txt}
OUT=$SCR/runs/$SLURM_JOB_ID
RESULTS=$HOME/isdub_results/$SLURM_JOB_ID

echo "[job] $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
ok=0  # PyPI/CDN failures on ADA are transient (jobs 76885, 76819); retry before giving up
for attempt in 1 2 3; do
  bash "$REPO/experiments/ada/setup_env.sh" "$SCR" && { ok=1; break; }
  echo "[job] setup attempt $attempt failed; retrying in 60 s"; sleep 60
done
[ $ok = 1 ] || { echo "[job] setup failed"; exit 1; }
source "$SCR/env.sh"
cd "$REPO"
python -c "import torch; print('[job] torch', torch.__version__, 'cuda', torch.cuda.is_available())"

for SPEC in "$LLM_SPEC" "$STUDENT_SPEC"; do  # fetch weights up front so a bad name fails fast
  [[ $SPEC == hf:* ]] || continue
  R=${SPEC#hf:}; R=${R%@*}
  python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])" "$R" >/dev/null     || { echo "[job] could not download $R"; exit 1; }
done
RIFE=""
if rife-ncnn-vulkan -h >/dev/null 2>&1 && vulkaninfo --summary >/dev/null 2>&1; then RIFE=",rife"; fi
echo "[job] LLM=$LLM_SPEC student=$STUDENT_SPEC rife=${RIFE:-no}"

mkdir -p "$OUT" "$RESULTS"
# Compute nodes cannot reach dl.fbaipublicfiles.com; Demucs weights are fetched once on the login node.
if [ -d "$HOME/isdub_data/torch_hub/checkpoints" ]; then
  mkdir -p "$TORCH_HOME/hub/checkpoints" && cp -n "$HOME"/isdub_data/torch_hub/checkpoints/* "$TORCH_HOME/hub/checkpoints/"
fi
# Lecture data is node-local; ~/isdub_data/lectures.tgz (small files only) lets any node reuse a
# lecture that was prepared earlier instead of re-downloading, re-transcribing and re-translating it.
if [ -f "$HOME/isdub_data/lectures.tgz" ] && [ ! -d "$SCR/data" ]; then
  mkdir -p "$SCR/data" && tar -xzf "$HOME/isdub_data/lectures.tgz" -C "$SCR/data" && echo "[job] restored lectures from ~/isdub_data"
fi
step() {  # step <problem> <name> <cmd...>: run, keep going on failure, log timing
  local pid=$1 name=$2; shift 2
  if [[ $pid == stress ]]; then [[ " $ONLY " == *" stress "* || -n "${STRESS:-}" || "$ONLY" == "p1 p2 p3 p4 p5 p6" ]] || return 0
  else [[ " $ONLY " == *" $pid "* ]] || return 0; fi
  echo "[job] >>> $name"; local t0=$SECONDS
  "$@" < /dev/null > "$OUT/$name.log" 2>&1; local rc=$?
  echo "[job] <<< $name rc=$rc $((SECONDS - t0))s"; tail -n 25 "$OUT/$name.log"
}

# fd 3, not stdin: a child that reads stdin (ffmpeg does) would swallow the remaining lectures.
while IFS='|' read -r NAME SOURCE MINUTES <&3; do
  [[ -z "$NAME" || "$NAME" == \#* ]] && continue
  # lecture preparation is only needed by the per-lecture problems (ONLY="p7n" alone skips it)
  case " $ONLY " in *" p1 "*|*" p2 "*|*" p3 "*|*" p4 "*|*" p5 "*|*" p6 "*) ;; *) break ;; esac
  L=$SCR/data/$NAME; R=$OUT/$NAME; mkdir -p "$R"
  echo "[job] ===== lecture $NAME ($SOURCE, ${MINUTES} min)"
  # NEW_DUBS=1 keeps the video, transcript, translations and style tags but regenerates every dub
  # (e.g. to replace flat MMS-TTS dubs with Indic Parler-TTS ones once a token is available).
  [ "${NEW_DUBS:-0}" = 1 ] && rm -rf "$L"/dub_* "$L"/segments.json "$L"/tts_text.txt
  # ~/isdub_data/seed/<lecture>: LLM output saved from an earlier job (repaired translations, P1
  # candidates) so a rerun skips hours of LLM time. Restored lectures carry no dub audio, so every
  # clip is regenerated from the seeded translations and segments.json is rebuilt.
  SEED=$HOME/isdub_data/seed/$NAME
  if [ -d "$SEED" ]; then
    mkdir -p "$L" "$R/p1_synth"
    [ -f "$SEED/translations.txt" ] && cp "$SEED/translations.txt" "$L/translations.txt"
    [ -f "$SEED/candidates.json" ] && cp -n "$SEED/candidates.json" "$R/p1_synth/"
    echo "[job] seeded $NAME from $SEED: $(ls "$SEED" | tr '\n' ' ')"
  fi
  python experiments/ada/prepare_lecture.py --source "$SOURCE" --minutes "$MINUTES" --out "$L" \
      --llm "$LLM_SPEC" < /dev/null 2>&1 | tee "$R/prepare.log" | grep -E "^\[prepare\]|Error|error" || true
  [ -f "$L/translations.txt" ] || { echo "[job] prepare failed for $NAME (see $R/prepare.log)"; continue; }
  # Steps that need the dub (P1, P3 dub eval, P6) are skipped if TTS failed; the rest still run.
  HAVE_DUB=0; [ -f "$L/segments.json" ] && [ -f "$L/dub_flat.wav" ] && HAVE_DUB=1
  echo "[job] dub available: $HAVE_DUB"

  # P1_BACKENDS / P1_NO_MT let a rerun redo only the interpolators (Path C costs hours of LLM time).
  P1_MT=(--llm "$LLM_SPEC"); [ "${P1_NO_MT:-0}" = 1 ] && P1_MT=()
  P1_BE=${P1_BACKENDS:-dis,linear,rife-torch,ffmpeg-mci$RIFE}; [ "$P1_BE" = none ] && P1_BE=""
  [ $HAVE_DUB = 1 ] && step p1 "$NAME-p1" python experiments/p1_isochrony.py --video "$L/video.mp4" \
      --segments "$L/segments.json" "${P1_MT[@]}" --backends "$P1_BE" \
      --out "$R/p1" --log "$R/p1.jsonl"
  # World-class plan, P1: duration-aware MT checked with the real Parler voice (needs the Parler venv).
  [ $HAVE_DUB = 1 ] && [ "${P1_SYNTH:-1}" = 1 ] && [ -n "${ISDUB_TTS_PY:-}" ] && step p1 "$NAME-p1-synth" \
      python experiments/p1_synth_pick.py --lecture "$L" --llm "$LLM_SPEC" --out "$R/p1_synth" --log "$R/p1_synth.jsonl"
  # P3: word-level emphasis realised as Parler sub-utterances, with a split-flat control.
  [ $HAVE_DUB = 1 ] && [ "${P3_EMPH:-1}" = 1 ] && [ -n "${ISDUB_TTS_PY:-}" ] && step p3 "$NAME-p3-emph" \
      python experiments/p3_emphasis.py --lecture "$L" --out "$R/p3_emph" --log "$R/p3_emph.jsonl"
  if [ -z "${P2_TRANSLATORS:-}" ]; then
    step p2 "$NAME-p2" python experiments/p2_codemix.py --sentences "$L/sentences.txt" --translator "$LLM_SPEC" \
        --llm "$LLM_SPEC" --student-llm "$STUDENT_SPEC" --out "$R/p2" --log "$R/p2.jsonl"
  else  # compare several MT backends on the same sentences; tier-2 extraction and the debate use $LLM_SPEC
    for TR in $P2_TRANSLATORS; do
      TN=${TR//[:\/@]/_}
      step p2 "$NAME-p2-$TN" python experiments/p2_codemix.py --sentences "$L/sentences.txt" --translator "$TR" \
          --llm "$LLM_SPEC" --student-llm "$STUDENT_SPEC" --out "$R/p2-$TN" --log "$R/p2-$TN.jsonl"
    done
  fi
  DUBS=(); DUB_WORDS=()
  for V in flat expressive; do
    [ -f "$L/dub_$V.wav" ] && { DUBS+=("$L/dub_$V.wav"); DUB_WORDS+=("$L/dub_${V}_words.json"); }
  done
  step p3 "$NAME-p3" python experiments/p3_prosody.py --audio "$L/audio.wav" --words "$L/words.json" \
      --translations "$L/translations.txt" --llm "$LLM_SPEC" \
      ${DUBS[@]:+--tts-audio "${DUBS[@]}" --tts-words "${DUB_WORDS[@]}"} \
      $([ "${ACCEPT_COQUI_CPML:-0}" = 1 ] && echo --clone) --out "$R/p3"
  for LM in distilgpt2 HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B; do
    step p4 "$NAME-p4-${LM//\//_}" python experiments/p4_chunking.py --words "$L/words.json" --audio "$L/audio.wav" \
        --lm "$LM" --out "$R/p4" --log "$R/p4.jsonl"
  done
  step p5 "$NAME-p5" python experiments/p5_onscreen.py --video "$L/video.mp4" --detector easyocr \
      --translator "$LLM_SPEC" --inpaint telea,ns,lama --burn-in --readback --out "$R/p5" --log "$R/p5.jsonl"
  [ $HAVE_DUB = 1 ] && step p6 "$NAME-p6" python experiments/p6_ambience.py --audio "$L/video.mp4" \
      --dub "$L/dub_flat.wav" --demucs --out "$R/p6"
done 3< "$LECTURES"

# The bundled P2 gold set (gold keep-terms + reference Hinglish) scores the same models once per job.
mkdir -p "$OUT/gold"
OUT_SAVE=$OUT; OUT=$OUT/gold
if [ -z "${P2_TRANSLATORS:-}" ]; then
  step p2 "p2-gold" python experiments/p2_codemix.py --translator "$LLM_SPEC" --llm "$LLM_SPEC" \
      --student-llm "$STUDENT_SPEC" --out "$OUT/p2" --log "$OUT/p2.jsonl"
else
  for TR in $P2_TRANSLATORS; do
    TN=${TR//[:\/@]/_}
    step p2 "p2-gold-$TN" python experiments/p2_codemix.py --translator "$TR" --llm "$LLM_SPEC" \
        --student-llm "$STUDENT_SPEC" --out "$OUT/p2-$TN" --log "$OUT/p2-$TN.jsonl"
  done
fi
OUT=$OUT_SAVE

# ---- Stress ("make and break") suites with the real models; each keeps going if another fails.
if [[ " $ONLY " == *" stress "* || "$ONLY" == "p1 p2 p3 p4 p5 p6" ]]; then
  S=$OUT/stress; mkdir -p "$S"
  OUT_SAVE=$OUT; OUT=$S
  # STRESS_ONLY="p2 p3" runs just those suites (default: all six)
  sstep() { local k=$1; shift; [[ " ${STRESS_ONLY:-p1 p2 p3 p4 p5 p6} " == *" $k "* ]] && step stress "$@"; }
  sstep p1 "stress-p1" python experiments/stress_p1.py --out "$S/p1" --log "$S/stress_p1.jsonl"
  sstep p2 "stress-p2" python experiments/stress_p2.py --translator "${STRESS_TRANSLATOR:-$LLM_SPEC}" --llm "$LLM_SPEC" \
      --out "$S/p2" --log "$S/stress_p2.jsonl"
  sstep p3 "stress-p3" python experiments/stress_p3.py --llm "$LLM_SPEC" --out "$S/p3"
  for LM in distilgpt2 HuggingFaceTB/SmolLM2-360M Qwen/Qwen2.5-0.5B; do
    sstep p4 "stress-p4-${LM//\//_}" python experiments/stress_p4.py --lm "$LM" --out "$S/p4-${LM//\//_}" \
        --log "$S/stress_p4_${LM//\//_}.jsonl"
  done
  sstep p5 "stress-p5" python experiments/stress_p5.py --out "$S/p5" --log "$S/stress_p5.jsonl"
  sstep p6 "stress-p6" python experiments/stress_p6.py --demucs --out "$S/p6"
  OUT=$OUT_SAVE
  for f in "$S"/p*/summary.md "$S"/*/summary.md; do [ -f "$f" ] && cp "$f" "$S/$(basename "$(dirname "$f")")-summary.md"; done
fi

# Sounding native, part 3: voice casting x term spelling x teacher prosody, 8 languages (needs the CPU results:
# P7N_LEX = dir with pron_lexicon_<lang>.json, P7N_NATIVE = dir with judges.pkl + lecture fingerprints)
step p7n "p7-native-dub" python experiments/p7_native_dub.py --lexicon-dir "${P7N_LEX:-none}" --native-dir "${P7N_NATIVE:-none}" \
    --out "$OUT/p7_native_dub" --log "$OUT/p7_native_dub.jsonl"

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
