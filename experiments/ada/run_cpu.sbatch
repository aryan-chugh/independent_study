#!/bin/bash
#SBATCH -J isdub-cpu
#SBATCH -A cvit
#SBATCH -p u22
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o isdub-cpu-%j.out
#
# The world-class-plan experiments that need no GPU, so they do not compete with the account's
# single GPU slot (gres/gpu=1):
#   P4  Segment-any-Text boundary path on both lectures (sat-3l-sm and sat-12l-sm)
#   P2  keep/translate lexicon mined from NPTEL human translations (Shiksha), scored on the gold set
#   P7  matched vs mismatched vs generic transplant with --n-eval clips per language (default 40)
#
#   sbatch --export=ALL,REPO=$HOME/isdub_src experiments/ada/run_cpu.sbatch
# ONLY_CPU="p4 p2 p7" selects steps. The research studies (docs/RESEARCH_DIRECTIONS.md) are
#   p7j  independent prosody-only judges for the P7 transplant, 9 languages (experiments/p7_judge.py)
#   p2t  term keep propensity across 8 languages, courses and terms (experiments/p2_term_propensity.py)
#   p1a  referential synchrony vs isochrony, real dubs + style lectures (experiments/p1_anchors.py)
# and are best submitted as separate jobs (CPU jobs do not count against the GPU limit), e.g.
#   ONLY_CPU=p7j CPU_TAG=p7j sbatch -c 16 --export=ALL experiments/ada/run_cpu.sbatch
set -uo pipefail
REPO=${REPO:-$HOME/isdub_src}
ONLY_CPU=${ONLY_CPU:-"p4 p2 p7"}
SCR=$(bash "$REPO/experiments/ada/pick_scratch.sh" 25) || exit 1
# Own environment: wtpsplit and the P7 extras must not change the venv that GPU jobs on this node reuse.
# CPU_TAG gives parallel CPU jobs that land on one node separate environments (no install races).
SCR=${SCR%/isdub}/isdub-cpu${CPU_TAG:+-$CPU_TAG}; mkdir -p "$SCR"
export ISDUB_P7_CACHE=$SCR/cache/p7  # decoded FLEURS features; home quota is too small
OUT=$SCR/runs/$SLURM_JOB_ID
RESULTS=$HOME/isdub_results/$SLURM_JOB_ID
echo "[cpu] $(hostname) scratch $SCR, $(nproc) cpus"
# CPU-only torch: the CUDA build's ~3 GB of nvidia wheels time out on ADA and no CPU job needs them.
export TORCH_FLAVOR=${TORCH_FLAVOR:-cpu}
# PyPI/CDN downloads fail transiently on ADA (job 76885: nvidia-curand); retry before giving up.
ok=0
for attempt in 1 2 3; do
  bash "$REPO/experiments/ada/setup_env.sh" "$SCR" && { ok=1; break; }
  echo "[cpu] setup attempt $attempt failed; retrying in 60 s"; sleep 60
done
[ $ok = 1 ] || { echo "[cpu] setup failed"; exit 1; }
source "$SCR/env.sh"
# Per-job numba JIT cache: a stale shared cache segfaulted librosa.yin (jobs 77611 and 78227, rc=139).
export NUMBA_CACHE_DIR="$SCR/numba-cache-${SLURM_JOB_ID:-local}"; rm -rf "$NUMBA_CACHE_DIR"
export PYTHONUNBUFFERED=1  # a crash must not take the buffered log with it
cd "$REPO"
# pyworld imports pkg_resources, which setuptools dropped in v81 (job 75157 failed on it).
source "$REPO/experiments/ada/uvi.sh"
uvi --python "$SCR/venv/bin/python" -q -c "$SCR/constraints.txt" "wtpsplit>=2.1" pyarrow pyworld \
    praat-parselmouth scikit-learn jiwer "setuptools<81" statsmodels wordfreq pyroomacoustics cmudict nara_wpe \
    "speechbrain>=1.0" sacrebleu \
    || echo "[cpu] extra deps failed; affected steps will fail"
NCPU=${SLURM_CPUS_PER_TASK:-8}
# Studies parallelise with processes; keep each process single-threaded so they do not oversubscribe.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT" "$RESULTS"
if [ -f "$HOME/isdub_data/lectures.tgz" ] && [ ! -f "$SCR/data/structural/video.mp4" ]; then
  mkdir -p "$SCR/data" && tar -xzf "$HOME/isdub_data/lectures.tgz" -C "$SCR/data" --wildcards '*/words.json' '*/audio.wav' '*/video.mp4' \
    && echo "[cpu] restored words, audio and video from ~/isdub_data"
fi
step() {
  local pid=$1 name=$2; shift 2
  [[ " $ONLY_CPU " == *" $pid "* ]] || return 0
  echo "[cpu] >>> $name"; local t0=$SECONDS
  "$@" < /dev/null > "$OUT/$name.log" 2>&1; local rc=$?
  echo "[cpu] <<< $name rc=$rc $((SECONDS - t0))s"; tail -n 30 "$OUT/$name.log"
}

for NAME in structural deeplearning; do
  L=$SCR/data/$NAME
  [ -f "$L/words.json" ] || { echo "[cpu] no words.json for $NAME"; continue; }
  for SAT in sat-3l-sm sat-12l-sm; do
    step p4 "$NAME-p4-$SAT" python experiments/p4_chunking.py --words "$L/words.json" --audio "$L/audio.wav" \
        --lm distilgpt2 --sat "$SAT" --out "$OUT/$NAME/p4-$SAT" --log "$OUT/$NAME/p4.jsonl"
  done
done
step p2 "p2-lexicon" python experiments/p2_mine_lexicon.py --max-pairs "${MAX_PAIRS:-300000}" \
    --out "$OUT/p2_lexicon" --log "$OUT/p2_lexicon.jsonl"
step p7 "p7-specificity" python experiments/p7_regional.py --specificity-only --langs bn,or,te,hi \
    --n-eval "${P7_EVAL:-40}" --f0 dio --out "$OUT/p7" --log "$OUT/p7.jsonl"

# ---- research studies (docs/RESEARCH_DIRECTIONS.md)
step p7j "p7-judge" env ISDUB_TORCH_THREADS=$NCPU python experiments/p7_judge.py --langs "${P7_LANGS:-hi,bn,mr,gu,or,ta,te,kn,ml}" \
    --n-train "${P7_TRAIN:-600}" --n-eval "${P7_EVAL:-40}" --indictts "${P7_INDICTTS:-80}" --workers "$NCPU" \
    --out "$OUT/p7_judge" --log "$OUT/p7_judge.jsonl"
step p2t "p2-propensity" python experiments/p2_term_propensity.py --langs "${P2_LANGS:-hin,ben,mar,guj,tam,tel,kan,mal}" \
    --max-pairs "${MAX_PAIRS:-400000}" --out "$OUT/p2_propensity" --log "$OUT/p2_propensity.jsonl"
P1A_ARGS=()
for NAME in structural deeplearning; do
  [ -f "$SCR/data/$NAME/video.mp4" ] && P1A_ARGS+=(--lecture "$NAME=$SCR/data/$NAME")
  SEG=$HOME/isdub_results/${P1A_DUBS_JOB:-75009}/data/$NAME/segments.json   # Parler dub durations
  [ -f "$SEG" ] && P1A_ARGS+=(--segments "$NAME=$SEG")
done
step p1a "p1-anchors" env OMP_NUM_THREADS=$NCPU python experiments/p1_anchors.py "${P1A_ARGS[@]}" --styles experiments/ada/lectures_styles.txt \
    --styles-root "$SCR/style_lectures" --mc "${P1A_MC:-30}" --out "$OUT/p1_anchors" --log "$OUT/p1_anchors.jsonl"
#   p4a  P4 monotone units + P3 focus devices, one multilingual alignment of 8 languages (experiments/align_studies.py)
step p4a "align-studies" env ISDUB_TORCH_THREADS=$NCPU python experiments/align_studies.py --langs "${P2_LANGS:-hin,ben,mar,guj,tam,tel,kan,mal}" \
    --n "${ALIGN_N:-3000}" --n-focus "${ALIGN_NF:-1500}" --out "$OUT/align" --log "$OUT/align.jsonl"
#   p5g  speech-slide grounding + labelling kit, real + style lectures (experiments/p5_grounding.py)
P5G_ARGS=()
for NAME in structural deeplearning; do
  [ -f "$SCR/data/$NAME/video.mp4" ] && P5G_ARGS+=(--lecture "$NAME=$SCR/data/$NAME")
done
LEX=$HOME/isdub_results/75192/p2_lexicon/lexicon.json
[ -f "$LEX" ] && P5G_ARGS+=(--lexicon "$LEX")
step p5g "p5-grounding" env OMP_NUM_THREADS=$NCPU python experiments/p5_grounding.py "${P5G_ARGS[@]}" \
    --styles experiments/ada/lectures_styles.txt --styles-root "$SCR/style_lectures" --out "$OUT/p5_grounding" --log "$OUT/p5_grounding.jsonl"
#   p6r  known-room benchmark: blind vs informed room identification, measured (OpenSLR SLR28) + simulated rooms
if [[ " $ONLY_CPU " == *" p6r "* ]]; then
  RIRDIR=$SCR/rirs/RIRS_NOISES/real_rirs_isotropic_noises
  if [ ! -d "$RIRDIR" ]; then
    mkdir -p "$SCR/rirs" && ( cd "$SCR/rirs" && { wget -q --timeout=60 -O rirs.zip https://us.openslr.org/resources/28/rirs_noises.zip \
      || wget -q --timeout=60 -O rirs.zip https://www.openslr.org/resources/28/rirs_noises.zip; } \
      && unzip -q -o rirs.zip 'RIRS_NOISES/real_rirs_isotropic_noises/*' && rm -f rirs.zip ) \
      || echo "[cpu] SLR28 download failed; simulated rooms only"
  fi
  # Second measured set: MIT environmental impulse-response survey (271 real places, 16 kHz; Traer & McDermott
  # 2016), mirrored on Hugging Face, which is fast from ADA (openslr.org gave ~15 KB/s).
  MITDIR=$SCR/rirs/mit
  [ -d "$MITDIR/16khz" ] || python -c "from huggingface_hub import snapshot_download as s; s('davidscripka/MIT_environmental_impulse_responses', repo_type='dataset', allow_patterns=['16khz/*'], local_dir='$MITDIR')" \
    || echo "[cpu] MIT IR download failed"
fi
#   p6s  same-room judge on held-out MIT rooms + real NPTEL lectures (experiments/p6_same_room.py)
if [[ " $ONLY_CPU " == *" p6s "* ]]; then
  MITDIR=$SCR/rirs/mit
  [ -d "$MITDIR/16khz" ] || python -c "from huggingface_hub import snapshot_download as s; s('davidscripka/MIT_environmental_impulse_responses', repo_type='dataset', allow_patterns=['16khz/*'], local_dir='$MITDIR')" \
    || echo "[cpu] MIT IR download failed"
fi
step p6s "p6-same-room" env OMP_NUM_THREADS=$NCPU python experiments/p6_same_room.py --mit-dir "${MITDIR:-none}/16khz" \
    --styles-root "$SCR/style_lectures" --out "$OUT/p6_same_room" --log "$OUT/p6_same_room.jsonl"
#   p7n  sounding native, part 1: teacher vs read register in 9 languages (experiments/p7_native_register.py)
step p7n "p7-native-register" env ISDUB_TORCH_THREADS=$NCPU python experiments/p7_native_register.py \
    --langs "${P7N_LANGS:-bn,ta,te,hi,mr,gu,kn,ml,or}" --lectures "${P7N_LECTURES:-6}" --workers "$NCPU" \
    --root "$SCR/native_audio" --lectures-json "${P7N_LECTURES_JSON:-}" --asr-seconds "${P7N_ASR_S:-150}" \
    --out "$OUT/p7_native" --log "$OUT/p7_native.jsonl"
#   p2l  sounding native, part 2: loanword pronunciation profiles from the P2 renderings (P2L_TERMS = terms_by_language.json)
step p2l "p2-loanword" python experiments/p2_loanword_phonology.py --terms "${P2L_TERMS:-none}" --out "$OUT/p2_loanword"
#   p4c  P4: does cutting at predicted monotone gaps keep chunk-wise translation quality? (NLLB on CPU)
#   p2p  P2 follow-up: do kept terms survive NLLB? placeholders vs inline native spelling (experiments/p2_placeholder.py)
step p2p "p2-placeholder" env ISDUB_TORCH_THREADS=$NCPU python experiments/p2_placeholder.py --langs "${P2_LANGS:-hin,ben,mar,guj,tam,tel,kan,mal}" \
    --n "${P2P_N:-200}" --out "$OUT/p2_placeholder" --log "$OUT/p2_placeholder.jsonl"
step p4c "p4-chunk-mt" env ISDUB_TORCH_THREADS=$NCPU python experiments/p4_chunk_mt.py --langs "${P2_LANGS:-hin,ben,mar,guj,tam,tel,kan,mal}" \
    --n-eval "${P4C_N:-300}" ${P4C_FLORES:+--flores "$P4C_FLORES"} --out "$OUT/p4_chunk_mt" --log "$OUT/p4_chunk_mt.jsonl"
#   p7t  P7: native teachers' lexical register (YouTube <lang>-orig captions) vs translated lectures (Shiksha)
step p7t "p7-native-text" python experiments/p7_native_text.py --langs "${P7T_LANGS:-hi,bn,mr,gu,ta,te,kn,ml}" \
    --lectures "${P7T_LECTURES:-40}" --root "$SCR/native_captions" --out "$OUT/p7_native_text" --log "$OUT/p7_native_text.jsonl"
#   p3t  P3: word-level emphasis transfer (source emphasis -> aligned target word -> MMS-TTS + WORLD), 8 languages
P3T_ARGS=()
if [ -z "${P3T_NO_MAIN:-}" ]; then  # confirmatory runs (P3T_NO_MAIN=1) use only unseen style-lecture minutes
  for NAME in structural deeplearning; do
    [ -f "$SCR/data/$NAME/words.json" ] && P3T_ARGS+=(--lecture "$NAME=$SCR/data/$NAME")
  done
fi
# P3T_EXTRA e.g. "--min-start 600 --st 4.5 --gain 4.5 --stretch 1.3 --levels medium=3:3:1.2,mild=2:2:1.1"
step p3t "p3-emphasis-transfer" env ISDUB_TORCH_THREADS=$NCPU python experiments/p3_emphasis_transfer.py "${P3T_ARGS[@]}" \
    --styles "${P3T_STYLES:-experiments/ada/lectures_styles.txt}" --styles-root "${P3T_ROOT:-$SCR/style_lectures}" \
    --langs "${P2_LANGS:-hin,ben,mar,guj,tam,tel,kan,mal}" \
    --n-sent "${P3T_N:-80}" ${P3T_EXTRA:-} --out "$OUT/p3_transfer" --log "$OUT/p3_transfer.jsonl"
#   p7r  P7: rewrite translated text into the native teacher register (markers + loans), judged on held-out lectures
step p7r "p7-native-rewrite" env ISDUB_TORCH_THREADS=$NCPU python experiments/p7_native_rewrite.py --langs "${P7T_LANGS:-hi,bn,mr,gu,ta,te,kn,ml}" \
    --lectures "${P7T_LECTURES:-40}" --root "${P7R_ROOT:-$SCR/native_captions}" --n-test "${P7R_N:-400}" --out "$OUT/p7_native_rewrite" --log "$OUT/p7_native_rewrite.jsonl"
#   p7tp P7: TTS prosody moved toward the native-teacher register (P7TP_LECTURES = lectures.json from p7n)
step p7tp "p7-teacher-prosody" env ISDUB_TORCH_THREADS=$NCPU python experiments/p7_teacher_prosody.py --langs "${P7T_LANGS:-hi,bn,mr,gu,ta,te,kn,ml}" \
    --lectures-json "${P7TP_LECTURES:-none}" --n-clips "${P7TP_N:-50}" --workers "$NCPU" --hub "$SCR/shiksha_hub" \
    --out "$OUT/p7_teacher" --log "$OUT/p7_teacher.jsonl"
#   p7f  P7 v2: TTS prosody fitted to the teacher register on DEV lectures, framing-matched judges on TEST lectures
step p7f "p7-register-fit" env ISDUB_TORCH_THREADS=$NCPU python experiments/p7_register_fit.py --langs "${P7F_LANGS:-mr,gu,ta,te,kn,ml,hi,bn}" \
    --lectures-json "${P7TP_LECTURES:-}" --n-dev "${P7F_DEV:-24}" --n-det "${P7F_DET:-40}" --n-test "${P7F_TEST:-60}" \
    --confirm-langs "${P7F_CONFIRM:-mr,gu,ta,te,kn,ml}" ${P7F_EXTRA:-} --workers "$NCPU" --hub "$SCR/shiksha_hub" \
    --out "$OUT/p7_register_fit" --log "$OUT/p7_register_fit.jsonl"
#   p5l  P5: Indic rendering read-back (shaped vs basic) and text removal on real keyframes with ground truth
if [[ " $ONLY_CPU " == *" p5l "* ]]; then  # job 78228 got a truncated big-lama.pt from torch hub
  LAMA_CK=${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints/big-lama.pt; mkdir -p "$(dirname "$LAMA_CK")"
  for i in 1 2 3; do
    python -c "import zipfile,sys; sys.exit(0 if zipfile.is_zipfile('$LAMA_CK') else 1)" 2>/dev/null && break
    echo "[cpu] fetching big-lama.pt (attempt $i)"; rm -f "$LAMA_CK"
    curl -fsSL --retry 5 --retry-delay 10 -o "$LAMA_CK" \
      https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt || rm -f "$LAMA_CK"
  done
  ls -la "$LAMA_CK" 2>&1
  python -c "import zipfile,sys; sys.exit(0 if zipfile.is_zipfile('$LAMA_CK') else 1)" 2>/dev/null \
    && mkdir -p "$HOME/isdub_data/torch_hub/checkpoints" && cp -n "$LAMA_CK" "$HOME/isdub_data/torch_hub/checkpoints/"
fi
step p5l "p5-localise" env OMP_NUM_THREADS=$NCPU python experiments/p5_localise_bench.py --keyframes "${P5L_KEYFRAMES:-none}" \
    --parts "${P5L_PARTS:-A,B}" --fonts "$HOME/isdub_data/fonts" --n-keyframes "${P5L_N:-160}" --out "$OUT/p5_localise" --log "$OUT/p5_localise.jsonl"
step p6r "p6-rooms" python experiments/p6_room_benchmark.py --rir-dir "${RIRDIR:-none}" --rooms "mit=${MITDIR:-none}/16khz" --simulated --n-rooms "${P6_ROOMS:-40}" \
    --workers "$NCPU" --out "$OUT/p6_rooms" --log "$OUT/p6_rooms.jsonl"

rsync -a --prune-empty-dirs --include='*/' --include='*.jsonl' --include='*.json' --include='*.md' --include='*.log' \
  --include='*.csv' --include='*.tsv' --include='**/label_kit/*.jpg' --include='**/kit/*.wav' --include='**/kit/**/*.wav' --include='**/examples/*.png' --include='**/examples/*.wav' --include='**/examples/**/*.wav' --exclude='hub/***' --exclude='*' "$OUT/" "$RESULTS/"
echo "[cpu] done -> $RESULTS"
