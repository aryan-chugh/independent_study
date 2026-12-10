#!/bin/bash
# Build the Indic Parler-TTS venv on this node if (and only if) the saved Hugging Face token
# can open the gated repo. Safe to run every time: it does nothing when already built or
# when there is no access, so setup_env.sh calls it even for an already-stamped environment.
#
#   bash experiments/ada/setup_parler.sh /ssd_scratch/$USER/isdub
#
# Parler-TTS pins transformers 4.46, hence its own venv; tts_parler.py runs inside it.
set -uo pipefail
SCR=${1:?usage: setup_parler.sh <scratch dir>}
PY=$SCR/venv/bin/python
TTS=$SCR/venv-tts/bin/python
export UV_CACHE_DIR=$SCR/cache/uv UV_PYTHON_INSTALL_DIR=$SCR/python HF_HOME=$SCR/cache/hf
export PATH=$HOME/.local/bin:$PATH
source "$(dirname "$0")/uvi.sh"

if [ -x "$TTS" ] && "$TTS" -c "import parler_tts" 2>/dev/null; then
  echo "[parler] venv-tts ready"; exit 0
fi
TOKEN=$HOME/.cache/huggingface/token
if [ ! -f "$TOKEN" ]; then
  echo "[parler] no token at $TOKEN; dubs will use MMS-TTS"; exit 0
fi
export HF_TOKEN_PATH=$TOKEN
if ! "$PY" -c "from huggingface_hub import auth_check; auth_check('ai4bharat/indic-parler-tts')" 2>/dev/null; then
  echo "[parler] the token cannot open ai4bharat/indic-parler-tts (expired, or terms not accepted); dubs will use MMS-TTS"
  exit 0
fi
echo "[parler] building venv-tts"
[ -x "$TTS" ] || uv venv "$SCR/venv-tts" --python 3.10 -q
uvi --python "$TTS" -q -r "$SCR/constraints.txt" --index-url https://download.pytorch.org/whl/cu124
uvi --python "$TTS" -q -c "$SCR/constraints.txt" soundfile \
    "parler-tts @ git+https://github.com/huggingface/parler-tts.git"
# parler-tts' dependency chain (descript-audiotools) leaves an old protobuf in the venv, and the
# newest sentencepiece wheel was generated with a much newer protobuf than that. Two jobs died on it:
#   60081: "cannot import name 'runtime_version' from 'google.protobuf'"       (protobuf too old)
#   74996: "gencode 7.36.1 runtime 5.29.6 ... Runtime version cannot be older"  (protobuf 5 still too old)
# So try the fixes in order and keep the first that lets the Llama tokenizer load.
"$TTS" -c "import parler_tts; print('[parler] ok')" || echo "[parler] install failed; dubs will use MMS-TTS"
tok_ok() { "$TTS" -c "
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained('ai4bharat/indic-parler-tts')" >/dev/null 2>&1; }
if ! tok_ok; then
  echo "[parler] tokenizer fails; trying sentencepiece==0.2.0"
  uvi --python "$TTS" -q --no-deps "sentencepiece==0.2.0" "protobuf>=4.25,<6"
fi
if ! tok_ok; then
  echo "[parler] still failing; trying the newest protobuf"
  uvi --python "$TTS" -q --no-deps -U protobuf
fi
if tok_ok; then echo "[parler] tokenizer ok"; else
  echo "[parler] tokenizer smoke test FAILED; dubs will use MMS-TTS"
  "$TTS" -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('ai4bharat/indic-parler-tts')" 2>&1 | tail -3
fi
