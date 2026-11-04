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
uv pip install --python "$TTS" -q -r "$SCR/constraints.txt" --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$TTS" -q -c "$SCR/constraints.txt" soundfile \
    "parler-tts @ git+https://github.com/huggingface/parler-tts.git"
"$TTS" -c "import parler_tts; print('[parler] ok')" || echo "[parler] install failed; dubs will use MMS-TTS"
