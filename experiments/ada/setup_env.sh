#!/bin/bash
# Build (or reuse) the research environment on a compute node's local SSD.
#
#   bash experiments/ada/setup_env.sh /ssd_scratch/$USER/isdub   # then: source <dir>/env.sh
#
# Everything heavy lives under <dir> (home quotas on ADA are small); only uv's
# binary goes to ~/.local/bin. /ssd_scratch is node-local, so a job that lands
# on a new node rebuilds once (~10 min) and later jobs on that node reuse it.
set -euo pipefail
SCR=${1:?usage: setup_env.sh <scratch dir>}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$SCR"/{cache,bin,models}

export UV_CACHE_DIR=$SCR/cache/uv UV_PYTHON_INSTALL_DIR=$SCR/python HF_HOME=$SCR/cache/hf \
       TORCH_HOME=$SCR/cache/torch XDG_CACHE_HOME=$SCR/cache PIP_CACHE_DIR=$SCR/cache/pip
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh; }
export PATH=$HOME/.local/bin:$SCR/bin:$PATH

cat > "$SCR/env.sh" <<EOF
module load u22/ffmpeg/7.1.1 2>/dev/null || true
export UV_CACHE_DIR=$UV_CACHE_DIR UV_PYTHON_INSTALL_DIR=$UV_PYTHON_INSTALL_DIR HF_HOME=$HF_HOME
export TORCH_HOME=$TORCH_HOME XDG_CACHE_HOME=$XDG_CACHE_HOME PIP_CACHE_DIR=$PIP_CACHE_DIR
export OLLAMA_MODELS=$SCR/models/ollama OLLAMA_HOST=127.0.0.1:11434 OLLAMA_KEEP_ALIVE=2m
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1 ISDUB_CACHE=$SCR/cache/llm
export PATH=$HOME/.local/bin:$SCR/bin:$SCR/ollama/bin:\$PATH
source $SCR/venv/bin/activate
EOF

STAMP=$SCR/.env-v1-done
if [ -f "$STAMP" ]; then echo "[setup] reusing $SCR"; exit 0; fi

echo "[setup] python env"
uv venv "$SCR/venv" --python 3.10 -q
PY=$SCR/venv/bin/python
# torch 2.6 + cu124 still ships kernels for Pascal (sm_61, ADA's GTX 1080 Ti); 2.8+ cu128 does not.
printf 'torch==2.6.0\ntorchvision==0.21.0\ntorchaudio==2.6.0\n' > "$SCR/constraints.txt"
uv pip install --python "$PY" -q -r "$SCR/constraints.txt" --index-url https://download.pytorch.org/whl/cu124
# Later installs are constrained so nothing silently swaps torch for a build without Pascal kernels.
uv pip install --python "$PY" -q -c "$SCR/constraints.txt" -e "$REPO[nlp,audio,lm,pdf,llm,dev]" \
    "parler-tts @ git+https://github.com/huggingface/parler-tts.git" \
    faster-whisper==1.1.1 "yt-dlp>=2025.9" easyocr==1.7.2 \
    https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
# These two pin old pillow/torchaudio in their metadata but work with current versions.
uv pip install --python "$PY" -q --no-deps simple-lama-inpainting==0.1.2 demucs==4.0.1
uv pip install --python "$PY" -q -c "$SCR/constraints.txt" dora-search einops julius lameenc openunmix pyyaml tqdm fire

if [ "${ACCEPT_COQUI_CPML:-0}" = 1 ]; then
  # XTTS-v2 is under the Coqui Public Model License (non-commercial); only installed when accepted.
  TV=$("$PY" -c "import transformers; print(transformers.__version__)")
  uv pip install --python "$PY" -q -c "$SCR/constraints.txt" coqui-tts "transformers==$TV" || echo "[setup] coqui-tts did not resolve; XTTS skipped"
fi

echo "[setup] ollama"
if [ ! -x "$SCR/ollama/bin/ollama" ]; then
  mkdir -p "$SCR/ollama"
  curl -fsSL https://github.com/ollama/ollama/releases/download/v0.9.6/ollama-linux-amd64.tgz | tar -xz -C "$SCR/ollama"
fi

echo "[setup] rife-ncnn-vulkan (optional; needs a Vulkan driver on the node)"
if [ ! -x "$SCR/bin/rife-ncnn-vulkan" ]; then
  ( cd "$SCR/cache" && curl -fsSLO https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip \
    && "$PY" -m zipfile -e rife-ncnn-vulkan-20221029-ubuntu.zip . \
    && cp -r rife-ncnn-vulkan-20221029-ubuntu/* "$SCR/bin/" && chmod +x "$SCR/bin/rife-ncnn-vulkan" ) \
    || echo "[setup] RIFE download failed"
fi

touch "$STAMP"
echo "[setup] done: source $SCR/env.sh"
