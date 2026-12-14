#!/bin/sh
# Make the llama.cpp model files for scripts/run_llamacpp.py: BF16 and Q4_K_M GGUFs of the same
# pinned Qwen3-1.7B snapshot the MLX runs use. Needs llama.cpp from Homebrew (brew install
# llama.cpp; the runs used 1.1.1, build 12977) and about 6 GB of free disk.
#
#   sh scripts/make_gguf.sh
#
# Homebrew's llama.cpp has no converter, so this fetches convert_hf_to_gguf.py from the same
# release (tag b12977) into a temporary folder with its own Python environment (torch 2.11.0,
# transformers 4.57.6, numpy 2.2.6, sentencepiece 0.2.3, protobuf 4.25.9), then deletes it.
set -e
cd "$(dirname "$0")/.."
TAG=b12977
REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e   # qdepth/models.py, Qwen3-1.7B
OUT="$HOME/.cache/qdepth/gguf"
mkdir -p "$OUT"
SNAP=$(.venv/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-1.7B', revision='$REV'))")
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git -C "$TMP" init -q src
git -C "$TMP/src" remote add origin https://github.com/ggml-org/llama.cpp.git
git -C "$TMP/src" sparse-checkout set --no-cone /convert_hf_to_gguf.py /gguf-py/ /conversion/
git -C "$TMP/src" fetch -q --depth 1 origin tag $TAG
git -C "$TMP/src" checkout -q $TAG
python3.12 -m venv "$TMP/venv"
"$TMP/venv/bin/pip" install -q "torch==2.11.0" "numpy==2.2.6" "sentencepiece==0.2.3" "transformers==4.57.6" "protobuf==4.25.9"
"$TMP/venv/bin/python" "$TMP/src/convert_hf_to_gguf.py" "$SNAP" --outtype bf16 --outfile "$OUT/Qwen3-1.7B-BF16.gguf"
llama-quantize "$OUT/Qwen3-1.7B-BF16.gguf" "$OUT/Qwen3-1.7B-Q4_K_M.gguf" Q4_K_M
ls -l "$OUT"
