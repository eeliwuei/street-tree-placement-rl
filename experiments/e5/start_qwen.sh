#!/bin/bash
# E5: start Qwen3-32B (bound to 127.0.0.1:18631 only), 4 parallel slots, 24k context per slot.
# LLAMA_SERVER_BIN: path to the llama.cpp llama-server binary (CUDA build).
# QWEN_GGUF: path to Qwen3-32B-Q4_K_M.gguf.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
: "${LLAMA_SERVER_BIN:?set LLAMA_SERVER_BIN to the llama.cpp llama-server binary}"
: "${QWEN_GGUF:?set QWEN_GGUF to Qwen3-32B-Q4_K_M.gguf}"
B="$(dirname "$LLAMA_SERVER_BIN")"
export LD_LIBRARY_PATH=$B
nohup "$LLAMA_SERVER_BIN" -m "$QWEN_GGUF" \
  --host 127.0.0.1 --port 18631 --alias qwen3-32b -ngl 99 -c 98304 -np 4 --jinja --reasoning-format deepseek \
  --no-webui -fa on -t 8 > llama_qwen32b.log 2>&1 < /dev/null &
echo $! > llama.pid
