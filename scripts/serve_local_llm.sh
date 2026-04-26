#!/usr/bin/env bash
set -euo pipefail

PROFILE="${1:-24gb}"
MODEL_OVERRIDE="${2:-}"

HOST="${LOCAL_LLM_HOST:-127.0.0.1}"
PORT="${LOCAL_LLM_PORT:-8000}"
API_KEY="${LOCAL_LLM_API_KEY:-local-token}"
MAX_MODEL_LEN="${LOCAL_LLM_MAX_MODEL_LEN:-16384}"
DTYPE="${LOCAL_LLM_DTYPE:-auto}"

case "$PROFILE" in
  48gb)
    DEFAULT_MODEL="Qwen/Qwen2.5-32B-Instruct-AWQ"
    ;;
  24gb)
    DEFAULT_MODEL="Qwen/Qwen2.5-14B-Instruct-AWQ"
    ;;
  *)
    echo "Usage: $0 [24gb|48gb] [optional-model-override]" >&2
    exit 1
    ;;
esac

MODEL="${MODEL_OVERRIDE:-${LOCAL_LLM_MODEL:-$DEFAULT_MODEL}}"

echo "Starting local vLLM server"
echo "  profile: $PROFILE"
echo "  model: $MODEL"
echo "  host: $HOST"
echo "  port: $PORT"
echo "  max_model_len: $MAX_MODEL_LEN"

vllm serve "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --dtype "$DTYPE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --generation-config vllm
