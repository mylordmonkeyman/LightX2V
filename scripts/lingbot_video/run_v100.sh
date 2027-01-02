#!/usr/bin/env bash
# Single-request LingBot V100 performance preset. Forward inference arguments.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1
cd "$root" || exit 1
export DTYPE=FP16 SENSITIVE_LAYER_DTYPE=FP32 LORA_DTYPE=FP32
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "${PYTHON:-/opt/ai/lightx2v-baseline/.venv/bin/python}" -m lightx2v.infer \
    --model_cls lingbot_video --task t2v \
    --model_path /var/lib/llama/models/lingbot-video-moe-30b-a3b \
    --config_json configs/lingbot_video/lingbot_video_v100_performance.json "$@"
