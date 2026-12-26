#!/bin/bash
set -euo pipefail
umask 077
i=$1
[[ $i =~ ^[0-3]$ ]]
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=$((2*i)),$((2*i+1))
port=$((31623+100*i))
kv=$((15557+100*i))
nccl=$((26571+100*i))
args=(--model-path "$PWD/glm" --served-model-name "$PWD/glm" --host 127.0.0.1 --port "$port" --nccl-port "$nccl"
 --tp-size 2 --kv-cache-dtype bfloat16 --mem-fraction-static 0.85
 --context-length 262144 --chunked-prefill-size 8192 --max-prefill-tokens 262144
 --random-seed 42 --stream-interval 1 --enable-metrics --enable-cache-report
 --kv-events-config "{\"publisher\":\"zmq\",\"endpoint\":\"tcp://127.0.0.1:$kv\",\"topic\":\"\",\"bind\":true}")
if (( i%2 )); then args+=(--enable-hierarchical-cache --hicache-ratio 4 --hicache-write-policy write_through);fi
args+=(--cuda-graph-backend-prefill disabled --cuda-graph-max-bs-decode 48)
[[ -d glm && -e prompts.ready ]]
printf '%q ' sgl/bin/python -m sglang.launch_server "${args[@]}"; echo
exec sgl/bin/python -m sglang.launch_server "${args[@]}"
