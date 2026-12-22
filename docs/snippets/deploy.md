<!-- Shared verbatim by both languages. Each section is a separate copyable example. -->

<!-- --8<-- [start:install] -->
```bash
python -m pip install 'llm-nimbus[server]'
```
<!-- --8<-- [end:install] -->

<!-- --8<-- [start:sglang] -->
```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.6-35B-A3B-FP8 \
  --host 127.0.0.1 --port 30000 \
  --max-prefill-tokens 262144 --enable-cache-report \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --kv-events-config \
    '{"publisher":"zmq","endpoint":"tcp://127.0.0.1:5557","bind":true}'
```
<!-- --8<-- [end:sglang] -->

<!-- --8<-- [start:llama] -->
```bash
llama-server -m gpt-oss-20b-mxfp4.gguf --host 127.0.0.1 --port 30000 \
  -np 16 --kv-unified --kv-unified-per-slot 131072 \
  --cache-ram 0 --load-mode dio -fa on -ngl all -b 512 -ub 512
```
<!-- --8<-- [end:llama] -->

<!-- --8<-- [start:tokenizer-factory] -->
```python
from pathlib import Path

from .encoding_qwen4 import Qwen4ChatEncoder
from .tokenization_qwen4 import Qwen4Tokenizer


def load(model):
    tokenizer = Qwen4Tokenizer.from_pretrained(
        Path(__file__).parent, local_files_only=True
    )
    return tokenizer, Qwen4ChatEncoder(tokenizer).encode
```
<!-- --8<-- [end:tokenizer-factory] -->

<!-- --8<-- [start:fit-sglang] -->
```bash
python -m llm_nimbus.server.calibrate --engine sglang --workload coding \
  --engine-url http://127.0.0.1:30000 \
  --model Qwen/Qwen3.6-35B-A3B-FP8 --profile fit.json
```
<!-- --8<-- [end:fit-sglang] -->

<!-- --8<-- [start:fit-llama] -->
```bash
python -m llm_nimbus.server.calibrate --engine llama.cpp --workload coding \
  --engine-url http://127.0.0.1:30000 \
  --model openai/gpt-oss-20b --profile fit.json
```
<!-- --8<-- [end:fit-llama] -->

<!-- --8<-- [start:timings] -->
```bash
jq '.slo.ttft_fixed_ms = 2000 | .provider.ttft_fixed_ms = 300 |
    .provider.stream_ms_per_token = 10' fit.json > serving.json
```
<!-- --8<-- [end:timings] -->

<!-- --8<-- [start:serve-sglang] -->
```bash
python -m llm_nimbus.server --engine sglang \
  --engine-url http://127.0.0.1:30000 \
  --profile serving.json --listen 127.0.0.1:8000
```
<!-- --8<-- [end:serve-sglang] -->

<!-- --8<-- [start:serve-llama] -->
```bash
python -m llm_nimbus.server --engine llama.cpp \
  --engine-url http://127.0.0.1:30000 \
  --profile serving.json --listen 127.0.0.1:8000
```
<!-- --8<-- [end:serve-llama] -->

<!-- --8<-- [start:test-sglang] -->
```bash
curl -iN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.6-35B-A3B-FP8","stream":true,
       "messages":[{"role":"user","content":"What is a nimbus cloud?"}]}'
```
<!-- --8<-- [end:test-sglang] -->

<!-- --8<-- [start:test-llama] -->
```bash
curl -iN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"openai/gpt-oss-20b","stream":true,
       "messages":[{"role":"user","content":"What is a nimbus cloud?"}]}'
```
<!-- --8<-- [end:test-llama] -->

<!-- --8<-- [start:state] -->
```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/router/state |
  jq '{engine, policy, waiting, committed_waiting,
       capabilities, cache_mirror, engine_sync}'
```
<!-- --8<-- [end:state] -->

<!-- --8<-- [start:trace] -->
```bash
jq 'select(.caller_request_id == "debug-1") |
    {request_id, decision, cached_tokens_estimated, cached_tokens_reported,
     ttft_miss, tpot_miss}' requests.jsonl
```
<!-- --8<-- [end:trace] -->
