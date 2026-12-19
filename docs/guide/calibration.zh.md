# 引擎标定（Calibration）

Certified Commitment 依赖一份针对当前**引擎、模型、GPU 与启动参数**精确标定的**步长模型
（Step Model）**。标定流程会对空闲引擎执行一组 prefill/decode 静态批扫描，拟合线性步长
系数，按残差 P95 计算保守余量，并在留出样例（Holdout）上实时校验通过后输出 JSON 格式的
`Profile`。

## 命令行一键标定（`[server]` extra）

按[准入服务指南](server.md)启动本地引擎，保持与实际部署相同的参数。
只有线上使用 SGLang 混合批处理时才开启 `--enable-mixed-chunk`。
标定会清空缓存，运行期间请确保引擎**没有其他流量**。

=== "SGLang（Coding 场景）"

    ```bash
    python -m llm_nimbus.server.calibrate \
      --workload coding \
      --engine sglang \
      --engine-url http://127.0.0.1:30000 \
      --model Qwen/Qwen3.6-35B-A3B-FP8 \
      --profile onprem-coding-prefill-prio.json
    ```

=== "llama.cpp（Coding 场景）"

    ```bash
    python -m llm_nimbus.server.calibrate \
      --workload coding \
      --engine llama.cpp \
      --engine-url http://127.0.0.1:30000 \
      --model openai/gpt-oss-20b \
      --profile personal-coding.json
    ```

只有通过验证才会写入 `<profile>.json`。留出样例的误差中位数不得超过 15%，
混合批处理引擎还需在验证时能观测到混合批次的执行过程。
可在 `provenance.validation` 中查看验证结果。

`<profile>.measurements.jsonl` 保存测量记录。`--rows <file>` 可复用已有数据
拟合模型。仍需保持引擎空闲，程序会实时验证留出样例，必要时补测混合批次。

## 代码内调用标定（`[calibrate]` extra）

直接嵌入 `llm_nimbus` 的自研宿主，可以传入自己的引擎适配器对象跑标定，使拟合截距自动
包含宿主自身的派发延迟：

```python
from pathlib import Path

from llm_nimbus import Profile
from llm_nimbus.calibrate import calibrate


async def calibrate_coding(engine, vocab_size, out: Path):
    seed = Profile.read(out) if out.exists() else None
    return await calibrate(
        engine,
        model="Qwen/Qwen3.6-35B-A3B-FP8",
        vocab_size=vocab_size,
        workload="coding",
        seed=seed,
        out=out,
    )
```

`llm_nimbus.calibrate` 本身不建任何网络连接，全部探针均通过宿主实现的 `Engine`、
`Client`、`Chunk` 和 `Usage` 协议发出。

## 补填 SLO 与远端配置

全新生成的 profile 只写入引擎步长模型与默认 TPOT，TTFT 预算与远端配置留空，服务启动前
需按需填写：

- **`slo`**：填写 `ttft_fixed_ms`、`ttft_per_token_ms`、`ttft_threshold_tokens`、
  `tpot_ms` 以及 `output_allowance_tokens`（默认 `4096`）。未填 TTFT 预算时服务会拒绝启动。
- **`provider`**：
    - `stream_ms_per_token`：远端路由的平均吐字间隔（若慢于 `slo.tpot_ms`，请求将不设 cutoff）。
    - `margin_ms`：退回、派发与网络余量（默认 `30.0` ms）。
    - `ttft_fixed_ms` 与 `ttft_per_input_token_ms`：调用方既没传 `X-Nimbus-Remote-TTFT-Ms`、
      也没传远端延迟线请求头时的兜底远端延迟线；若留为 `0`，则每个请求都必须带上其中一种
      （见[准入服务](server.md#request-headers)）。

重新标定同一工作负载时，命令行会自动读取已有的配置文件。使用 Python API 时，
请像上例一样将旧配置作为 `seed` 传入，以保留 `slo`、`provider` 和已设置的
`model_context_tokens`。传入 `seed=None` 会生成全新的配置。
