# 引擎标定（Calibration）

同一条请求，换一张 GPU 或改一下批处理参数，耗时就可能不同。
标定就是让 Nimbus 在你实际使用的引擎上测一遍，看看处理一批输入（prefill）和生成下一批 token（decode）分别需要多久。

Nimbus 会在空闲引擎上跑一组不同大小的批次，用测得的耗时拟合线性模型（`StepModel`），
再根据预测误差的第 95 百分位数留出余量。[默认调度策略](commitment.md)靠这个模型判断新请求要等多久，以及会不会拖慢已有请求。

## 用命令行标定 { #server-extra }

安装 `llm-nimbus[server]`，按 [SGLang](sglang.md) 或 [llama.cpp](llama-cpp.md) 教程启动引擎。
模型、GPU 和启动参数要跟实际部署时一致。如果线上 SGLang 开了混合批处理，标定时也要加上 `--enable-mixed-chunk`。

**标定会清空缓存。** 开始前先暂停其他流量，直到验证结束。

=== "SGLang"

    --8<-- "docs/snippets/deploy.md:fit-sglang"

=== "llama.cpp"

    --8<-- "docs/snippets/deploy.md:fit-llama"

拟合完成后，Nimbus 会再跑一组没参与拟合的样本，检查预测耗时和实测值相差多少。
只有误差中位数不超过 15% 才会写入 `<profile>.json`。如果引擎开启了混合批处理，
验证时还得实际观察到混合批次。验证结果保存在 `provenance.validation`。

每次测量的原始记录都在 `<profile>.measurements.jsonl` 里。用 `--rows <file>` 可以复用这些记录重新拟合。
验证时仍然需要一台空闲的引擎，必要时还会补测混合批次。

## 在 Python 里标定 { #calibrate-extra }

如果你的程序直接调用 `llm_nimbus`，可以安装 `llm-nimbus[calibrate]`，把自己的引擎适配器传给 `calibrate()`。
这样，程序发出请求所花的时间也会算进模型的固定开销里。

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

`llm_nimbus.calibrate` 通过你实现的 `Engine`、`Client`、`Chunk` 和 `Usage` 接口发送测试请求，
不会另建网络连接。

## 设置延迟目标和云端参数 { #filling-in-slos-and-provider-defaults }

第一次标定后，配置文件里有本地引擎的耗时模型和默认的 TPOT 目标。
启动服务前，你还要填好首个 token 的时间预算和云端延迟。

**在 `slo` 里设置延迟目标。** 首个 token 的时间预算由 `ttft_fixed_ms`、`ttft_per_token_ms` 和
`ttft_threshold_tokens` 一起决定。预算为零时，服务无法启动。
`tpot_ms` 是后续 token 的平均输出间隔目标。`output_allowance_tokens` 控制每条请求预留的输出空间，默认是 `4096`。

**在 `provider` 里填写云端的实测值。**

- `stream_ms_per_token` 是云端平均每隔多少毫秒输出一个 token。如果它大于 `slo.tpot_ms`，Nimbus 就不设最晚转云时间。
- `margin_ms` 是给请求退回、转发和网络传输留出的时间，默认 30 毫秒。
- `ttft_fixed_ms` 是固定延迟，`ttft_per_input_token_ms` 是每多一个输入 token 增加的延迟。两者都填 `0` 时，每条请求都得用[请求头](server.md#request-headers)传入云端延迟估计值或这两个参数。

例如，首个 token 要在 2 秒内返回，云端预计要花 300 毫秒，之后平均每 10 毫秒输出一个 token。
把示例里的数字换成实际值，再用生成的 `serving.json` 启动 Nimbus。

--8<-- "docs/snippets/deploy.md:timings"

重新标定同一种工作负载时，命令行工具会自动读取已有配置。用 Python API 时，
把原配置作为 `seed` 传入，就能保留 `slo`、`provider` 和之前设置的 `model_context_tokens`。
如果想从头生成一份配置，传入 `seed=None` 即可。
