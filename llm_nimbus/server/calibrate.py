"""Calibration: measure the engine the router fronts and write the profile it serves
with.

    python -m llm_nimbus.server.calibrate --workload coding --engine sglang \\
        --engine-url http://127.0.0.1:30000 --model MODEL \\
        --profile onprem-coding-prefill-prio.json

The library's calibration (llm_nimbus.calibrate) runs the sweep, fits, and
validates; this command gives it the engine as the router reaches it, the adapter
and the upstream it serves with, so everything is timed at the router. Run it
against the engine and flags the router will serve with, launched for the workload
it will serve, and with no other traffic. `--rows FILE` fits a file's rows instead
of the sweep, whether calibration or SGLang's one_batch benchmark wrote them, and
still measures the holdouts live.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

from llm_nimbus.calibrate import WORKLOAD_SWEEPS, CalibrationError, calibrate
from llm_nimbus.profile import Profile
from llm_nimbus.server.engines import ENGINES
from llm_nimbus.server.tokenizer import load_tokenizer
from llm_nimbus.server.upstream import Upstream

log = logging.getLogger("nimbus.calibrate")


def attention_layout(model: str) -> dict[str, Any]:
    """The model's attention layout from its configuration: full, hybrid when some
    layers are recurrent or linear attention, or sliding window; with its expert
    count and its context, max_position_embeddings. Unknown when the configuration
    cannot be read."""
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model)
    except Exception as error:  # noqa: BLE001 - any failure leaves the layout unknown
        log.warning("attention layout unknown: %s", error)
        return {"layout": "unknown"}
    text = getattr(config, "text_config", None) or config
    layers = getattr(text, "num_hidden_layers", None)
    types = list(getattr(text, "layer_types", None) or [])
    kinds = set(types)
    window = getattr(text, "sliding_window", None)
    if getattr(text, "use_sliding_window", True) is False:
        window = None
    if kinds - {"full_attention", "sliding_attention"}:
        layout = "hybrid"
    elif "sliding_attention" in kinds or window:
        layout = "sliding_window"
    else:
        layout = "full"
    return {
        "layout": layout,
        "model_type": getattr(text, "model_type", None),
        "layers": layers,
        "full_attention_layers": types.count("full_attention") if types else layers,
        "sliding_window": window,
        "experts": getattr(text, "num_experts", None)
        or getattr(text, "num_local_experts", None),
        "max_position_embeddings": getattr(text, "max_position_embeddings", None),
    }


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(
        prog="python -m llm_nimbus.server.calibrate",
        description="Measure the engine and write the profile the router serves with.",
    )
    parser.add_argument(
        "--workload",
        choices=sorted(WORKLOAD_SWEEPS),
        required=True,
        help="the workload class the engine was launched for: it picks the sweep",
    )
    parser.add_argument("--engine", default="sglang", choices=sorted(ENGINES))
    parser.add_argument("--engine-url", required=True)
    parser.add_argument(
        "--model", required=True, help="model name for the engine and its tokenizer"
    )
    parser.add_argument(
        "--qwen4-tokenizer-package",
        metavar="PACKAGE",
        help="import the native Qwen4 tokenizer and encoder from this trusted local Python package",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="profile file to write; an existing one, for the same workload, keeps "
        "its SLO and provider",
    )
    parser.add_argument(
        "--rows",
        type=Path,
        default=None,
        help="fit these rows instead of running the sweep: JSONL in the format "
        "calibration writes, which SGLang's one_batch benchmark also writes",
    )
    args = parser.parse_args(argv)

    seed = Profile.read(args.profile) if args.profile.exists() else None
    vocab_size = len(load_tokenizer(args.model, args.qwen4_tokenizer_package)[0])
    try:
        asyncio.run(
            calibrate(
                ENGINES[args.engine](Upstream(args.engine_url)),
                args.model,
                vocab_size,
                args.workload,
                seed=seed,
                out=args.profile,
                rows_file=args.rows,
                layout=attention_layout(args.model),
            )
        )
    except CalibrationError as error:
        sys.exit(f"calibration failed: {error}")


if __name__ == "__main__":
    main()
