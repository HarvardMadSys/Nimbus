"""Whether a response kept its SLOs: its first token against its deadline, and the
pace of the tokens after it against the TPOT, from the times they arrived."""

from __future__ import annotations

from collections.abc import Sequence

from llm_nimbus.profile import SLO

EPSILON_MS = 1e-6


def tokens_produced(token_ms: Sequence[float], output_tokens: int) -> int:
    """A response's tokens: its route's count, or one per time recorded where that
    count falls short, as for a stream that broke off before its usage."""
    return max(output_tokens, len(token_ms))


def slo_outcome(
    slo: SLO, ttft_deadline_ms: float, token_ms: list[float], output_tokens: int
) -> tuple[bool, bool, float]:
    """TTFT miss, TPOT miss, and how far the last token comes after it is due: the
    tokens after the first must average at most TPOT, from the first token to the
    last, and a request that misses TTFT counts there only."""
    if not token_ms:
        return True, False, 0.0
    if token_ms[0] > ttft_deadline_ms + EPSILON_MS:
        return True, False, 0.0
    tokens = tokens_produced(token_ms, output_tokens)
    overrun = token_ms[-1] - slo.token_due_ms(token_ms[0], tokens)
    return False, overrun > EPSILON_MS, max(overrun, 0.0)
