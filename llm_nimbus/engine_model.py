"""An engine modeled on the profile's step model, to run the Router against, and
the passes it runs a batch in.

Passes take what the step model says, with no margins: mixing, each pass decodes
every running request and fills the rest of the chunk size with prompt pieces in
the order dispatched (Profile.pass_pieces), or, on an engine that orders them by
slot, in the order of slots drawn at random for each request, costing the pieces,
their attention over the running requests' KV, and the step model's mixed decode
cost (mixed_pass); prefilling first, a pass prefills every dispatched prompt while
running requests pause. Each pass's end reaches the Router as one boundary, first
tokens, completions, then decode tokens, and the Router's timers fire on time, or
at once where they were already due when set, both through the delivery layer the
driver uses (delivery.py), with no window. The
engine forms each pass as it starts, from the requests it has seen: one the Router
sends while requests run reaches it the profile's steps_ahead passes later, as a
real engine has started or formed its next steps by the time a step's tokens
reach the router, and one sent to an idle engine starts at once.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from llm_nimbus.delivery import Delivery
from llm_nimbus.profile import Profile
from llm_nimbus.router import Arrival, Dispatch


def mixed_pass(
    profile: Profile, rows: int, kv: int, prompts: Sequence[tuple[int, int, int]]
) -> tuple[float, list[int]]:
    """One pass of a mixing engine: rows decode at kv attended tokens, and prompts,
    as (prompt tokens, cached tokens, work tokens done), fill the rest of the chunk
    size in order, their tokens attending over the rows' KV. Its duration and each
    prompt's piece, fewer pieces than prompts when the pass ends a piece short."""
    step = profile.step
    work = [step.computed_tokens(prompt, cached) for prompt, cached, _ in prompts]
    counts = profile.pass_pieces(
        [(w - done, done, prompt - w) for (prompt, _, done), w in zip(prompts, work)],
        profile.chunk_size_tokens - rows,
    )
    duration_ms = step.pieces_ms(
        (prompt, cached, done, count)
        for (prompt, cached, done), count in zip(prompts, counts)
    )
    if rows:
        duration_ms += step.mixed_decode_ms(rows, kv)
        duration_ms += step.mixed_attention_ms(sum(counts), kv)
    return duration_ms, counts


def block_ends(
    profile: Profile,
    residents: Sequence[tuple[int, int]],
    batch: Sequence[tuple[int, int]],
    ends: Sequence[int | None],
    count: int,
) -> list[float] | None:
    """When a mixing engine's passes end, from a batch's dispatch, up to count of
    them: residents, as (prompt, tokens generated), end with the pass ends gives
    each, 0 for before the first and None for never; the batch's prompts, as
    (prompt, cached), fill each pass's room in order; and once they are done,
    decode steps follow. None if a pass fits no prompt work."""
    step = profile.step
    work = [step.computed_tokens(prompt, cached) for prompt, cached in batch]
    done = [0] * len(batch)
    running = {r: k for r, (_, k) in enumerate(residents) if ends[r] != 0}
    members: dict[int, int] = {}
    clock_ms, out = 0.0, []
    while len(out) < count:
        queue = [j for j in range(len(batch)) if done[j] < work[j]]
        rows = len(running) + len(members)
        kv = sum(residents[r][0] - 1 + k for r, k in running.items()) + sum(
            batch[j][0] - 1 + k for j, k in members.items()
        )
        counts: list[int] = []
        if queue:
            duration_ms, counts = mixed_pass(
                profile, rows, kv, [(*batch[j], done[j]) for j in queue]
            )
            if not counts:
                return None
            clock_ms += duration_ms
        else:
            clock_ms += step.decode_step_ms(rows, kv)
        out.append(clock_ms)
        for r in list(running):
            running[r] += 1
            if ends[r] == len(out):
                del running[r]
        for j in members:
            members[j] += 1
        for j, c in zip(queue, counts):
            done[j] += c
            if done[j] == work[j]:
                members[j] = 1
    return out


@dataclass
class Served:
    """What happened to one request: its route and the times of its tokens."""

    route: str | None = None
    token_ms: list[float] = field(default_factory=list)


class ModeledEngine:
    """The Router and a policy in front of the modeled engine, for a workload of
    (arrival ms, request id, prompt tokens, output tokens)."""

    def __init__(
        self,
        profile: Profile,
        policy: str,
        workload: list[tuple[float, str, int, int]],
        *,
        slot_order: bool | None = None,
        steps_ahead: int | None = None,
        seed: int = 0,
    ) -> None:
        self.profile = profile
        # The Router with its timers and boundaries, with no window: a pass's end
        # is one boundary.
        self.delivery = Delivery(profile, policy, step_window_ms=0.0)
        self.router = self.delivery.router
        self.arrivals = sorted(workload)
        self.prompts = {rid: prompt for _, rid, prompt, _ in workload}
        self.outputs = {rid: output for _, rid, _, output in workload}
        self.served: dict[str, Served] = defaultdict(Served)
        # Prompts dispatched locally, in order, with the work tokens done.
        self.queue: list[list] = []
        # Running requests, with the tokens generated.
        self.running: dict[str, int] = {}
        self.now_ms = 0.0
        # Whether passes take prompts in slot order, as the profile says unless
        # given, and the slot each local request runs in.
        self.slot_order = profile.slot_order if slot_order is None else slot_order
        self.slots: dict[str, int] = {}
        self.rng = random.Random(seed)
        # The passes the engine runs before it sees a request sent while others
        # run, the profile's unless given; the passes it has run; and the requests
        # sent that it has yet to see, with the pass count it sees each at.
        self.steps_ahead = profile.steps_ahead if steps_ahead is None else steps_ahead
        self.passes_done = 0
        self.incoming: list[tuple[int, list]] = []

    def run(self) -> dict[str, Served]:
        """Serve the workload to the end and return what each request got."""
        pending = None
        while True:
            if pending is None:
                pending = self.next_pass()
            arrival_ms = self.arrivals[0][0] if self.arrivals else math.inf
            wake_ms = self.delivery.next_wake_ms()
            # A timer due before now, as a cutoff that fell before its request
            # arrived, fires now: the clock never runs back.
            timer_ms = math.inf if wake_ms is None else max(self.now_ms, wake_ms)
            pass_ms = pending[0] if pending else math.inf
            now_ms = min(arrival_ms, timer_ms, pass_ms)
            if math.isinf(now_ms):
                return dict(self.served)
            self.now_ms = now_ms
            if now_ms == pass_ms:
                self.finish_pass(*pending[1:])
                pending = None
            elif now_ms == timer_ms:
                delivered = self.delivery.poll(now_ms)
                if delivered is not None:
                    self.send(delivered.dispatches)
            else:
                _, request_id, prompt, _ = self.arrivals.pop(0)
                self.apply(self.router.handle(Arrival(now_ms, request_id, prompt)))

    def next_pass(self) -> tuple[float, list, list] | None:
        """The pass the engine starts now: its end, the prompts it advances as
        (request id, work tokens), and the running requests it decodes."""
        step = self.profile.step
        # What was sent comes into view as the passes ahead of it end, or at once
        # once the engine has nothing else to run.
        idle = not self.running and not self.queue
        while self.incoming and (idle or self.incoming[0][0] <= self.passes_done):
            self.queue.append(self.incoming.pop(0)[1])
        running = list(self.running)
        kv = sum(self.prompts[i] - 1 + k for i, k in self.running.items())
        if not self.queue:
            if not running:
                return None
            return self.now_ms + step.decode_step_ms(len(running), kv), [], running
        if not self.profile.mixes:
            batch = [(self.prompts[i], 0) for i, _ in self.queue]
            duration_ms = step.prefill_batch_ms(batch, self.profile.chunk_size_tokens)
            pieces = [(i, self.prompts[i] - done) for i, done in self.queue]
            return self.now_ms + duration_ms, pieces, []
        if self.slot_order:
            self.queue.sort(key=lambda entry: self.slots[entry[0]])
        duration_ms, counts = mixed_pass(
            self.profile,
            len(running),
            kv,
            [(self.prompts[i], 0, done) for i, done in self.queue],
        )
        pieces = [(i, count) for (i, _), count in zip(self.queue, counts)]
        return self.now_ms + duration_ms, pieces, running

    def finish_pass(self, pieces: list, decoded: list) -> None:
        """Deliver a pass's end to the Router as one boundary."""
        self.passes_done += 1
        firsts, done, advanced = [], [], []
        for request_id in decoded:
            self.running[request_id] += 1
            self.served[request_id].token_ms.append(self.now_ms)
            advanced.append(request_id)
            if self.running[request_id] == self.outputs[request_id]:
                del self.running[request_id]
                done.append(request_id)
        for request_id, count in pieces:
            entry = next(e for e in self.queue if e[0] == request_id)
            entry[1] += count
            if entry[1] < self.prompts[request_id]:
                continue
            self.queue.remove(entry)
            firsts.append(request_id)
            self.served[request_id].token_ms.append(self.now_ms)
            if self.outputs[request_id] == 1:
                done.append(request_id)
            else:
                self.running[request_id] = 1
        for request_id in (*advanced, *firsts):
            self.delivery.tokens(self.now_ms, request_id, 1)
        for request_id in done:
            self.delivery.complete(self.now_ms, request_id, self.outputs[request_id])
        delivered = self.delivery.flush(self.now_ms)
        if delivered is not None:
            self.send(delivered.dispatches)

    def apply(self, intents) -> None:
        """Keep the intents' timers and send their dispatches."""
        self.send(self.delivery.apply(intents))

    def send(self, dispatches: Sequence[Dispatch]) -> None:
        for intent in dispatches:
            # A batch reaches the engine together, while requests run or not.
            busy = bool(self.running or self.queue)
            for request_id in intent.request_ids:
                self.served[request_id].route = intent.route
                if intent.route == "local":
                    if self.slot_order:
                        taken = {
                            self.slots[i]
                            for i in (
                                *self.running,
                                *(e[0] for e in self.queue),
                                *(e[0] for _, e in self.incoming),
                            )
                        }
                        free = range(self.profile.max_running_requests or 64)
                        self.slots[request_id] = self.rng.choice(
                            [s for s in free if s not in taken]
                        )
                    entry = [request_id, 0]
                    if busy:
                        seen_at = self.passes_done + self.steps_ahead
                        self.incoming.append((seen_at, entry))
                    else:
                        self.queue.append(entry)
                else:
                    self.served[request_id].token_ms = []

    def late_tokens(self) -> dict[str, list[int]]:
        """The local tokens, counted from one, that came late: the first past its
        TTFT deadline, or a later one behind pace, more than TPOT per token after
        the first."""
        late: dict[str, list[int]] = {}
        slo = self.profile.slo
        for request_id, served in self.served.items():
            if served.route != "local":
                continue
            deadline_ms = self.router.requests[request_id].ttft_deadline_ms
            first_ms = served.token_ms[0]
            missed = [
                k
                for k, at_ms in enumerate(served.token_ms, 1)
                if at_ms
                > (deadline_ms if k == 1 else slo.token_due_ms(first_ms, k)) + 1e-6
            ]
            if missed:
                late[request_id] = missed
        return late
