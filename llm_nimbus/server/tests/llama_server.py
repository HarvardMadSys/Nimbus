"""A fake llama-server on a virtual clock, for the suites that need the engine the
router fronts on a DGX Spark: its slots, mixed passes in slot order, prompt reuse,
context checkpoints, and streams."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

import httpx

from llm_nimbus.profile import StepModel
from llm_nimbus.server.upstream import Upstream

# The fake's batch size, unless a test sets its own.
N_BATCH = 256


def common_prefix(a: list[int], b: tuple[int, ...]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@dataclass
class FakeTask:
    """A request in one of the fake llama-server's slots."""

    ids: list[int]
    max_tokens: int
    cached: int
    timings: bool
    progress: bool
    processed: int = 0
    generated: int = 0
    cancelled: bool = False
    # The passes the server must have run before the task joins one.
    seen_at: int = 0
    events: asyncio.Queue = field(default_factory=asyncio.Queue)

    def __post_init__(self) -> None:
        self.processed = self.cached
        if self.progress:
            self.send_progress()

    @property
    def generating(self) -> bool:
        return self.processed == len(self.ids)

    def send_progress(self) -> None:
        self.events.put_nowait(
            {
                "choices": [{"index": 0, "text": "", "finish_reason": None}],
                "prompt_progress": {
                    "total": len(self.ids),
                    "cache": self.cached,
                    "processed": self.processed,
                },
            }
        )

    def emit(self) -> None:
        """One token, with the running count when asked; the last also closes the
        stream with a chunk of its own that carries the usage."""
        self.generated += 1
        timings = {"predicted_n": self.generated} if self.timings else None
        event: dict = {"choices": [{"index": 0, "text": "", "finish_reason": None}]}
        if timings:
            event["timings"] = timings
        self.events.put_nowait(event)
        if self.generated == self.max_tokens:
            usage = {
                "prompt_tokens": len(self.ids),
                "completion_tokens": self.generated,
                "prompt_tokens_details": {"cached_tokens": self.cached},
            }
            final = {
                "choices": [{"index": 0, "text": "", "finish_reason": "length"}],
                "usage": usage,
            }
            self.events.put_nowait(final)
            self.events.put_nowait(None)


class TaskStream(httpx.AsyncByteStream):
    """A task's events; closing it, as an abort does, cancels it."""

    def __init__(self, task: FakeTask) -> None:
        self.task = task

    async def __aiter__(self):
        while True:
            event = await self.task.events.get()
            if event is None:
                yield b"data: [DONE]\n\n"
                return
            yield b"data: " + json.dumps(event).encode() + b"\n\n"

    async def aclose(self) -> None:
        self.task.cancelled = True


class FakeLlamaServer:
    """llama-server on a virtual clock, running a step model in mixed passes: each
    pass decodes every generating slot once and fills the rest of the batch size
    with prompt pieces in slot order, at the step model's mixed decode cost beside
    them and a decode step's alone, its prompt tokens attending over the KV of the
    slots decoding beside them. A request runs in the slot it names and reuses the
    slot's last prompt up to their common prefix, short of its last token; it
    streams every token with the running output count when asked, and its prompt's
    progress after every pass with return_progress. The server forms each pass as
    it sends the last one's tokens, so a request sent while slots decode joins the
    pass after next, and one sent to a server with nothing else to run, at once.

    With splits, as for a sliding-window model, a prompt's piece also stops where
    that many of its tokens are left, the slot saves a checkpoint where each of its
    last two pieces starts, keeping them as llama-server does (save_checkpoint),
    and a prompt that does not continue the slot's whole prompt resumes from the
    newest checkpoint whose state lies within their common prefix, a token short
    of it."""

    def __init__(
        self,
        step: StepModel,
        *,
        slots: int = 8,
        n_ctx: int = 4_096,
        n_batch: int = N_BATCH,
        reuse: bool = True,
        splits: tuple[int, ...] = (),
        max_checkpoints: int = 32,
        min_step: int = 8_192,
    ) -> None:
        self.step, self.n_ctx, self.n_batch, self.reuse = step, n_ctx, n_batch, reuse
        self.splits = splits
        self.max_checkpoints, self.min_step = max_checkpoints, min_step
        self.held: list[list[int]] = [[] for _ in range(slots)]
        self.checkpoints: list[list[int]] = [[] for _ in range(slots)]
        self.tasks: dict[int, FakeTask] = {}
        # Every task whose stream may still hold events.
        self.streams: list[FakeTask] = []
        self.now_s = 0.0
        self.wake = asyncio.Event()
        self.loop_task: asyncio.Task | None = None
        self.sent_slots: list[int] = []
        self.passes = 0
        # Every request: its prompt's tokens, those it reused, and its max_tokens.
        self.requests: list[tuple[int, int, int]] = []

    def clock(self) -> float:
        return self.now_s

    def upstream(self) -> Upstream:
        async def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/props":
                settings = {"n_ctx": self.n_ctx}
                return httpx.Response(
                    200,
                    json={
                        "total_slots": len(self.held),
                        "default_generation_settings": settings,
                        "build_info": "b0-fake",
                    },
                )
            if path == "/v1/models":
                meta = {"n_vocab": 200_000}
                return httpx.Response(200, json={"data": [{"meta": meta}]})
            if path == "/slots":
                busy = [
                    {"id": i, "is_processing": i in self.tasks}
                    for i in range(len(self.held))
                ]
                return httpx.Response(200, json=busy)
            body = json.loads(request.content)
            task = self.submit(body)
            return httpx.Response(
                200,
                stream=TaskStream(task),
                headers={"content-type": "text/event-stream"},
            )

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://engine"
        )
        return Upstream("http://engine", http=http, clock=self.clock)

    def submit(self, body: dict) -> FakeTask:
        slot = body["id_slot"]
        if slot in self.tasks and self.tasks[slot].cancelled:
            # The engine releases a cancelled task's slot before the next starts.
            cancelled = self.tasks.pop(slot)
            self.held[slot] = cancelled.ids[: cancelled.processed]
        assert slot not in self.tasks, f"slot {slot} is busy"
        self.sent_slots.append(slot)
        ids = body["prompt"]
        shared = common_prefix(ids, tuple(self.held[slot])) if self.reuse else 0
        cached, bound = min(shared, len(ids) - 1), shared
        if self.splits and shared < len(self.held[slot]):
            # Short of the slot's whole prompt, only a checkpoint resumes it.
            held = reversed(self.checkpoints[slot])
            resume = next((c for c in held if c - 1 <= shared), 0)
            cached, bound = max(0, min(resume - 1, cached)), min(resume, shared)
        self.checkpoints[slot] = [c for c in self.checkpoints[slot] if c <= bound]
        self.requests.append((len(ids), cached, body["max_tokens"]))
        decoding = any(t.generating for t in self.tasks.values())
        task = FakeTask(
            ids,
            body["max_tokens"],
            cached,
            bool(body.get("timings_per_token")),
            bool(body.get("return_progress")),
            seen_at=self.passes + 1 if decoding else 0,
        )
        self.tasks[slot] = task
        self.streams.append(task)
        self.wake.set()
        if self.loop_task is None:
            self.loop_task = asyncio.get_running_loop().create_task(self.run())
        return task

    def save_checkpoint(self, slot: int, at: int, saved: list[int]) -> None:
        """llama-server's create_checkpoint, for a task that already saved those
        in saved: while the slot holds max_checkpoints - 1 or more, drop, oldest
        first, each earlier task's checkpoint within min_step of the one kept
        before it; then the oldest while the slot is full; then replace one at
        the same position."""
        held, last, k = self.checkpoints[slot], -1, 0
        while k < len(held) and len(held) + 1 >= self.max_checkpoints:
            if held[k] not in saved and last >= 0 and held[k] <= last + self.min_step:
                del held[k]
                continue
            last, k = held[k], k + 1
        while len(held) >= self.max_checkpoints:
            del held[0]
        self.checkpoints[slot] = [c for c in held if c != at] + [at]

    async def run(self) -> None:
        while True:
            for slot, task in list(self.tasks.items()):
                if task.cancelled:
                    self.held[slot] = task.ids[: task.processed]
                    del self.tasks[slot]
            seen = [self.tasks[s] for s in sorted(self.tasks)]
            if any(self.passes >= t.seen_at for t in seen):
                seen = [t for t in seen if self.passes >= t.seen_at]
            rows = [t for t in seen if t.generating]
            prompts = [t for t in seen if not t.generating]
            if not rows and not prompts:
                self.wake.clear()
                await self.wake.wait()
                continue
            room = self.n_batch - len(rows)
            pieces = []
            for task in prompts:
                left = len(task.ids) - task.processed
                stop = left - max((s for s in self.splits if s < left), default=0)
                count = min(stop, room)
                if count <= 0:
                    break
                pieces.append((task, count))
                room -= count
                if count < stop:
                    break
            duration_ms = self.step.pieces_ms(
                (len(t.ids), t.cached, t.processed - t.cached, count)
                for t, count in pieces
            )
            if rows:
                kv = sum(len(t.ids) - 1 + t.generated for t in rows)
                if pieces:
                    duration_ms += self.step.mixed_decode_ms(len(rows), kv)
                    duration_ms += self.step.mixed_attention_ms(
                        sum(c for _, c in pieces), kv
                    )
                else:
                    duration_ms += self.step.decode_step_ms(len(rows), kv)
            self.now_s += duration_ms / 1e3
            self.passes += 1
            for task in rows:
                task.emit()
            for task, count in pieces:
                task.processed += count
                if task.progress:
                    task.send_progress()
                if task.generating:
                    task.emit()
            for slot, task in list(self.tasks.items()):
                if task.generated == task.max_tokens:
                    self.held[slot] = list(task.ids)
                    saved: list[int] = []
                    for split in self.splits:
                        at = max(task.cached, len(task.ids) - split)
                        if 0 < at < len(task.ids):
                            self.save_checkpoint(slot, at, saved)
                            saved.append(at)
                    del self.tasks[slot]
            # Every stream reads its events before the clock moves on.
            for _ in range(1_000):
                if all(t.events.empty() or t.cancelled for t in self.streams):
                    break
                await asyncio.sleep(0)
            active = {id(t) for t in self.tasks.values()}
            self.streams = [
                t
                for t in self.streams
                if id(t) in active or not (t.events.empty() or t.cancelled)
            ]
