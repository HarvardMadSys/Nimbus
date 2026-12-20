"""Scheduling policies for a local engine and a remote provider."""

from __future__ import annotations

import math

from llm_nimbus.planning import DECODE, Planner, requests
from llm_nimbus.profile import Profile
from llm_nimbus.router import (
    Action,
    Arrival,
    Cancel,
    Completion,
    Dispatch,
    Event,
    FirstToken,
    Mark,
    Policy,
    RequestState,
    Snapshot,
    Step,
    Timer,
)


def _fits(request: RequestState, profile: Profile, snapshot: Snapshot) -> bool:
    """Whether the request fits on an otherwise idle engine."""
    tokens = request.prompt_tokens + request.allowance
    return tokens <= profile.context_tokens and tokens <= snapshot.kv_capacity


class Lazy(Policy):
    """Queue requests in arrival order and offload those still waiting at their
    cutoff. Release a new batch once every request in the previous batch has
    its first token. A released request stays local however late its
    first token comes, so the engine never runs a prompt for nothing. A request
    whose cutoff has passed when it arrives, since the remote route cannot meet its
    deadline either, goes remote at once unless the engine takes it then."""

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        actions: list[Action] = []
        held = sorted(snapshot.waiting, key=lambda r: r.arrival_ms)
        gone = None
        if isinstance(event, Arrival):
            request = next(r for r in held if r.request_id == event.request_id)
            if not _fits(request, self.profile, snapshot):
                gone = request.request_id
        elif isinstance(event, Timer) and event.kind == "cutoff":
            if any(r.request_id == event.request_id for r in held):
                gone = event.request_id
        if gone is not None:
            actions.append(Dispatch((gone,), "remote"))
            held = [r for r in held if r.request_id != gone]
        if not snapshot.in_flight:
            batch = self.batch(held, snapshot)
            if batch:
                actions.append(Dispatch(batch, "local"))
        return actions

    def batch(self, held: list[RequestState], snapshot: Snapshot) -> tuple[str, ...]:
        """The head of the queue that the engine's next pass takes: requests in
        arrival order up to the first whose reservation does not fit memory or that
        the running cap leaves no room for, as many as the pass has room for in
        prompt pieces (Profile.pass_pieces), less a token for each resident on an
        engine that mixes, or the head alone on an idle engine whose pass cannot
        split it."""
        cap = self.profile.max_running_requests
        reserved = snapshot.kv_reserved
        fitting: list[RequestState] = []
        for request in held:
            reserved += request.kv_reserved
            running = len(snapshot.residents) + len(fitting) + 1
            if reserved > snapshot.kv_capacity or (cap is not None and running > cap):
                break
            fitting.append(request)
        size = self.profile.chunk_size_tokens
        if not fitting or not size:
            return tuple(r.request_id for r in fitting)
        room = size - (len(snapshot.residents) if self.profile.mixes else 0)
        pieces = self.profile.pass_pieces(
            [
                (max(1, r.prompt_tokens - r.cached_tokens), 0, r.cached_tokens)
                for r in fitting
            ],
            room,
        )
        taken = len(pieces) or (0 if snapshot.residents else 1)
        return tuple(r.request_id for r in fitting[:taken])


class Eager(Policy):
    """Dispatch at arrival. If the engine can start the request at its next
    boundary, send it there. Otherwise send it to the provider immediately.
    Neither route is revisited."""

    def startable(self, request: RequestState, snapshot: Snapshot) -> bool:
        """Whether the engine could start the request at its next boundary: its
        reservation and a place under the running cap are free beside every
        request running or sent, and no request sent lacks its first token, or
        the prompt work of those that do, whole, since the router cannot see a
        prefill's progress, and its own fit one chunk."""
        cap = self.profile.max_running_requests
        running = len(snapshot.residents) + len(snapshot.in_flight) + 1
        if snapshot.kv_reserved + request.kv_reserved > snapshot.kv_capacity or (
            cap is not None and running > cap
        ):
            return False
        chunk = self.profile.chunk_size_tokens
        if not snapshot.in_flight or chunk is None:
            return True
        work = sum(r.prompt_tokens - r.cached_tokens for r in snapshot.in_flight)
        return work + request.prompt_tokens - request.cached_tokens <= chunk

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        if not isinstance(event, Arrival):
            return []
        request = next(w for w in snapshot.waiting if w.request_id == event.request_id)
        local = _fits(request, self.profile, snapshot) and self.startable(
            request, snapshot
        )
        return [Dispatch((request.request_id,), "local" if local else "remote")]


def batch_end(snapshot: Snapshot) -> int:
    """The decode count when the latest local batch's last first token came, even
    to a member that completed with it, or the count now before any batch has
    ended."""
    if snapshot.batch_end_decodes is None:
        return snapshot.decodes
    return snapshot.batch_end_decodes


class CertifiedCommit(Policy):
    """Keep a request local past its cutoff only with a certificate for every
    commitment, a plan that prefills each by its deadline while residents keep
    their pace targets, and execute the plan as dispatches."""

    def __init__(self, profile: Profile) -> None:
        super().__init__(profile)
        self.planner = Planner(profile)
        self.committed: set[str] = set()
        self.plan: list = []
        # The decode count where the plan's next step starts, None until the first
        # tokens of the prefill it follows, plan_after, have come.
        self.plan_start: int | None = 0
        self.plan_after: tuple[str, ...] = ()
        # The tokens the plan counts on each resident having once the prefill it
        # follows ends, which a mixed engine's passes give them.
        self.plan_counts: dict[str, int] = {}

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        table = requests(snapshot)
        waiting = {w.request_id: w for w in snapshot.waiting}
        actions: list[Action] = []
        if isinstance(event, Arrival):
            request = waiting[event.request_id]
            actions.extend(self.release(request, snapshot, table))
        elif isinstance(event, Timer):
            request = waiting.get(event.request_id)
            if request is None:
                return actions
            actions.extend(self.on_timer(event.kind, request, snapshot, table))
        elif isinstance(event, Cancel):
            self.committed.discard(event.request_id)
        # Decisions wait for a boundary while residents decode, an idle GPU being
        # its own, and nothing more goes local while a batch prefills: the engine
        # would fit a new prompt into its last chunk and delay its first tokens.
        boundary = isinstance(event, (Step, Cancel)) or (
            isinstance(event, (FirstToken, Completion)) and event.route == "local"
        )
        if snapshot.in_flight or (snapshot.residents and not boundary):
            return actions
        acted = {a.request_ids[0] for a in actions if isinstance(a, Dispatch)}
        actions.extend(self.decide(snapshot, table, acted))
        return actions

    def release(self, request: RequestState, snapshot: Snapshot, table) -> list[Action]:
        # Decline immediately if even an idle GPU would miss the deadline.
        if not self.planner.admissible(
            table, [request.request_id], snapshot.now_ms, {}, {}
        ):
            return [Dispatch((request.request_id,), "remote")]
        # Without a remote route at all, a provider streaming slower than the TPOT
        # or a host that has none, commit at arrival if certified.
        if math.isinf(request.cutoff_ms) and self.try_commit(
            request.request_id, snapshot, table
        ):
            return [Mark(request.request_id)]
        return []

    def on_timer(self, kind, request, snapshot, table) -> list[Action]:
        if request.request_id in self.committed:
            return []
        if kind == "cutoff" or (
            kind == "latest_local" and math.isinf(request.cutoff_ms)
        ):
            if self.try_commit(request.request_id, snapshot, table):
                return [Mark(request.request_id)]
            return [Dispatch((request.request_id,), "remote")]
        return []

    def queue(self, snapshot: Snapshot, acted: set[str]) -> list[RequestState]:
        return sorted(
            (w for w in snapshot.waiting if w.request_id not in acted),
            key=lambda w: (w.arrival_ms, w.request_id),
        )

    def try_commit(self, request_id: str, snapshot, table) -> bool:
        start_ms, residents = self.planner.planning_state(snapshot)
        plan = self.planner.certify(
            table, start_ms, residents, [*self.committed, request_id]
        )
        if plan is None:
            return False
        self.committed.add(request_id)
        self.store_plan(plan, snapshot)
        return True

    def store_plan(
        self,
        plan: list,
        snapshot: Snapshot,
        after: tuple[str, ...] = (),
        decodes: int = 0,
    ) -> None:
        """Keep a plan and the decode count its steps start at. A plan that follows
        a prefill, of the batch dispatched with it or of the one in flight, starts
        once that batch's first tokens have come, so decodes the engine finishes
        before starting the prefill do not count; one made during a decode starts
        after that decode; any other starts now. A plan that follows the batch
        dispatched with it counts on its passes giving each resident decodes
        tokens, and one made while a batch prefills on those the Router predicts."""
        self.plan = plan
        self.plan_after = after or snapshot.in_flight_ids
        if after:
            self.plan_counts = {
                r.request_id: r.generated + decodes for r in snapshot.residents
            }
        else:
            self.plan_counts = dict(snapshot.block_end_counts)
        if self.plan_after:
            self.plan_start = None
        else:
            self.plan_start = snapshot.decodes + int(self.planner.decoding(snapshot))

    def catch_up(self, snapshot: Snapshot) -> None:
        """Once the prefill the plan follows has ended, owe the plan one decode for
        each pass it took fewer than the plan counted on. A resident that ends
        can let the prompts finish in fewer passes, leaving the others short of
        their planned tokens; each such decode ends by the skipped pass's bound
        (Profile.block), so the plan holds after them. Tokens count as of the
        batch's end, since sync_plan crosses off the decodes that ran after it."""
        if not self.plan_counts or snapshot.in_flight:
            return
        since = snapshot.decodes - batch_end(snapshot)
        deficit = max(
            (
                self.plan_counts[r.request_id] - (r.generated - since)
                for r in snapshot.residents
                if r.request_id in self.plan_counts
            ),
            default=0,
        )
        self.plan = [DECODE] * max(0, deficit) + self.plan
        self.plan_counts = {}

    def sync_plan(self, snapshot: Snapshot) -> None:
        """Cross off the plan's leading decodes as the engine's decode count passes
        them, counting from the end of the prefill the plan follows (batch_end)."""
        if self.plan_start is None:
            if snapshot.in_flight:
                return
            self.plan_start = batch_end(snapshot)
        while (
            self.plan and self.plan[0] is DECODE and snapshot.decodes > self.plan_start
        ):
            self.plan = self.plan[1:]
            self.plan_start += 1

    def certify_after(self, end_ms, residents, batch, table) -> list | None:
        return self.planner.certify(
            table, end_ms, residents, [i for i in self.committed if i not in batch]
        )

    def choose_action(
        self, snapshot, table, acted
    ) -> tuple[tuple[str, ...], list, int]:
        """The stored plan's next batch, grown by queued requests while a certificate
        for the remaining commitments still exists after the larger batch, with
        the plan after it and the tokens that plan counts on each resident having
        gained by the batch's end: one for each decode step the engine has ahead,
        and on a mixed engine one for each of the batch's passes.

        A batch sent now starts behind the decode steps the engine has ahead of
        the router (Planner.ahead), so the plan's next batch goes out once no more
        of its decodes come before it than those steps take the engine past the
        plan's start; those decodes are the steps the engine runs before it."""
        self.catch_up(snapshot)
        self.sync_plan(snapshot)
        start_ms, residents = self.planner.dispatch_state(snapshot)
        ahead = self.planner.ahead(snapshot)
        waiting_ids = {w.request_id for w in snapshot.waiting} - acted
        plan = self.plan
        while plan and plan[0] is DECODE and not residents:
            plan = plan[1:]
        reach = snapshot.decodes + ahead - self.plan_start
        first = next((n for n, step in enumerate(plan) if step is not DECODE), None)
        if first is not None and first <= reach:
            head, certificate = plan[first], plan[first + 1 :]
        else:
            head, certificate = DECODE, plan[1:]
        batch = [] if head is DECODE else [i for i in head.members if i in waiting_ids]
        decodes = 0 if head is DECODE else head.decodes
        prefixes = {i: k for i, k, _ in residents}
        firsts = {i: f for i, k, f in residents}
        for candidate in self.queue(snapshot, acted):
            if candidate.request_id in batch:
                continue
            trial = [*batch, candidate.request_id]
            if not self.planner.admissible(
                table, trial, start_ms, prefixes, firsts, planned=bool(ahead)
            ):
                continue
            block = self.planner.prefill_block(
                table, start_ms, residents, trial, planned=bool(ahead)
            )
            trial_plan = self.certify_after(block.end_ms, block.residents, trial, table)
            if trial_plan is not None:
                batch, certificate, decodes = trial, trial_plan, block.decodes
        return tuple(batch), certificate, ahead + decodes

    def decide(self, snapshot, table, acted) -> list[Action]:
        batch, plan, decodes = self.choose_action(snapshot, table, acted)
        if not batch:
            return []
        self.committed.difference_update(batch)
        self.store_plan(plan, snapshot, after=batch, decodes=decodes)
        return [Dispatch(batch, "local")]


POLICIES: dict[str, type[Policy]] = {
    "eager": Eager,
    "lazy": Lazy,
    "certified_commit": CertifiedCommit,
}


def make_policy(name: str, profile: Profile) -> Policy:
    try:
        return POLICIES[name](profile)
    except KeyError:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(POLICIES)}") from None
