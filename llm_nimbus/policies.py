"""The policies, behind one interface: an event and a snapshot in, actions out.

The SLO-aware policies, greedy and certified commitment, check SLOs before keeping
a request local; the baselines are a few lines each.
"""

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


class AllRemote(Policy):
    """Every request to the provider at arrival."""

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        if isinstance(event, Arrival):
            return [Dispatch((event.request_id,), "remote")]
        return []


class Fcfs(Policy):
    """The engine alone: dispatch at arrival and let its scheduler order the queue,
    with prefill priority on an engine that prefills first and mixed batches on one
    that mixes. A request whose reservation cannot fit the engine's memory or the
    context at all goes remote at arrival."""

    def fits(self, request: RequestState, snapshot: Snapshot) -> bool:
        return (
            request.prompt_tokens + request.allowance <= self.profile.context_tokens
            and request.prompt_tokens + request.allowance <= snapshot.kv_capacity
        )

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        if not isinstance(event, Arrival):
            return []
        request = next(w for w in snapshot.waiting if w.request_id == event.request_id)
        route = "local" if self.fits(request, snapshot) else "remote"
        return [Dispatch((request.request_id,), route)]


class FcfsCutoff(Fcfs):
    """FCFS behind a router that holds requests and sends one it still holds at its
    cutoff to the provider. It releases them to the engine one batch at a time, in
    arrival order: once every request it released has its first token, as many as
    the engine's next pass takes. A released request stays local however late its
    first token comes, so the engine never runs a prompt for nothing. A request
    whose cutoff has passed when it arrives, since the remote route cannot meet its
    deadline either, goes remote at once unless the engine takes it then."""

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        actions: list[Action] = []
        held = sorted(snapshot.waiting, key=lambda r: r.arrival_ms)
        gone = None
        if isinstance(event, Arrival):
            request = next(r for r in held if r.request_id == event.request_id)
            if not self.fits(request, snapshot):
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


class FcfsSpillover(Fcfs):
    """FCFS behind spillover: an arrival goes to the engine only if the engine could
    start it at its next boundary, and to the provider at once otherwise. Neither
    route is revisited, so no request waits for the engine to free up."""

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
        local = self.fits(request, snapshot) and self.startable(request, snapshot)
        return [Dispatch((request.request_id,), "local" if local else "remote")]


# SLO-aware policies -------------------------------------------------------------------


def batch_end(snapshot: Snapshot) -> int:
    """The decode count when the latest local batch's last first token came, even
    to a member that completed with it, or the count now before any batch has
    ended."""
    if snapshot.batch_end_decodes is None:
        return snapshot.decodes
    return snapshot.batch_end_decodes


class SloAware(Policy):
    """Shared event flow: release arrivals, answer timers, decide at every boundary."""

    def __init__(self, profile: Profile) -> None:
        super().__init__(profile)
        self.planner = Planner(profile)

    def on_event(self, event: Event, snapshot: Snapshot) -> list[Action]:
        table = requests(snapshot)
        waiting = {w.request_id: w for w in snapshot.waiting}
        actions: list[Action] = []
        acted: set[str] = set()
        if isinstance(event, Arrival):
            request = waiting[event.request_id]
            actions.extend(self.release(request, snapshot, table))
        elif isinstance(event, Timer):
            request = waiting.get(event.request_id)
            if request is None:
                return actions
            actions.extend(self.on_timer(event.kind, request, snapshot, table))
        elif isinstance(event, Cancel):
            self.forget(event.request_id)
        acted.update(a.request_ids[0] for a in actions if isinstance(a, Dispatch))
        # Decisions wait for a boundary while residents decode, an idle GPU being
        # its own, and nothing more goes local while a batch prefills: the engine
        # would fit a new prompt into its last chunk and delay its first tokens.
        boundary = isinstance(event, (Step, Cancel)) or (
            isinstance(event, (FirstToken, Completion)) and event.route == "local"
        )
        if snapshot.in_flight or (snapshot.residents and not boundary):
            return actions
        actions.extend(self.decide(snapshot, table, acted))
        return actions

    def release(self, request: RequestState, snapshot: Snapshot, table) -> list[Action]:
        """An arrival no dedicated prefill on an idle GPU can serve on time goes
        remote now; the rest wait for a boundary or a timer."""
        if not self.planner.admissible(
            table, [request.request_id], snapshot.now_ms, {}, {}
        ):
            return [Dispatch((request.request_id,), "remote")]
        return []

    def on_timer(
        self, kind, request: RequestState, snapshot: Snapshot, table
    ) -> list[Action]:
        raise NotImplementedError

    def forget(self, request_id: str) -> None:
        """A request left before it was served; drop what the policy held on it."""

    def decide(self, snapshot: Snapshot, table, acted: set[str]) -> list[Action]:
        raise NotImplementedError

    def queue(self, snapshot: Snapshot, acted: set[str]) -> list[RequestState]:
        return sorted(
            (w for w in snapshot.waiting if w.request_id not in acted),
            key=lambda w: (w.arrival_ms, w.request_id),
        )


class Greedy(SloAware):
    """Greedy: admit the FCFS prefix the checks allow at each boundary, and give up
    at the cutoff."""

    def on_timer(self, kind, request, snapshot, table) -> list[Action]:
        if kind == "cutoff" or (
            kind == "latest_local" and math.isinf(request.cutoff_ms)
        ):
            return [Dispatch((request.request_id,), "remote")]
        return []

    def decide(self, snapshot, table, acted) -> list[Action]:
        start_ms, residents = self.planner.dispatch_state(snapshot)
        # Residents may end in the steps the engine runs before the batch.
        planned = bool(self.planner.ahead(snapshot))
        prefixes = {i: k for i, k, _ in residents}
        firsts = {i: f for i, k, f in residents}
        batch: list[str] = []
        for candidate in self.queue(snapshot, acted):
            if self.planner.admissible(
                table,
                [*batch, candidate.request_id],
                start_ms,
                prefixes,
                firsts,
                planned=planned,
            ):
                batch.append(candidate.request_id)
        return [Dispatch(tuple(batch), "local")] if batch else []


class CertifiedCommit(SloAware):
    """Keep a request local past its cutoff only with a certificate for every
    commitment, a plan that prefills each by its deadline while residents keep
    their pace targets, and execute the plan as dispatches."""

    def __init__(self, profile: Profile) -> None:
        super().__init__(profile)
        self.committed: set[str] = set()
        self.plan: list = []
        # The decode count where the plan's next step starts, None until the first
        # tokens of the prefill it follows, plan_after, have come.
        self.plan_start: int | None = 0
        self.plan_after: tuple[str, ...] = ()
        # The tokens the plan counts on each resident having once the prefill it
        # follows ends, which a mixed engine's passes give them.
        self.plan_counts: dict[str, int] = {}

    def release(self, request, snapshot, table) -> list[Action]:
        actions = super().release(request, snapshot, table)
        # Without a remote route at all, a provider streaming slower than the TPOT
        # or a host that has none, commit at arrival if certified.
        if (
            not actions
            and math.isinf(request.cutoff_ms)
            and self.try_commit(request.request_id, snapshot, table)
        ):
            actions.append(Mark(request.request_id))
        return actions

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

    def forget(self, request_id: str) -> None:
        self.committed.discard(request_id)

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
    "all_remote": AllRemote,
    "fcfs": Fcfs,
    "fcfs_cutoff": FcfsCutoff,
    "fcfs_spillover": FcfsSpillover,
    "greedy": Greedy,
    "certified_commit": CertifiedCommit,
}


def make_policy(name: str, profile: Profile) -> Policy:
    try:
        return POLICIES[name](profile)
    except KeyError:
        raise KeyError(f"unknown policy {name!r}; known: {sorted(POLICIES)}") from None
