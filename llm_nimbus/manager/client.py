"""Local control and fenced lease connections for gateways using Nimbus."""

from __future__ import annotations

import fcntl
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager, suppress
from pathlib import Path
from typing import Any

import aiohttp
from yarl import URL

from llm_nimbus.server.leases import LeaseClient

from .contract import managed_id, runtime_dir


class ManagerClient:
    """Send complete snapshots over the local socket. No token is stored on the client."""

    def __init__(self, *, timeout: float = 3.0) -> None:
        self.socket = runtime_dir() / "manager.sock"
        self.timeout = timeout

    async def state(self) -> dict[str, Any]:
        """Read the current supervisor status, including its revision."""
        return await self._request("GET", "/v1/state")

    async def reconcile(
        self,
        document: dict[str, Any],
        *,
        force_id: str | None = None,
        force_pid: int | None = None,
        token: str | None = None,
    ) -> dict[str, Any]:
        """Apply one committed snapshot. Only the matching PID can be forced."""
        params = {"force_id": force_id} if force_id else {}
        if force_id and force_pid is not None:
            params["force_pid"] = str(force_pid)
        return await self._request(
            "PUT",
            "/v1/reconcile",
            params=params,
            json=document,
            headers={"X-HF-Token": token} if token else {},
        )

    async def _request(
        self, method: str, endpoint: str, **kwargs: Any
    ) -> dict[str, Any]:
        async with (
            aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=str(self.socket)),
                timeout=aiohttp.ClientTimeout(total=self.timeout),
            ) as session,
            session.request(
                method, "http://localhost" + endpoint, allow_redirects=False, **kwargs
            ) as response,
        ):
            if response.status != 200:
                # ClientResponseError.request_info can contain credentials.
                raise ManagerError(response.status)
            state = await response.json(content_type=None)
            if not isinstance(state, dict) or not isinstance(
                state.get("instances"), dict
            ):
                raise ValueError("Malformed control response")  # noqa: TRY004 - protocol error
            return state


class ManagerError(aiohttp.ClientError):
    """The manager rejected the request, without echoing its headers or body."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"Nimbus manager returned HTTP {status}")


class ManagedBypass(Exception):
    """The engine is draining or disabled. The gateway decides where to route."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@contextmanager
def _managed_gate(path: str, url: str) -> Iterator[str | None]:
    # A shared lock spans the pre-lease tokenizer gap as well as the stream.
    # A worker crash closes the descriptor, so draining never needs a timeout.
    if managed_id(path) is None:
        yield None
        return
    directory = Path(path).parent
    with ExitStack() as stack:
        try:
            gate = stack.enter_context((directory / "gate.lock").open("rb"))
            fcntl.flock(gate, fcntl.LOCK_SH | fcntl.LOCK_NB)
            with suppress(FileNotFoundError):
                reason = (directory / "bypass").read_text()
                if reason not in ("nimbus_draining", "nimbus_disabled"):
                    raise ValueError("Invalid Nimbus gate")
                raise ManagedBypass(reason)
            # Check the actual running generation, even on a worker whose
            # catalog snapshot has not caught up with an engine move.
            boot_id, engine = (directory / "binding").read_text().splitlines()
            if not boot_id or str(URL(url).origin()) != engine:
                raise aiohttp.ClientConnectionError(
                    "Nimbus managed engine_url mismatch"
                )
        except BlockingIOError as exc:
            raise ManagedBypass("nimbus_draining") from exc
        except (OSError, ValueError) as exc:
            raise aiohttp.ClientConnectionError(
                "Nimbus managed instance unavailable"
            ) from exc
        yield boot_id


@asynccontextmanager
async def lease_connection(
    path: str,
    engine_url: str,
    *,
    connect: Callable[[str], Awaitable[LeaseClient]] | None = None,
) -> AsyncIterator[LeaseClient]:
    """Hold the admission gate through completion, including tokenization.

    Use contract.lease_path(id) for a managed engine. External sockets keep
    the plain lease protocol. A supplied connection pool retains ownership of
    its connections. With no pool the SDK closes the connection on exit.
    """
    with _managed_gate(path, engine_url) as boot_id:
        if connect is None:
            async with LeaseClient(path) as client:
                _verify(client, boot_id)
                yield client
        else:
            client = await connect(path)
            _verify(client, boot_id)
            yield client


def _verify(client: LeaseClient, boot_id: str | None) -> None:
    if boot_id is not None and client.hello.boot_id != boot_id:
        raise aiohttp.ClientConnectionError("Nimbus managed process changed")
