"""Bind the server's Unix socket and remove it on shutdown."""

from __future__ import annotations

import os
import signal
import socket
import stat
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path


@contextmanager
def _exit_on_sigterm() -> Iterator[None]:
    """Uvicorn re-raises SIGTERM after shutdown. Let the caller's finally run."""
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL
    ):
        yield
        return
    signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


@contextmanager
def bind_unix_socket(path: Path) -> Iterator[socket.socket]:
    """Bind only a free path and unlink only the socket we bound."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # On macOS bind() follows a dangling symlink and creates its target.
    if path.is_symlink():
        raise FileExistsError("socket path is a symbolic link")
    with _exit_on_sigterm(), socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(str(path))
        bound = path.lstat()
        try:
            yield sock
        finally:
            with suppress(FileNotFoundError):
                current = path.lstat()
                if stat.S_ISSOCK(current.st_mode) and os.path.samestat(bound, current):
                    path.unlink()
