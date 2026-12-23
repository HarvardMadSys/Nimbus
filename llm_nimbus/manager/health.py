"""Check the manager control socket without loading the server or a tokenizer."""

import http.client
import os
import socket
from pathlib import Path


def main() -> None:
    directory = Path(os.environ.get("NIMBUS_RUNTIME_DIR") or "/run/nimbus")
    connection = http.client.HTTPConnection("localhost")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(3)
        sock.connect(str(directory / "manager.sock"))
        connection.sock = sock
        connection.request("GET", "/v1/state")
        with connection.getresponse() as response:
            if response.status != 200:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
