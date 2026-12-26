import json
import os
import signal
import socket
import subprocess as sp
import sys
import time
import urllib.request as req
from pathlib import Path

ROOT = Path.cwd()


def url(i):
    return f"http://127.0.0.1:{31623 + i * 100}"


def host(i, client=False):
    a = i * 48 + 40 * client
    b = a + (7 if client else 39)
    if os.getenv("PIN_NUMA") != "1":
        return []
    return [
        "numactl",
        f"--physcpubind={a}-{b},{a + 192}-{b + 192}",
        f"--membind={i // 2}",
    ]


def get(i, path, method="GET", timeout=6):
    with req.build_opener(req.ProxyHandler({})).open(
        req.Request(url(i) + path, method=method), timeout=timeout
    ) as r:
        return r.read()


def pid(i):
    return int(Path(f"live/{i}.pid").read_text())


def ours(i):
    try:
        p = pid(i)
        base = Path(f"/proc/{p}")
        return (
            base.joinpath("cwd").resolve() == ROOT
            and b"sglang.launch_server" in (base / "cmdline").read_bytes()
            and str(31623 + i * 100).encode() in (base / "cmdline").read_bytes()
            and p == os.getpgid(p)
        )
    except (FileNotFoundError, ProcessLookupError):
        return False


def ready(i):
    try:
        if not ours(i):
            return False
        inf = json.loads(get(i, "/server_info"))
        return (
            inf.get("model_path") == str(ROOT / "glm")
            and int(inf["port"]) == 31623 + i * 100
            and inf["enable_hierarchical_cache"] == bool(i % 2)
        )
    except (OSError, ValueError, KeyError):
        return False


def idle(i):
    assert not ours(i)
    r = (
        sp.check_output(
            [
                "nvidia-smi",
                "-i",
                f"{i * 2},{i * 2 + 1}",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    assert len(r) == 2 and all(
        int(x.split(",")[0]) <= 100 and int(x.split(",")[1]) == 0 for x in r
    ), r
    assert not sp.check_output(
        [
            "nvidia-smi",
            "-i",
            f"{i * 2},{i * 2 + 1}",
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ]
    ).strip()
    for port in (31623, 15557, 26571):
        with socket.socket() as s:
            s.bind(("127.0.0.1", port + i * 100))


def launch(i):
    idle(i)
    stamp = time.strftime("%m%d-%H%M%S")
    f = Path(f"live/{i}-{stamp}.log")
    with f.open("xb") as log:
        p = sp.Popen(
            host(i) + ["bash", "src/engine.sh", str(i)],
            stdin=sp.DEVNULL,
            stdout=log,
            stderr=sp.STDOUT,
            start_new_session=True,
        )
    Path(f"live/{i}.pid").write_text(str(p.pid))
    Path(f"live/{i}.log").unlink(missing_ok=True)
    Path(f"live/{i}.log").symlink_to(f.name)
    print("started", i, p.pid, stamp, flush=True)


def flush(i):
    assert ready(i), i
    for k in range(10):
        try:
            get(i, "/flush_cache", "POST", 30)
            return
        except Exception:
            if k == 9:
                raise
            time.sleep(3)


def stop(i):
    if ours(i):
        os.killpg(pid(i), signal.SIGTERM)


if __name__ == "__main__":
    os.umask(0o077)
    Path("live").mkdir(exist_ok=True)
    op = sys.argv[1]
    assert op in ("launch", "stop", "status")
    for arg in sys.argv[2:]:
        i = int(arg)
        assert i in range(4)
        if op == "status":
            print(i, ours(i), ready(i))
        elif op == "launch":
            launch(i)
        else:
            stop(i)
