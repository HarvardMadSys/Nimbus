"""Launch a fresh replay on dedicated, already warmed SGLang workers."""

import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import time

from lanes import ROOT, flush, host, ready

LANES = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 1, "F": 3}


def run(args):
    if (
        not args.tag.isalnum()
        or not args.arms
        or not (set(args.arms) <= set("ABCD") or set(args.arms) <= set("EF"))
        or len(set(args.arms)) != len(args.arms)
    ):
        raise ValueError(
            "Use a fresh alphanumeric tag and distinct arms from ABCD or EF"
        )
    dest = ROOT / "runs" / args.tag
    dest.mkdir()
    processes = {}
    try:
        for arm in args.arms:
            i = LANES[arm]
            if not ready(i):
                raise RuntimeError(f"Lane {i} not ready or owned by another process")
            flush(i)
            d = dest / arm
            d.mkdir()
            if arm in "CDEF":
                shutil.copyfile(
                    ROOT / ("profile-C.json" if arm == "C" else "profile-D.json"),
                    d / "profile.json",
                )
            if arm in "EF":
                package = ROOT / "overlay" / arm / "llm_nimbus"
                if not package.is_dir():
                    raise FileNotFoundError("Run src/prepare.py first")
                (d / "llm_nimbus").symlink_to(package, target_is_directory=True)
                (d / "log-tiers").touch()
            env = dict(
                os.environ,
                LANE=str(i),
                MANAGED=str(int(arm in "CDEF")),
                PYTHONPATH=str(ROOT / "hi/apps/backend"),
                HF_HUB_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                RAYON_NUM_THREADS="4",
                CUDA_VISIBLE_DEVICES=f"{2 * i},{2 * i + 1}",
                NO_PROXY="127.0.0.1,localhost",
                no_proxy="127.0.0.1,localhost",
            )
            cmd = host(i, True) + [
                "hi/.venv/bin/python",
                "-u",
                "src/replay.py",
                str(d),
                args.mode,
            ]
            with (d / "run.log").open("xb") as log:
                processes[d] = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        start = time.monotonic()
        while not all((d / "ready").exists() for d in processes):
            if time.monotonic() - start > 360 or any(
                p.poll() is not None for p in processes.values()
            ):
                raise RuntimeError(f"Reader setup failed. See {dest}")
            time.sleep(1)
        for arm in args.arms:
            flush(LANES[arm])
        go = str(time.monotonic() + 5)
        for d in processes:
            (d / "go").write_text(go)
        while any(p.poll() is None for p in processes.values()):
            if time.monotonic() - start > 18000:
                raise TimeoutError("Five-hour run limit")
            time.sleep(2)
        if any(p.returncode for p in processes.values()):
            raise RuntimeError(f"Replay failed. See {dest}")
        (dest / "complete").touch()
    finally:
        for child in processes.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("arms")
    parser.add_argument("mode", choices=["sample", "formal"])
    (ROOT / "runs").mkdir(exist_ok=True)
    with (ROOT / "runs/.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(parser.parse_args())
