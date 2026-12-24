# Running Nimbus in Docker

One image serves two roles. Use the same Unix host and monotonic clock for
lease clients and the admission server. The SGLang engine may be remote if
its HTTP and KV event endpoints are reachable. A lease socket cannot be
forwarded transparently across hosts.

Build a local image before the first release.

```sh
docker build -t nimbus-local .
image=nimbus-local
```

After a release, select the signed multi-platform digest from the **Sign and
publish Nimbus** job. Substitute the reviewed tag and digest.

```sh
image=ghcr.io/harvardmadsys/nimbus@$digest
gh attestation verify "oci://$image" --repo HarvardMadSys/Nimbus \
  --signer-workflow HarvardMadSys/Nimbus/.github/workflows/release.yml \
  --source-ref "refs/tags/$tag"
```

## Server

Use the existing server arguments, including the optional SGLang lease socket.
The HTTP endpoint retains its 409 offload response. Mount the socket directory
read-only in the gateway. Supply a calibrated profile and a reachable engine.

```sh
docker run --rm --init -p 127.0.0.1:8000:8000 \
  -v "$PWD/profile.json:/profile.json:ro" -v nimbus_run:/run/nimbus \
  "$image" server --listen 0.0.0.0:8000 --profile /profile.json \
  --engine sglang --engine-url "$ENGINE_URL" --lease-socket /run/nimbus/lease.sock
```

## Manager

Run one manager for a shared runtime directory. Each enabled instance starts
a server on demand. Keep the manager outside the gateway deployment lifecycle.

```sh
docker run -d --name nimbus-manager --init --restart unless-stopped \
  --health-cmd 'python -m llm_nimbus.manager.health' \
  -v nimbus_run:/run/nimbus -v nimbus_cache:/app/var/data/huggingface \
  "$image" manager --runtime-dir /run/nimbus
```

Use the same UID in trusted clients and the manager. A read-only mount
prevents file writes but still permits control socket requests. Keep this
volume private. For another path set `NIMBUS_RUNTIME_DIR` consistently.
The health check probes the control API, independent of child readiness.

Install `llm-nimbus[client]` in the gateway. For a non-container manager,
install `llm-nimbus[manager]` and start `python -m llm_nimbus.manager`.
The core package still has no required dependencies.

```python
from llm_nimbus.manager.client import ManagerClient, lease_connection
from llm_nimbus.manager.contract import lease_path


async def configure(profile_json, engine_url, revision):
    return await ManagerClient().reconcile(
        {
            "epoch": "0",
            "revision": revision,
            "instances": {
                "gpu": {
                    "engine_url": engine_url,
                    "base_profile_json": profile_json,
                    "enabled": True,
                }
            },
        }
    )
```

Give each enabled engine its own KV event publisher. An omitted
`kv_events_endpoint` uses the engine host on port 5557. For two engines on
one host, configure the second publisher and its instance to use another
port, for example `tcp://gpu-1:5558`. Use one canonical host name per
publisher. The manager cannot detect DNS aliases or separate tunnels to
the same publisher.

Before committing an edit, call `validate_update(candidate, previous=current)`
from `llm_nimbus.manager.contract`. Read existing snapshots with
`validate_document`. If a backup or older gateway supplies a collision, the
manager drains all instances sharing that publisher and reports
`kv_events_conflict` for each. Other engines continue to run. Correct the
endpoints or disable duplicates and reconcile a newer revision to resume.

Send a complete snapshot from one authoritative configuration store. A
higher epoch supersedes previous revisions after a restore. Repeated identical
revisions keep the running process. Read `await ManagerClient().state()` to
check readiness. Pass a private tokenizer token with `reconcile(..., token=...)`
when needed. Re-send after manager restart. Never include it in a snapshot.

Keep the entire acquire and stream inside
`async with lease_connection(lease_path("gpu"), engine_url) as client`.
The context holds the shared gate, checks bypass, origin and process boot ID,
and closes its connection on exit. Pass `connect=pool.get` for a caller-owned
async pool keyed by socket path. Handle `ManagedBypass` separately from
transport failures. External sockets outside the managed layout keep their
existing lease semantics.

The lock excludes another manager on the same volume. Admission ownership
is keyed by normalized engine host and port. Use a single address per physical
engine and stop any standalone scheduler before enabling it here. Separate
volumes, DNS aliases and unrelated standalone servers cannot be fenced by a
local lock. Keep old and new gateway workers on the same directory. To change
the manager image, disable admissions, wait for leases to drain and children
to stop, then replace the manager with the same volume. Roll back the same
way. The desired state survives replacement. In-memory queues and mirrors
survive gateway changes only.
