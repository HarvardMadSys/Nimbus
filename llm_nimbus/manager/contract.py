"""Configuration shared by the gateway and the database-free Nimbus manager."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import msgspec
from yarl import URL

from llm_nimbus import POLICIES, Profile

_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,31}")
_SPEC_KEYS = {
    "engine_url",
    "base_profile_json",
    "policy",
    "kv_events_endpoint",
    "enabled",
    "slo_override",
    "label",
    "restart_generation",
}


def runtime_dir() -> Path:
    """Return the shared directory on this host, including in gateway workers."""
    return Path(os.environ.get("NIMBUS_RUNTIME_DIR") or "/run/nimbus")


def lease_path(instance_id: str) -> str:
    """Return the only supported lease socket for a managed instance."""
    if not isinstance(instance_id, str) or not _ID.fullmatch(instance_id):
        raise ValueError(
            "Invalid Nimbus instance ID (use 1-32 letters, digits, - or _)"
        )
    return str(runtime_dir() / instance_id / "lease.sock")


def managed_id(path: str | None) -> str | None:
    """Recognize the managed layout while preserving external sockets."""
    if isinstance(path, str) and path.endswith("/lease.sock"):
        sock = Path(os.path.normpath(path))
        root = runtime_dir()
        if sock.parent == root:
            return None  # legacy external <root>/lease.sock
        # Canonical managed paths need no filesystem lookup. Recognize
        # /var/run -> /run aliases so the catalog can reject them too.
        parent = sock.parent.parent
        if _ID.fullmatch(sock.parent.name) and (
            parent == root or parent.resolve() == root.resolve()
        ):
            return sock.parent.name
    return None


def _endpoint(value: Any, schemes: tuple[str, ...]) -> URL:
    if not isinstance(value, str) or any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError("Invalid Nimbus endpoint")
    parts = urlsplit(value)
    if (
        parts.scheme not in schemes
        or not parts.hostname
        or parts.username is not None
        or any(c in value for c in ("?", "#", "\\", "%"))
        or parts.port == 0
        or parts.netloc.endswith(":")
        or any(c in parts.netloc for c in (";", "*", ","))
        or ".." in parts.path
    ):
        raise ValueError(
            "Nimbus requires an endpoint without credentials or query parameters"
        )
    return URL(value)


def normalize_engine_url(value: str) -> str:
    """Derive the SGLang origin used for admission and the gateway's /v1 route."""
    url = _endpoint(value, ("http", "https"))
    if url.path.rstrip("/") not in ("", "/v1"):
        raise ValueError("Expected the HTTP(S) engine origin, optionally ending in /v1")
    return str(url.origin())


def _tokenizer_allowed(name: str) -> bool:
    # Transformers also accepts arbitrary local directories. Only opt in
    # under a deployment-provided root, never via the control API.
    if re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", name, re.ASCII) and ".." not in name:
        return all(part != "." for part in name.split("/"))
    root = os.getenv("NIMBUS_TOKENIZER_ROOT")
    return bool(
        root
        and Path(name).is_absolute()
        and Path(name).resolve().is_relative_to(Path(root).resolve())
    )


def effective_profile(spec: dict) -> Profile:
    """Validate Nimbus' calibrated profile, overlaying only the supplied SLO fields."""
    raw = spec.get("base_profile_json")
    changes = spec.get("slo_override")
    if not isinstance(raw, str) or not raw or len(raw) > 1_000_000:
        raise ValueError("Expected calibrated Nimbus profile JSON (up to 1 MB)")
    if changes is not None and not isinstance(changes, dict):
        raise ValueError("Expected an object for slo_override")
    try:
        profile = Profile.from_json(raw)
        if changes:
            profile = replace(profile, slo=replace(profile.slo, **changes))
        # The SDK reads untyped JSON. Check nested dataclass types and reject
        # non-finite values before the desired state can reach storage.
        profile = msgspec.json.decode(profile.to_json(), type=Profile)
    except (
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        AttributeError,
        RecursionError,
    ) as exc:
        raise ValueError("Invalid Nimbus profile or SLO override") from exc
    if not _tokenizer_allowed(profile.name):
        raise ValueError(
            "Expected a Hugging Face model ID or an allowed tokenizer directory"
        )
    sizes = (
        profile.kv_capacity_tokens,
        profile.context_tokens,
        profile.model_context_tokens,
        profile.page_size,
        profile.chunk_size_tokens,
        profile.max_running_requests,
        profile.min_chunk_tokens,
    )
    if any(n is not None and n <= 0 for n in sizes):
        raise ValueError("Nimbus profile capacities and chunk sizes must be positive")
    slo = profile.slo
    if (
        slo.ttft_fixed_ms < 0
        or slo.ttft_per_token_ms < 0
        or slo.ttft_threshold_tokens < 0
        or not (slo.ttft_fixed_ms or slo.ttft_per_token_ms)
        or slo.tpot_ms <= 0
        or slo.output_allowance_tokens <= 0
    ):
        raise ValueError("Invalid TTFT budget, TPOT or output allowance")
    return profile


def _counter(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a non-negative integer generation")
    return value


def validate_instance(instance_id: str, spec: dict) -> dict:
    """Reject unknown fields, unsafe addresses and invalid launch parameters."""
    return _instance(instance_id, spec)[0]


def _instance(instance_id: str, spec: dict) -> tuple[dict, Profile]:
    lease_path(instance_id)
    if not isinstance(spec, dict) or spec.keys() - _SPEC_KEYS:
        raise ValueError("Unknown Nimbus instance fields")
    label = spec.get("label", "")
    enabled = spec.get("enabled", False)
    policy = spec.get("policy", "certified_commit")
    if not isinstance(label, str) or len(label) > 200 or type(enabled) is not bool:
        raise ValueError("Invalid Nimbus instance label or enabled flag")
    if not isinstance(policy, str) or policy not in POLICIES:
        raise ValueError("Unknown Nimbus policy")
    kv = spec.get("kv_events_endpoint")
    if kv is not None:
        endpoint = _endpoint(kv, ("tcp",))
        if not endpoint.port or endpoint.raw_path != "/" or ";" in kv or "*" in kv:
            raise ValueError("Expected a TCP KV events endpoint with host and port")
        kv = str(endpoint).rstrip("/")
    engine = normalize_engine_url(spec.get("engine_url"))
    normalized = dict(
        spec,
        label=label.strip(),
        enabled=enabled,
        engine_url=engine,
        policy=policy,
        kv_events_endpoint=kv,
        slo_override=spec.get("slo_override"),
        restart_generation=_counter(spec.get("restart_generation", 0)),
    )
    return normalized, effective_profile(normalized)


@dataclass(frozen=True, slots=True)
class Launch:
    """The fields that require replacing a running server when they change."""

    engine: str
    address: tuple[str, int]
    policy: str
    kv: str
    profile: Profile
    generation: int

    @property
    def kv_address(self) -> tuple[str, int]:
        """The actual publisher, including the default port and any tunnel override."""
        url = URL(self.kv)
        host = url.raw_host
        # SGLang's subscriber substitutes the engine host for a wildcard.
        if host in ("0.0.0.0", "::"):
            host = URL(self.engine).raw_host
        assert host and url.port
        return host.rstrip("."), url.port


def kv_conflicts(launches: dict[str, Launch]) -> dict[tuple[str, int], set[str]]:
    """Group enabled instances that would consume the same event stream."""
    publishers = defaultdict(set)
    for key, launch in launches.items():
        publishers[launch.kv_address].add(key)
    return {address: keys for address, keys in publishers.items() if len(keys) > 1}


def validate_document(doc: dict) -> dict:
    """Read a stored snapshot, including older ones with shared KV publishers."""
    return parse_document(doc)[0]


def validate_update(doc: dict, *, previous: dict | None = None) -> dict:
    """Reject new conflicts before saving. Allow old ones to be repaired in stages."""
    snapshot, launches = parse_document(doc)
    conflicts = kv_conflicts(launches)
    if conflicts:
        old = kv_conflicts(parse_document(previous)[1]) if previous is not None else {}
        for address, keys in conflicts.items():
            if not keys <= old.get(address, set()):
                raise ValueError(
                    "Duplicate Nimbus KV events endpoint. Set a distinct tcp://host:port "
                    "for each enabled engine. An empty endpoint uses the engine host on port 5557."
                )
    return snapshot


def parse_document(doc: dict) -> tuple[dict, dict[str, Launch]]:
    """Keep the normalized snapshot separate from the derived server arguments."""
    if not isinstance(doc, dict) or set(doc) != {"epoch", "revision", "instances"}:
        raise ValueError("Expected a complete Nimbus configuration")
    epoch = doc["epoch"]
    if not isinstance(epoch, str) or not re.fullmatch(r"0|[1-9][0-9]{0,29}", epoch):
        raise ValueError("Invalid Nimbus epoch")
    if not isinstance(doc["instances"], dict):
        raise ValueError("Expected an instance map")  # noqa: TRY004 - invalid wire value
    instances = {}
    launches = {}
    addresses = set()
    for key, value in doc["instances"].items():
        spec, profile = _instance(key, value)
        url = URL(spec["engine_url"])
        address = (url.host, url.port)
        if address in addresses:
            raise ValueError("Duplicate Nimbus engine host and port")
        addresses.add(address)
        instances[key] = spec
        if spec["enabled"]:
            # Never let /server_info choose a new host or a local IPC socket.
            kv = spec["kv_events_endpoint"] or str(
                url.with_scheme("tcp").with_port(5557)
            )
            launches[key] = Launch(
                spec["engine_url"],
                address,
                spec["policy"],
                kv,
                profile,
                spec["restart_generation"],
            )
    revision = _counter(doc["revision"])
    result = {"epoch": epoch, "revision": revision, "instances": instances}
    if len(json.dumps(result, allow_nan=False)) >= 16 * 1024 * 1024:
        raise ValueError("Nimbus instance configuration exceeds 16 MB")
    return result, launches
