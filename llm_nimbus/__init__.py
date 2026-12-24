"""llm_nimbus: Nimbus's decisions, for a host that does its own I/O.

In front of one engine and one remote provider, it decides which requests the
engine serves and which go to the provider, and when, so that each request keeps
its TTFT and TPOT. Delivery runs the Router on its caller's clock and Nimbus on
an asyncio event loop; the profile, the Router's events and intents, the
policies, the scoring, and an engine modeled on a profile are the rest of its
public names. It imports only the standard library.
"""

from llm_nimbus.delivery import Delivered, Delivery, Summary
from llm_nimbus.driver import Lease, Nimbus
from llm_nimbus.engine_model import ModeledEngine
from llm_nimbus.policies import POLICIES, make_policy
from llm_nimbus.profile import SLO, Profile, Provider, StepModel
from llm_nimbus.router import (
    Arrival,
    CacheLost,
    Cancel,
    Completion,
    Dispatch,
    FirstToken,
    Mark,
    Policy,
    RequestState,
    Router,
    SetTimer,
    Snapshot,
    Step,
    Timer,
)
from llm_nimbus.scoring import slo_outcome

__version__ = "0.4.0"

__all__ = [
    "POLICIES",
    "SLO",
    "Arrival",
    "CacheLost",
    "Cancel",
    "Completion",
    "Delivered",
    "Delivery",
    "Dispatch",
    "FirstToken",
    "Lease",
    "Mark",
    "ModeledEngine",
    "Nimbus",
    "Policy",
    "Profile",
    "Provider",
    "RequestState",
    "Router",
    "SetTimer",
    "Snapshot",
    "Step",
    "StepModel",
    "Summary",
    "Timer",
    "make_policy",
    "slo_outcome",
]
