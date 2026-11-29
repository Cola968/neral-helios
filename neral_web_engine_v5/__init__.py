"""NERAL Web Engine V5 – isolated experimental research pipeline.

CPU-only. No model weights. Not yet wired into the live chat path.
All public search traffic remains subject to the existing privacy and
benchmark-isolation gates.
"""

from .engine import WebEngineV5
from .planner import QueryPlanner
from .router import AdaptiveRouter

__all__ = [
    "WebEngineV5",
    "AdaptiveRouter",
    "QueryPlanner",
]
