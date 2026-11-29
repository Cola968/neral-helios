"""NERAL Web Engine V5 – isolated experimental research pipeline.

CPU-only. No model weights. Not yet wired into the live chat path.
All public search traffic remains subject to the existing privacy and
benchmark-isolation gates.
"""

from .router import AdaptiveRouter
from .planner import QueryPlanner
from .orchestrator import ParallelSearchOrchestrator

__all__ = [
    "AdaptiveRouter",
    "QueryPlanner",
    "ParallelSearchOrchestrator",
]
