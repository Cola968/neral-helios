"""CPU-only measured progress helpers for isolated training workers."""
from dataclasses import dataclass
import math


@dataclass
class SegmentProgress:
    start_step: int
    accumulation: int
    examples: int = 0
    tokens: int = 0
    last_step: int | None = None

    def __post_init__(self):
        if type(self.start_step) is not int or self.start_step < 0 or type(self.accumulation) is not int or self.accumulation < 1:
            raise ValueError("Invalid verified training boundary")
        self.last_step = self.start_step

    @property
    def committed_examples(self):
        return self.start_step * self.accumulation + self.examples

    def accept(self, step, examples, tokens):
        if (type(step) is not int or step != self.last_step + 1
                or type(examples) is not int or examples != (step-self.start_step)*self.accumulation
                or type(tokens) is not int or tokens <= self.tokens):
            raise ValueError("Invalid measured segment progress")
        delta = (examples-self.examples, tokens-self.tokens)
        self.examples, self.tokens, self.last_step = examples, tokens, step
        return delta


def estimate_remaining(step, total, start_step, active_seconds):
    if type(step) is not int or type(total) is not int or type(start_step) is not int or not 0 <= start_step <= step <= total or total < 1:
        return None
    if step == total:
        return 0.0
    if (step == start_step or type(active_seconds) not in (int, float)
            or not math.isfinite(active_seconds) or active_seconds <= 0):
        return None
    return active_seconds * (total-step)/(step-start_step)
