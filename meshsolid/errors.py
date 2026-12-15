"""Named failures the engine reports instead of a traceback."""
from __future__ import annotations


class BuilderFailed(Exception):
    """The builder could not place a feature. Exit 4. Not a crash."""

    def __init__(self, message, stage, builder, features, recogniser=None):
        super().__init__(message)
        self.stage = stage
        self.builder = builder
        self.features = list(features)
        self.recogniser = recogniser or builder


class RunCapExceeded(Exception):
    """The absolute run cap was hit. Exit 6. No solid."""

    def __init__(self, stage, elapsed, cap):
        self.stage = stage
        self.elapsed = float(elapsed)
        self.cap = float(cap)
        super().__init__(f"run cap of {cap:g} s exceeded during stage '{stage}'")


class StageLimitExceeded(Exception):
    """A named stage used more than its own limit. The run stops. Exit 4."""

    def __init__(self, stage, limit_s, duration_s):
        self.stage = stage
        self.limit_s = float(limit_s)
        self.duration_s = float(duration_s)
        super().__init__(
            f"stage '{stage}' exceeded its {float(limit_s):g} s limit ({float(duration_s):.1f} s). No STEP written.")
