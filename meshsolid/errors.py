"""Named failures. A builder that cannot continue raises BuilderFailed instead of a bare ValueError."""


class BuilderFailed(RuntimeError):
    """The named builder stopped. stage and builder are written into the report. Exit code 4."""

    def __init__(self, stage, builder, reason):
        self.stage = str(stage)
        self.builder = str(builder)
        self.reason = str(reason)
        super().__init__(f"{self.stage}/{self.builder}: {self.reason}")


class RunCapExceeded(RuntimeError):
    """The run cap was reached. Exit code 6. No solid is written."""

    def __init__(self, cap_s, stage):
        self.cap_s = float(cap_s)
        self.stage = str(stage)
        super().__init__(f"run cap of {self.cap_s:g} s exceeded during stage '{self.stage}'")


class BladeTrimTimeout(BuilderFailed):
    """The impeller blade trim boolean (slab x envelope) ran past its time cap and its worker process tree
    was killed. A BuilderFailed: end_reason builder_failed, exit code 4. The pipeline does not fall through
    to the general method after it."""

    def __init__(self, timeout_s, step="blade_trim"):
        self.timeout_s = float(timeout_s)
        self.step = str(step)
        super().__init__("impeller", "blade_trim",
                         f"{step}: blade trim boolean exceeded {float(timeout_s):g} s; the worker process tree was killed")
