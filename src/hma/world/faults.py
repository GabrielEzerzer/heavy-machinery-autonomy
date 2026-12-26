"""Trial failures keep their cause when reported in a batch."""


class MachineFault(RuntimeError):
    """The machine broke an operating limit during the attempt."""


class Failure(str):
    """A printable trial failure. Only an operating limit sets machine to true."""

    def __new__(cls, error):
        reason = super().__new__(cls, str(error) or type(error).__name__)
        reason.machine = isinstance(error, MachineFault)
        return reason
