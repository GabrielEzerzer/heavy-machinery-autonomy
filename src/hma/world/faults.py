"""Trial failures keep their reported type when returned in a batch."""


class MachineFault(RuntimeError):
    """The trial reported an operating limit."""


class UncertainClearance(MachineFault):
    """Clearance was reported, but an invalid state could explain every such report."""


class Failure(str):
    """Printable failure with the exception class and its operating-limit classification."""

    def __new__(cls, error):
        reason = super().__new__(cls, str(error) or type(error).__name__)
        reason.kind = type(error)
        return reason

    @property
    def machine(self):
        return issubclass(self.kind, MachineFault)
