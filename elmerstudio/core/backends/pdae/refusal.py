"""The error for a model that pdae-asymp cannot solve as it is drawn."""


class PdaeRefusal(RuntimeError):
    """The model holds something this backend does not translate.  Raised before the solver starts, never after: a
    term, load or condition that is not in the .pmo model would otherwise be missing from the answer unnoticed."""
