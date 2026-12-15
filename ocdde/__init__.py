"""Task harness for the OpenComplex2 foundation model and offline ensemble analysis."""

from importlib import import_module

from . import analysis
from ._ensemble import Ensemble

__all__ = ["DDE", "TASKS", "Ensemble", "analysis", "parallel_sampler", "predict", "sample"]


def __getattr__(name):
    """Keep offline analysis independent of the sampler and prediction stack."""
    if name in {"DDE", "TASKS", "predict"}:
        return getattr(import_module(".prediction", __name__), name)
    if name == "parallel_sampler":
        from .parallel import parallel_sampler

        return parallel_sampler
    if name == "sample":
        from .sampling import sample

        return sample
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))
