from importlib import import_module
from typing import TYPE_CHECKING

from .base import Adapter

__all__ = ["Adapter", "JarAdapter", "DistributedAdapter", "MultivarAdapter", "DockerAdapter", "FunctionAdapter"]

if TYPE_CHECKING:
    from .jar import JarAdapter
    from .distributed import DistributedAdapter
    from .multivar import MultivarAdapter
    from .docker import DockerAdapter
    from .function import FunctionAdapter


def __getattr__(name: str):
    module_name = {
        "JarAdapter": ".jar",
        "DistributedAdapter": ".distributed",
        "MultivarAdapter": ".multivar",
        "DockerAdapter": ".docker",
        "FunctionAdapter": ".function",
    }.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        module = import_module(module_name, __name__)
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Optional dependency for adapter '{name}' is not available: {exc}"
        ) from exc
    return getattr(module, name)
