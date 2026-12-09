"""PROJECT EREBUS: Rare-event transition pathways, genealogical degeneracy, and reliability."""

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("erebus")
except PackageNotFoundError:
    __version__ = "0.1.0-dev"
