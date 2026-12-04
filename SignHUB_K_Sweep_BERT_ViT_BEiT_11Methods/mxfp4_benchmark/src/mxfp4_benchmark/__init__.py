"""MXFP4 fake-quantization benchmark package."""

from .scheme_registry import DEFAULT_SCHEMES, build_scheme, list_schemes
from .modules import apply_fake_quantization

__all__ = [
    "DEFAULT_SCHEMES",
    "apply_fake_quantization",
    "build_scheme",
    "list_schemes",
]

__version__ = "0.1.0"
