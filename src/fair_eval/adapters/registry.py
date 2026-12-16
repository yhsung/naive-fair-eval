from __future__ import annotations

from fair_eval.adapters.base import EvalAdapter
from fair_eval.adapters.gdpval import GdpvalAdapter
from fair_eval.adapters.omp_html import OmpHtmlAdapter

_ADAPTERS: dict[str, EvalAdapter] = {}


def register_adapter(adapter: EvalAdapter) -> None:
    """Register an EvalAdapter instance by its `kind` identifier."""
    _ADAPTERS[adapter.kind] = adapter


def get_adapter(kind: str) -> EvalAdapter:
    """Return the registered EvalAdapter for `kind` or raise ValueError."""
    if kind not in _ADAPTERS:
        available = ", ".join(sorted(_ADAPTERS)) or "(none)"
        raise ValueError(f"Unknown eval adapter kind {kind!r}; available: {available}")
    return _ADAPTERS[kind]


def list_adapters() -> list[str]:
    """Return sorted registered adapter kinds."""
    return sorted(_ADAPTERS)


register_adapter(OmpHtmlAdapter())
register_adapter(GdpvalAdapter())
