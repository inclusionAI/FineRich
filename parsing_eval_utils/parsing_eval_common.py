"""FRBench parsing evaluation utilities, adapted from OmniDocBench.

Upstream: opendatalab/OmniDocBench @ 193627ae9e97d89188468ed1ee3b7a856ff76044.
Modified for standalone Parquet evaluation: retained only benchmark dependencies,
removed unused metrics/visualization/legacy entrypoints, retained work artifacts.
See ../LICENSE and ../THIRD_PARTY_NOTICES.md for attribution and modifications.
"""

from __future__ import annotations
import os
from typing import Any


class Registry:
    def __init__(self):
        self._registry = {}

    def register(self, name):

        def decorator(item):
            if name in self._registry:
                raise ValueError(f"Item {name} already registered.")
            self._registry[name] = item
            return item

        return decorator

    def get(self, name):
        if name not in self._registry:
            raise ValueError(f"Item {name} not found in registry.")
        return self._registry[name]

    def list_items(self):
        return list(self._registry.keys())


METRIC_REGISTRY = Registry()
DATASET_REGISTRY = Registry()
DEFAULT_MATCH_WORKERS = 13
DEFAULT_TEDS_WORKERS = 13


def _as_positive_int(value: Any, default: int) -> int:
    try:
        resolved = int(value)
    except (TypeError, ValueError):
        resolved = int(default)
    return max(1, resolved)


def _env_or_default(env_name: str, default: int) -> int:
    return _as_positive_int(os.getenv(env_name, default), default)


def resolve_match_workers(dataset_cfg: dict[str, Any] | None) -> int:
    dataset_cfg = dataset_cfg or {}
    default = _env_or_default("PARSING_EVAL_MATCH_WORKERS", DEFAULT_MATCH_WORKERS)
    configured = dataset_cfg.get("match_workers", default)
    return _as_positive_int(configured, default)


def resolve_teds_workers(metric_cfg: dict[str, Any] | None) -> int:
    metric_cfg = metric_cfg or {}
    default = _env_or_default("PARSING_EVAL_TEDS_WORKERS", DEFAULT_TEDS_WORKERS)
    return _as_positive_int(
        metric_cfg.get("teds_workers", metric_cfg.get("workers", default)), default
    )
