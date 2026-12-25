"""LLM client module - unified interface for multiple providers."""

import json
import os
import time
import logging
import re
import threading
import tempfile
import contextvars
import hashlib
import sqlite3
import math
from urllib.parse import urlsplit
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Dict, Any, Iterator, List, Optional, Sequence, Tuple, Union
from dataclasses import dataclass, field
from functools import wraps

from utils.tokenizer import get_tokenizer, TokenizerProtocol
from utils.logger import truncate_error_message
from utils.llm_cache import (
    LLMResponseCache, LocalCachePreference, canonical_json, endpoint_identity,
    local_cache_response_is_usable, semantic_request,
    validate_local_cache_preference,
)


def submit_with_copied_context(executor: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Submit one task with the caller's ContextVars, using a fresh context per task."""
    worker_context = contextvars.copy_context()
    return executor.submit(worker_context.run, fn, *args, **kwargs)


def extract_provider_cost_usd(usage: Any) -> Optional[float]:
    """Return a valid provider-reported USD cost, when present."""
    if isinstance(usage, dict):
        value = usage.get("cost")
    else:
        value = getattr(usage, "cost", None) if usage is not None else None
    if value is None or isinstance(value, bool):
        return None
    try:
        cost = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

@dataclass
class TokenUsage:
    """Token usage statistics."""
    input_tokens: int = 0
    # ``output_tokens`` is the provider-reported total. It includes thinking
    # tokens whenever a provider defines its output count that way.
    output_tokens: int = 0
    total_tokens: int = 0
    call_count: int = 0
    attempt_count: int = 0
    failure_count: int = 0
    retry_count: int = 0
    operation_count: int = 0
    total_latency: float = 0.0
    wall_time: float = 0.0
    failure_duration_seconds: float = 0.0
    visible_output_tokens: int = 0
    thinking_tokens: int = 0
    provider_cached_input_tokens: int = 0
    provider_cache_write_tokens: int = 0
    provider_cache_hit_count: int = 0
    local_cache_hit_count: int = 0
    local_cache_miss_count: int = 0
    local_cache_saved_input_tokens: int = 0
    local_cache_saved_output_tokens: int = 0
    provider_cost_usd: float = 0.0
    provider_cost_observed_calls: int = 0
    local_cache_saved_cost_usd: float = 0.0
    provider_service_tier_counts: Dict[str, int] = field(default_factory=dict)

    def add(
        self,
        input_tokens: int,
        output_tokens: int,
        latency: float,
        visible_output_tokens: Optional[int] = None,
        thinking_tokens: int = 0,
        provider_cached_input_tokens: int = 0,
        provider_cache_write_tokens: int = 0,
        provider_service_tier: Optional[str] = None,
        provider_cost_usd: Optional[float] = None,
    ) -> None:
        output_tokens = max(int(output_tokens or 0), 0)
        thinking_tokens = min(max(int(thinking_tokens or 0), 0), output_tokens)
        if visible_output_tokens is None:
            visible_output_tokens = output_tokens - thinking_tokens
        visible_output_tokens = min(
            max(int(visible_output_tokens or 0), 0), output_tokens - thinking_tokens
        )
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.visible_output_tokens += visible_output_tokens
        self.thinking_tokens += thinking_tokens
        self.total_tokens += input_tokens + output_tokens
        self.call_count += 1
        # Batch and externally supplied responses may not expose an attempt hook.
        if self.attempt_count < self.call_count + self.failure_count:
            self.attempt_count += 1
        self.total_latency += latency
        if provider_cost_usd is not None:
            self.provider_cost_usd += float(provider_cost_usd)
            self.provider_cost_observed_calls += 1
        self.provider_cached_input_tokens += max(int(provider_cached_input_tokens or 0), 0)
        self.provider_cache_write_tokens += max(int(provider_cache_write_tokens or 0), 0)
        self.provider_cache_hit_count += int(provider_cached_input_tokens > 0)
        if provider_service_tier:
            self.provider_service_tier_counts[provider_service_tier] = (
                self.provider_service_tier_counts.get(provider_service_tier, 0) + 1
            )

    def add_local_hit(self, input_tokens: int, output_tokens: int) -> None:
        self.local_cache_hit_count += 1
        self.local_cache_saved_input_tokens += max(int(input_tokens or 0), 0)
        self.local_cache_saved_output_tokens += max(int(output_tokens or 0), 0)

    def add_local_replay(self, response: "LLMResponse", accounting: Dict[str, Any]) -> None:
        """Count a cache replay as the original successful logical call."""
        output = max(int(response.output_tokens or 0), 0)
        thinking = min(max(int(response.thinking_tokens or 0), 0), output)
        visible = response.visible_output_tokens
        if visible is None:
            visible = output - thinking
        self.input_tokens += max(int(response.input_tokens or 0), 0)
        self.output_tokens += output
        self.visible_output_tokens += min(max(int(visible or 0), 0), output - thinking)
        self.thinking_tokens += thinking
        self.total_tokens += max(int(response.input_tokens or 0), 0) + output
        self.call_count += 1
        self.attempt_count += max(int(accounting.get("attempted_calls", 1) or 1), 1)
        self.failure_count += max(int(accounting.get("failed_attempts", 0) or 0), 0)
        self.retry_count += max(int(accounting.get("retry_count", 0) or 0), 0)
        self.total_latency += max(float(response.latency or 0.0), 0.0)
        self.failure_duration_seconds += max(
            float(accounting.get("failure_duration_seconds", 0.0) or 0.0), 0.0
        )
        self.provider_cached_input_tokens += max(int(response.provider_cached_input_tokens or 0), 0)
        self.provider_cache_write_tokens += max(int(response.provider_cache_write_tokens or 0), 0)
        self.provider_cache_hit_count += int(response.provider_cached_input_tokens > 0)
        if response.provider_service_tier:
            tier = response.provider_service_tier
            self.provider_service_tier_counts[tier] = self.provider_service_tier_counts.get(tier, 0) + 1
        self.add_local_hit(response.input_tokens, response.output_tokens)
        if response.provider_cost_usd is not None:
            self.local_cache_saved_cost_usd += response.provider_cost_usd

    def add_local_miss(self) -> None:
        self.local_cache_miss_count += 1

    def add_attempt(self) -> None:
        self.attempt_count += 1

    def add_failure(self) -> None:
        self.failure_count += 1

    def add_retry(self) -> None:
        self.retry_count += 1

    def add_operation(self) -> None:
        self.operation_count += 1

    def add_wall_time(self, duration: float) -> None:
        self.wall_time += max(float(duration), 0.0)

    def add_failure_duration(self, duration: float) -> None:
        self.failure_duration_seconds += max(float(duration), 0.0)

    def merge(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.visible_output_tokens += other.visible_output_tokens
        self.thinking_tokens += other.thinking_tokens
        self.total_tokens += other.total_tokens
        self.call_count += other.call_count
        self.attempt_count += other.attempt_count
        self.failure_count += other.failure_count
        self.retry_count += other.retry_count
        self.operation_count += other.operation_count
        self.total_latency += other.total_latency
        self.wall_time += other.wall_time
        self.failure_duration_seconds += other.failure_duration_seconds
        for field_name in _CACHE_USAGE_FIELDS + _COST_USAGE_INT_FIELDS:
            setattr(self, field_name, getattr(self, field_name) + getattr(other, field_name))
        for field_name in _COST_USAGE_FLOAT_FIELDS:
            setattr(self, field_name, getattr(self, field_name) + getattr(other, field_name))
        for tier, count in other.provider_service_tier_counts.items():
            self.provider_service_tier_counts[tier] = self.provider_service_tier_counts.get(tier, 0) + count

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "visible_output_tokens": self.visible_output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.total_tokens,
            "call_count": self.call_count,
            "successful_calls": self.call_count,
            "attempted_calls": self.attempt_count,
            "failed_attempts": self.failure_count,
            "retry_count": self.retry_count,
            "operation_count": self.operation_count,
            "provider_service_tier_counts": dict(self.provider_service_tier_counts),
            "total_latency": round(self.total_latency, 3),
            "avg_latency": round(self.total_latency / self.call_count, 3) if self.call_count > 0 else 0,
            "wall_time": round(self.wall_time, 6),
            "failure_duration_seconds": round(self.failure_duration_seconds, 6),
            **{name: getattr(self, name) for name in _CACHE_USAGE_FIELDS},
            **{name: getattr(self, name) for name in _COST_USAGE_INT_FIELDS + _COST_USAGE_FLOAT_FIELDS},
            "logical_call_count": self.call_count,
            "provider_cache_hit_rate": (
                round(self.provider_cache_hit_count / self.call_count, 6)
                if self.call_count else 0.0
            ),
            "provider_cost_coverage": (
                round(self.provider_cost_observed_calls / self.call_count, 6)
                if self.call_count else 0.0
            ),
            "local_cache_hit_rate": (
                round(self.local_cache_hit_count / (self.local_cache_hit_count + self.local_cache_miss_count), 6)
                if self.local_cache_hit_count + self.local_cache_miss_count else 0.0
            ),
        }

    @classmethod
    def from_dict(cls, value: Optional[Dict[str, Any]]) -> "TokenUsage":
        value = value or {}
        input_tokens = int(value.get("input_tokens", 0) or 0)
        output_tokens = int(value.get("output_tokens", 0) or 0)
        thinking_tokens = min(
            max(int(value.get("thinking_tokens", 0) or 0), 0), output_tokens
        )
        # Legacy result files reported only one output total. Treat it as
        # visible output unless a separate thinking total is available.
        visible_output_tokens = value.get("visible_output_tokens")
        if visible_output_tokens is None:
            visible_output_tokens = output_tokens - thinking_tokens
        call_count = int(
            value.get("call_count", value.get("successful_calls", 0)) or 0
        )
        failure_count = int(value.get("failed_attempts", 0) or 0)
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            visible_output_tokens=min(
                max(int(visible_output_tokens or 0), 0), output_tokens - thinking_tokens
            ),
            thinking_tokens=thinking_tokens,
            total_tokens=int(
                value.get("total_tokens", input_tokens + output_tokens) or 0
            ),
            call_count=call_count,
            attempt_count=int(
                value.get("attempted_calls", call_count + failure_count) or 0
            ),
            failure_count=failure_count,
            retry_count=int(value.get("retry_count", 0) or 0),
            operation_count=int(value.get("operation_count", 0) or 0),
            total_latency=float(value.get("total_latency", 0.0) or 0.0),
            wall_time=float(value.get("wall_time", 0.0) or 0.0),
            failure_duration_seconds=float(
                value.get("failure_duration_seconds", 0.0) or 0.0
            ),
            **{name: int(value.get(name, 0) or 0) for name in _CACHE_USAGE_FIELDS + _COST_USAGE_INT_FIELDS},
            **{name: float(value.get(name, 0.0) or 0.0) for name in _COST_USAGE_FLOAT_FIELDS},
            provider_service_tier_counts=dict(value.get("provider_service_tier_counts") or {}),
        )

    def subtract(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=max(self.input_tokens - other.input_tokens, 0),
            output_tokens=max(self.output_tokens - other.output_tokens, 0),
            visible_output_tokens=max(
                self.visible_output_tokens - other.visible_output_tokens, 0
            ),
            thinking_tokens=max(self.thinking_tokens - other.thinking_tokens, 0),
            total_tokens=max(self.total_tokens - other.total_tokens, 0),
            call_count=max(self.call_count - other.call_count, 0),
            attempt_count=max(self.attempt_count - other.attempt_count, 0),
            failure_count=max(self.failure_count - other.failure_count, 0),
            retry_count=max(self.retry_count - other.retry_count, 0),
            operation_count=max(self.operation_count - other.operation_count, 0),
            total_latency=max(self.total_latency - other.total_latency, 0.0),
            wall_time=max(self.wall_time - other.wall_time, 0.0),
            failure_duration_seconds=max(
                self.failure_duration_seconds - other.failure_duration_seconds,
                0.0,
            ),
            **{name: max(getattr(self, name) - getattr(other, name), 0) for name in _CACHE_USAGE_FIELDS},
            **{name: max(getattr(self, name) - getattr(other, name), 0) for name in _COST_USAGE_INT_FIELDS},
            **{name: max(getattr(self, name) - getattr(other, name), 0.0) for name in _COST_USAGE_FLOAT_FIELDS},
            provider_service_tier_counts={tier: count for tier, value in self.provider_service_tier_counts.items()
                                          if (count := max(value - other.provider_service_tier_counts.get(tier, 0), 0))},
        )


_CACHE_USAGE_FIELDS = (
    "provider_cached_input_tokens", "provider_cache_write_tokens", "provider_cache_hit_count",
    "local_cache_hit_count", "local_cache_miss_count", "local_cache_saved_input_tokens",
    "local_cache_saved_output_tokens",
)
_COST_USAGE_INT_FIELDS = ("provider_cost_observed_calls",)
_COST_USAGE_FLOAT_FIELDS = ("provider_cost_usd", "local_cache_saved_cost_usd")


class LLMUsageTracker:
    """Global LLM usage tracker (singleton)."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._init()
        return cls._instance

    def _init(self):
        self._memorize_usage = TokenUsage()
        self._query_usage = TokenUsage()
        self._judge_usage = TokenUsage()
        self._operation_usage: Dict[str, Dict[str, TokenUsage]] = {}
        self._current_phase: ContextVar[str] = ContextVar(
            "llm_usage_phase", default="unknown"
        )
        self._current_operation: ContextVar[str] = ContextVar(
            "llm_usage_operation", default="unscoped"
        )
        self._current_failure_duration: ContextVar[float] = ContextVar(
            "llm_failure_duration", default=0.0
        )
        self._cache_lookup_duration: ContextVar[float] = ContextVar(
            "llm_cache_lookup_duration", default=0.0
        )
        self._capture_usage: ContextVar[Optional[TokenUsage]] = ContextVar(
            "llm_capture_usage", default=None
        )
        self._lock = threading.RLock()

    def set_phase(self, phase: str) -> None:
        self._current_phase.set(str(phase or "unknown"))

    @contextmanager
    def phase(self, phase: str) -> Iterator[None]:
        """Temporarily select an accounting phase, including nested calls."""
        token = self._current_phase.set(str(phase or "unknown"))
        try:
            yield
        finally:
            self._current_phase.reset(token)

    def _phase_bucket(self) -> TokenUsage:
        phase = self._current_phase.get()
        if phase == "memorize":
            return self._memorize_usage
        if phase == "judge":
            return self._judge_usage
        return self._query_usage

    def _operation_bucket(self) -> TokenUsage:
        phase = self._current_phase.get()
        operation = self._current_operation.get()
        return self._operation_usage.setdefault(phase, {}).setdefault(
            operation, TokenUsage()
        )

    def record(self, response: "LLMResponse") -> None:
        with self._lock:
            self._phase_bucket().add(
                response.input_tokens,
                response.output_tokens,
                response.latency,
                response.visible_output_tokens,
                response.thinking_tokens,
                response.provider_cached_input_tokens,
                response.provider_cache_write_tokens,
                response.provider_service_tier,
                response.provider_cost_usd,
            )
            self._operation_bucket().add(
                response.input_tokens,
                response.output_tokens,
                response.latency,
                response.visible_output_tokens,
                response.thinking_tokens,
                response.provider_cached_input_tokens,
                response.provider_cache_write_tokens,
                response.provider_service_tier,
                response.provider_cost_usd,
            )
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add(
                    response.input_tokens, response.output_tokens, response.latency,
                    response.visible_output_tokens, response.thinking_tokens,
                    response.provider_cached_input_tokens, response.provider_cache_write_tokens,
                    response.provider_service_tier,
                    response.provider_cost_usd,
                )

    def record_local_hit(self, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self._phase_bucket().add_local_hit(input_tokens, output_tokens)
            self._operation_bucket().add_local_hit(input_tokens, output_tokens)
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_local_hit(input_tokens, output_tokens)

    def record_local_replay(
        self, response: "LLMResponse", accounting: Dict[str, Any],
        lookup_duration: float = 0.0,
    ) -> None:
        with self._lock:
            self._phase_bucket().add_local_replay(response, accounting)
            self._operation_bucket().add_local_replay(response, accounting)
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_local_replay(response, accounting)
            self.exclude_cache_lookup(lookup_duration)
            saved_wall = max(float(accounting.get("logical_wall_time_seconds", 0.0) or 0.0), 0.0)
            self._operation_bucket().add_wall_time(saved_wall)
            if captured is not None:
                captured.add_wall_time(saved_wall)

    def exclude_cache_lookup(self, duration: float) -> None:
        """Exclude local SQLite lookup time from logical operation wall time."""
        self._cache_lookup_duration.set(
            self._cache_lookup_duration.get() + max(float(duration or 0.0), 0.0)
        )

    def record_local_miss(
        self, phase: Optional[str] = None, operation: Optional[str] = None,
        lookup_duration: float = 0.0,
    ) -> None:
        with self._lock:
            if phase is None:
                self._phase_bucket().add_local_miss()
            else:
                target = (self._memorize_usage if phase == "memorize" else
                          self._judge_usage if phase == "judge" else self._query_usage)
                target.add_local_miss()
            if phase is None or operation is None:
                self._operation_bucket().add_local_miss()
            else:
                self._operation_usage.setdefault(phase, {}).setdefault(
                    operation, TokenUsage(),
                ).add_local_miss()
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_local_miss()
            self.exclude_cache_lookup(lookup_duration)

    def record_attempt(self) -> None:
        with self._lock:
            self._phase_bucket().add_attempt()
            self._operation_bucket().add_attempt()
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_attempt()

    def record_failure(self) -> None:
        with self._lock:
            self._phase_bucket().add_failure()
            self._operation_bucket().add_failure()
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_failure()

    def record_failure_duration(self, duration: float) -> None:
        duration = max(float(duration), 0.0)
        with self._lock:
            self._phase_bucket().add_failure_duration(duration)
            self._operation_bucket().add_failure_duration(duration)
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_failure_duration(duration)
        self._current_failure_duration.set(
            self._current_failure_duration.get() + duration
        )

    def current_failure_duration(self) -> float:
        return self._current_failure_duration.get()

    def record_retry(self) -> None:
        with self._lock:
            self._phase_bucket().add_retry()
            self._operation_bucket().add_retry()
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_retry()

    def current_successful_calls(self) -> int:
        """Return successful calls in the active phase/operation bucket."""
        with self._lock:
            return self._operation_bucket().call_count

    def current_operation(self) -> str:
        """Return the logical operation active in the current execution context."""
        return self._current_operation.get()

    def current_phase(self) -> str:
        return self._current_phase.get()

    def record_success_without_usage(self) -> None:
        """Count a successful call when a backend exposes no token metadata."""
        with self._lock:
            self._phase_bucket().add(0, 0, 0.0)
            self._operation_bucket().add(0, 0, 0.0)
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add(0, 0, 0.0)

    @contextmanager
    def capture(self) -> Iterator[TokenUsage]:
        """Capture one logical call's accounting in the current context."""
        captured = TokenUsage()
        token = self._capture_usage.set(captured)
        try:
            yield captured
        finally:
            self._capture_usage.reset(token)

    @contextmanager
    def scope(self, operation: str) -> Iterator[None]:
        """Attribute LLM usage and local wall time to one logical operation."""
        token = self._current_operation.set(str(operation or "unscoped"))
        cache_lookup_token = self._cache_lookup_duration.set(0.0)
        with self._lock:
            self._phase_bucket().add_operation()
            self._operation_bucket().add_operation()
            captured = self._capture_usage.get()
            if captured is not None:
                captured.add_operation()
        started_at = time.perf_counter()
        try:
            yield
        finally:
            duration = time.perf_counter() - started_at
            duration = max(duration - self._cache_lookup_duration.get(), 0.0)
            with self._lock:
                self._operation_bucket().add_wall_time(duration)
                captured = self._capture_usage.get()
                if captured is not None:
                    captured.add_wall_time(duration)
            self._current_operation.reset(token)
            self._cache_lookup_duration.reset(cache_lookup_token)

    def reset(self) -> None:
        with self._lock:
            self._memorize_usage = TokenUsage()
            self._query_usage = TokenUsage()
            self._judge_usage = TokenUsage()
            self._operation_usage = {}
        self._current_phase.set("unknown")
        self._current_operation.set("unscoped")
        self._current_failure_duration.set(0.0)
        self._cache_lookup_duration.set(0.0)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = TokenUsage()
            total.merge(self._memorize_usage)
            total.merge(self._query_usage)
            total.merge(self._judge_usage)
            return {
                "memorize_phase": self._memorize_usage.to_dict(),
                "query_phase": self._query_usage.to_dict(),
                "judge_phase": self._judge_usage.to_dict(),
                "total": total.to_dict(),
                "operations": {
                    phase: {
                        operation: usage.to_dict()
                        for operation, usage in sorted(operations.items())
                    }
                    for phase, operations in sorted(self._operation_usage.items())
                },
            }


_usage_tracker: Optional[LLMUsageTracker] = None


def get_usage_tracker() -> LLMUsageTracker:
    global _usage_tracker
    if _usage_tracker is None:
        _usage_tracker = LLMUsageTracker()
    return _usage_tracker


def merge_usage_stats(*stats_values: Dict[str, Any]) -> Dict[str, Any]:
    """Merge tracker snapshots while recomputing all derived fields."""
    phase_totals = {
        "memorize_phase": TokenUsage(),
        "query_phase": TokenUsage(),
        "judge_phase": TokenUsage(),
    }
    operation_totals: Dict[str, Dict[str, TokenUsage]] = {}
    for stats in stats_values:
        if not isinstance(stats, dict):
            continue
        for phase_name in phase_totals:
            phase_totals[phase_name].merge(TokenUsage.from_dict(stats.get(phase_name)))
        for phase, operations in (stats.get("operations") or {}).items():
            if not isinstance(operations, dict):
                continue
            phase_operations = operation_totals.setdefault(str(phase), {})
            for operation, usage in operations.items():
                phase_operations.setdefault(str(operation), TokenUsage()).merge(
                    TokenUsage.from_dict(usage)
                )

    total = TokenUsage()
    total.merge(phase_totals["memorize_phase"])
    total.merge(phase_totals["query_phase"])
    total.merge(phase_totals["judge_phase"])
    return {
        "memorize_phase": phase_totals["memorize_phase"].to_dict(),
        "query_phase": phase_totals["query_phase"].to_dict(),
        "judge_phase": phase_totals["judge_phase"].to_dict(),
        "total": total.to_dict(),
        "operations": {
            phase: {
                operation: usage.to_dict()
                for operation, usage in sorted(operations.items())
            }
            for phase, operations in sorted(operation_totals.items())
        },
    }


def diff_usage_stats(
    after: Dict[str, Any],
    before: Dict[str, Any],
) -> Dict[str, Any]:
    """Return the non-negative usage accumulated between two snapshots."""
    phase_deltas = {}
    for phase_name in ("memorize_phase", "query_phase", "judge_phase"):
        phase_deltas[phase_name] = TokenUsage.from_dict(after.get(phase_name)).subtract(
            TokenUsage.from_dict(before.get(phase_name))
        )

    operation_deltas: Dict[str, Dict[str, TokenUsage]] = {}
    after_operations = after.get("operations") or {}
    before_operations = before.get("operations") or {}
    for phase in set(after_operations) | set(before_operations):
        after_phase = after_operations.get(phase) or {}
        before_phase = before_operations.get(phase) or {}
        for operation in set(after_phase) | set(before_phase):
            delta = TokenUsage.from_dict(after_phase.get(operation)).subtract(
                TokenUsage.from_dict(before_phase.get(operation))
            )
            if any((
                delta.input_tokens,
                delta.output_tokens,
                delta.call_count,
                delta.attempt_count,
                delta.failure_count,
                delta.retry_count,
                delta.operation_count,
                delta.total_latency,
                delta.wall_time,
                delta.failure_duration_seconds,
                *(getattr(delta, name) for name in _CACHE_USAGE_FIELDS),
                *(getattr(delta, name) for name in _COST_USAGE_INT_FIELDS),
                *(getattr(delta, name) for name in _COST_USAGE_FLOAT_FIELDS),
                bool(delta.provider_service_tier_counts),
            )):
                operation_deltas.setdefault(str(phase), {})[str(operation)] = delta

    total = TokenUsage()
    total.merge(phase_deltas["memorize_phase"])
    total.merge(phase_deltas["query_phase"])
    total.merge(phase_deltas["judge_phase"])
    return {
        "memorize_phase": phase_deltas["memorize_phase"].to_dict(),
        "query_phase": phase_deltas["query_phase"].to_dict(),
        "judge_phase": phase_deltas["judge_phase"].to_dict(),
        "total": total.to_dict(),
        "operations": {
            phase: {
                operation: usage.to_dict()
                for operation, usage in sorted(operations.items())
            }
            for phase, operations in sorted(operation_deltas.items())
        },
    }

# One retry policy covers every first-party LLM transport.
_LEGACY_VERTEX_RETRIES = os.environ.get("GOOGLE_VERTEX_SERVICE_ACCOUNT_RETRIES")
LLM_MAX_RETRIES = max(
    int(os.environ.get("LLM_MAX_RETRIES", _LEGACY_VERTEX_RETRIES or "100")),
    1,
)
LLM_RETRY_DELAY_CAP_SECONDS = 100.0
LLM_RETRY_INITIAL_DELAY = max(
    float(os.environ.get("LLM_RETRY_MIN_DELAY", "1.0")),
    0.0,
)
LLM_RETRY_MAX_DELAY = min(
    max(float(os.environ.get("LLM_RETRY_MAX_DELAY", "100.0")), 0.0),
    LLM_RETRY_DELAY_CAP_SECONDS,
)
LLM_REQUEST_TIMEOUT_SECONDS = max(
    float(os.environ.get("LLM_REQUEST_TIMEOUT_SECONDS", "900.0")),
    0.0,
)
LLM_TRUNCATION_MAX_TOKENS = max(
    int(os.environ.get("LLM_TRUNCATION_MAX_TOKENS", "51200")),
    0,
)
AI_STUDIO_KEY_ROTATION_DELAY_SECONDS = 2.0
AI_STUDIO_ROTATION_ERROR_MAX_LENGTH = 120
AI_STUDIO_RESOURCE_EXHAUSTED_RETRIES_DEFAULT = 3
AI_STUDIO_KEY_ROTATION_MODES = frozenset({"sequential", "round_robin"})

# Backward-compatible Python aliases. Provider-specific environment variables
# no longer define separate retry budgets.
DEFAULT_MAX_RETRIES = LLM_MAX_RETRIES
DEFAULT_RETRY_MIN_DELAY = LLM_RETRY_INITIAL_DELAY
DEFAULT_RETRY_MAX_DELAY = LLM_RETRY_MAX_DELAY
GEMINI_MAX_RETRIES = LLM_MAX_RETRIES
GEMINI_RETRY_INITIAL_DELAY = LLM_RETRY_INITIAL_DELAY
GEMINI_RETRY_MAX_DELAY = LLM_RETRY_MAX_DELAY
GOOGLE_AI_STUDIO_KEY_RETRIES = LLM_MAX_RETRIES
GOOGLE_VERTEX_SERVICE_ACCOUNT_RETRIES = LLM_MAX_RETRIES

VERTEX_GEMINI_PROVIDER = "vertex"
GOOGLE_AI_STUDIO_PROVIDER = "ai_studio"
HYBRID_GEMINI_PROVIDER = "gemini"
GEMINI_PROVIDERS = frozenset({
    VERTEX_GEMINI_PROVIDER,
    GOOGLE_AI_STUDIO_PROVIDER,
    HYBRID_GEMINI_PROVIDER,
})

logger = logging.getLogger(__name__)

class LLMAPIError(Exception):
    """LLM API error base class."""
    pass


class RetryableLLMAPIError(LLMAPIError):
    """A provider response failure that is safe to retry."""


class LLMRetryExhaustedError(LLMAPIError):
    """Retry exhausted error."""
    def __init__(
        self,
        message: str,
        last_exception: Exception,
        attempts: int,
        failure_type: Optional[str] = None,
        retry_counts: Optional[Dict[str, int]] = None,
    ):
        super().__init__(message)
        self.last_exception = last_exception
        self.attempts = attempts
        self.failure_type = failure_type
        self.retry_counts = dict(retry_counts or {})


class ContentFilterLLMResponseError(LLMAPIError):
    """Provider refused request due to content safety policy (non-retryable)."""


class EmptyLLMResponseError(RetryableLLMAPIError):
    """A completed provider request without generated text."""


class EmptyGeminiResponseError(EmptyLLMResponseError):
    """A completed Gemini request without generated text."""


class InvalidLLMResponseError(RetryableLLMAPIError):
    """A completed provider request with a transiently unusable payload."""


class TruncatedLLMResponseError(RetryableLLMAPIError):
    """A provider response cut off before producing a usable final answer."""

    def __init__(self, message: str, max_tokens: Optional[int] = None):
        super().__init__(message)
        self.max_tokens = max_tokens


_RETRYABLE_EXCEPTION_TYPES = frozenset({
    "RateLimitError",
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "ServiceUnavailableError",
    "OverloadedError",
    "ResourceExhausted",
    "ServiceUnavailable",
    "DeadlineExceeded",
    "ServerError",
    "TooManyRequests",
    "Aborted",
    "BadGateway",
    "GatewayTimeout",
    "TimeoutError",
    "Timeout",
    "TimeoutException",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "ConnectionError",
    "ConnectionResetError",
    "ConnectionAbortedError",
    "ConnectionRefusedError",
    "BrokenPipeError",
    "ConnectError",
    "ReadError",
    "WriteError",
    "CloseError",
    "NetworkError",
    "RemoteProtocolError",
})

_RETRYABLE_MESSAGE_FAILURE_TYPES = (
    (("rate limit", "rate_limit", "too many requests"), "rate_limit"),
    (("resource exhausted",), "resource_exhausted"),
    (("connection error",), "connection_error"),
    (("connection reset",), "connection_reset"),
    (("timeout", "timed out"), "timeout"),
    (("service unavailable",), "service_unavailable"),
    (("internal server error",), "internal_server_error"),
    (("overloaded",), "overloaded"),
    (("capacity",), "capacity"),
)

_AI_STUDIO_KEY_FAILURE_TYPES = (
    (("invalid api key", "invalid_api_key", "api key", "api_key"), "api_key"),
    (("permission denied", "permission_denied"), "permission_denied"),
    (("quota",), "quota"),
)

_VERTEX_CREDENTIAL_FAILURE_TYPES = (
    (("invalid grant", "invalid_grant"), "invalid_grant"),
    (("invalid jwt", "jwt signature", "signature is invalid"), "invalid_jwt"),
    (("service account", "service_account"), "service_account_auth"),
    (("credential", "credentials"), "credentials"),
    (("unauthenticated",), "unauthenticated"),
    (("permission denied", "permission_denied"), "permission_denied"),
)


def _get_status_code(exc: Exception) -> Optional[int]:
    """Extract an integer HTTP status from common provider exceptions."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    try:
        return int(status_code)
    except (TypeError, ValueError):
        return None


def _get_message_failure_type(
    message: str,
    failure_types: Sequence[Tuple[Sequence[str], str]],
) -> Optional[str]:
    """Return the stable pool name for a recognized provider message."""
    for keywords, failure_type in failure_types:
        if any(keyword in message for keyword in keywords):
            return failure_type
    return None


def _normalize_exception_type(exc_type: str) -> str:
    """Convert provider exception names to stable snake_case pool names."""
    acronym_split = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", exc_type)
    word_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", acronym_split)
    return word_split.lower() or "retryable_error"


def _is_retryable_exception(exc: Exception) -> Tuple[bool, str]:
    """Check if exception is retryable."""
    exc_type = type(exc).__name__
    exc_message = str(exc).lower()

    if isinstance(exc, ContentFilterLLMResponseError) or "content_filter" in exc_message:
        return False, "Non-retryable content filter refusal"

    if isinstance(exc, TruncatedLLMResponseError):
        if (
            exc.max_tokens is not None
            and exc.max_tokens >= LLM_TRUNCATION_MAX_TOKENS
        ):
            return False, (
                "Truncation retry limit reached; increase the request's "
                "max_tokens or LLM_TRUNCATION_MAX_TOKENS"
            )
        return True, "Response reached the output token limit"

    if isinstance(exc, RetryableLLMAPIError):
        return True, f"Retryable LLM response failure: {exc_type}"

    status_code = _get_status_code(exc)
    if status_code is not None:
        if status_code in {408, 409, 429} or 500 <= status_code < 600:
            return True, f"Retryable HTTP status: {status_code}"
        if 400 <= status_code < 500:
            return False, f"Non-retryable HTTP status: {status_code}"

    if exc_type in _RETRYABLE_EXCEPTION_TYPES:
        return True, f"Retryable exception type: {exc_type}"

    # Check by exception message (compatibility)
    message_failure_type = _get_message_failure_type(
        exc_message,
        _RETRYABLE_MESSAGE_FAILURE_TYPES,
    )
    if message_failure_type:
        return True, f"Contains retryable failure type: {message_failure_type}"

    for status_code in (408, 409, 429, *range(500, 600)):
        if re.search(rf"(?<!\d){status_code}(?!\d)", exc_message):
            return True, f"Contains retryable HTTP status: {status_code}"

    # Non-retryable exceptions
    non_retryable_keywords = [
        "authentication",
        "invalid api key",
        "invalid_api_key",
        "unauthorized",
        "401",
        "invalid request",
        "bad request",
        "400",
        "context_length_exceeded",
        "maximum context length",
    ]

    for keyword in non_retryable_keywords:
        if keyword in exc_message:
            return False, f"Non-retryable exception: {keyword}"

    if isinstance(exc, LLMAPIError):
        return False, f"Non-retryable LLM API failure: {exc_type}"

    # Default: don't retry unknown exceptions
    return False, f"Unknown exception type: {exc_type}"


def _get_retry_failure_type(exc: Exception) -> str:
    """Normalize retryable failures into independent retry-budget pools."""
    if isinstance(exc, TruncatedLLMResponseError):
        return "truncated_response"
    if isinstance(exc, EmptyLLMResponseError):
        return "empty_response"
    if isinstance(exc, InvalidLLMResponseError):
        return "invalid_response"

    status_code = _get_status_code(exc)
    if status_code is not None:
        return f"http_{status_code}"

    exc_type = type(exc).__name__
    message = str(exc).lower()
    for code in (408, 409, 429, *range(500, 600)):
        if re.search(rf"(?<!\d){code}(?!\d)", message):
            return f"http_{code}"

    if exc_type in _RETRYABLE_EXCEPTION_TYPES:
        return _normalize_exception_type(exc_type)

    message_failure_type = _get_message_failure_type(
        message,
        (
            *_RETRYABLE_MESSAGE_FAILURE_TYPES,
            *_AI_STUDIO_KEY_FAILURE_TYPES,
            *_VERTEX_CREDENTIAL_FAILURE_TYPES,
        ),
    )
    if message_failure_type:
        return message_failure_type

    if exc_type != "Exception":
        return _normalize_exception_type(exc_type)

    return "retryable_error"


def _get_retry_delay(min_delay: float, max_delay: float) -> float:
    """Get retry delay with jitter (random delay between min and max)."""
    import random
    return random.uniform(min_delay, max_delay)


def _get_exponential_retry_delay(
    attempt: int,
    initial_delay: float = LLM_RETRY_INITIAL_DELAY,
    max_delay: float = LLM_RETRY_MAX_DELAY,
) -> float:
    """Double the retry delay for each failure without exceeding the cap."""
    max_delay = min(max(max_delay, 0.0), LLM_RETRY_DELAY_CAP_SECONDS)
    delay = min(max(initial_delay, 0.0), max_delay)
    for _ in range(max(attempt - 1, 0)):
        if delay >= max_delay:
            break
        delay = min(delay * 2, max_delay)
    return delay


def _record_untracked_failure_duration(
    tracker: LLMUsageTracker,
    failure_duration_before: float,
    started_at: float,
) -> None:
    """Record elapsed failure time unless an inner client already measured it."""
    if tracker.current_failure_duration() == failure_duration_before:
        tracker.record_failure_duration(time.perf_counter() - started_at)


def _sleep_after_failure(delay: float) -> None:
    """Sleep before a retry and account for the actual failure-induced wait."""
    started_at = time.perf_counter()
    try:
        time.sleep(delay)
    finally:
        get_usage_tracker().record_failure_duration(time.perf_counter() - started_at)


def _increase_truncation_token_limit(
    args: tuple,
    kwargs: Dict[str, Any],
    exc: TruncatedLLMResponseError,
) -> Tuple[tuple, Dict[str, Any], Optional[int]]:
    """Increase max tokens for the next retry after a truncated response."""
    if not args or not hasattr(args[0], "max_tokens"):
        return args, kwargs, None
    current_limit = exc.max_tokens
    if current_limit is None or current_limit <= 0:
        return args, kwargs, None
    next_limit = min(current_limit * 2, LLM_TRUNCATION_MAX_TOKENS)
    if next_limit <= current_limit:
        return args, kwargs, None

    retry_kwargs = dict(kwargs)
    if len(args) >= 3 and args[2] is not None:
        retry_args = (*args[:2], next_limit, *args[3:])
    else:
        retry_args = args
        retry_kwargs["max_tokens"] = next_limit
    return retry_args, retry_kwargs, next_limit


def _log_retry_attempt(
    attempt: int,
    max_retries: int,
    delay: float,
    exc: Exception,
    reason: str,
    failure_type: Optional[str] = None,
) -> None:
    """Log retry attempt."""
    attempt_label = f"{failure_type} attempt" if failure_type else "attempt"
    logger.warning(
        f"API call failed ({attempt_label} {attempt}/{max_retries}): "
        f"{type(exc).__name__}: {truncate_error_message(exc)}\n"
        f"Reason: {reason}\n"
        f"Will retry in {delay:.1f} seconds..."
    )


def _get_ai_studio_provider_message(exc: Exception) -> str:
    """Extract the provider message without the SDK's status wrapper."""
    raw_message = getattr(exc, "message", None)
    if not isinstance(raw_message, str) or not raw_message.strip():
        raw_message = str(exc)
    payload_message = re.search(
        r"['\"]message['\"]\s*:\s*['\"](.*?)['\"]\s*(?:[,}])",
        raw_message,
        flags=re.DOTALL,
    )
    if payload_message:
        raw_message = payload_message.group(1)
    return " ".join(raw_message.split())


def _format_rotation_error(exc: Exception) -> str:
    """Return a bounded, single-line provider message for rotation logs."""
    message = re.sub(r"https?://\S+", "", _get_ai_studio_provider_message(exc)).strip()
    if len(message) > AI_STUDIO_ROTATION_ERROR_MAX_LENGTH:
        return message[: AI_STUDIO_ROTATION_ERROR_MAX_LENGTH - 3] + "..."
    return message or "request failed"


def _resolve_ai_studio_max_rotation_rounds(value: Optional[int] = None) -> int:
    """Return a valid per-call AI Studio key-pool rotation limit."""
    raw_value = (
        os.environ.get("GOOGLE_AI_STUDIO_MAX_ROTATION_ROUNDS", "1")
        if value is None
        else value
    )
    try:
        rounds = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "GOOGLE_AI_STUDIO_MAX_ROTATION_ROUNDS must be -1 or a positive integer"
        ) from exc
    if rounds == -1 or rounds >= 1:
        return rounds
    raise ValueError(
        "GOOGLE_AI_STUDIO_MAX_ROTATION_ROUNDS must be -1 or a positive integer"
    )


def _resolve_ai_studio_key_rotation_mode(value: Optional[str] = None) -> str:
    """Return the configured AI Studio API key rotation strategy."""
    raw_value = (
        os.environ.get("GOOGLE_AI_STUDIO_KEY_ROTATION_MODE", "sequential")
        if value is None
        else value
    )
    mode = str(raw_value).strip().lower().replace("-", "_")
    if mode in AI_STUDIO_KEY_ROTATION_MODES:
        return mode
    supported_modes = ", ".join(sorted(AI_STUDIO_KEY_ROTATION_MODES))
    raise ValueError(
        "GOOGLE_AI_STUDIO_KEY_ROTATION_MODE must be one of: "
        f"{supported_modes}"
    )


def _resolve_ai_studio_round_robin_calls_per_key(
    value: Optional[int] = None,
) -> int:
    """Return the positive successful-call limit for one AI Studio key."""
    raw_value = (
        os.environ.get("GOOGLE_AI_STUDIO_ROUND_ROBIN_CALLS_PER_KEY", "1")
        if value is None
        else value
    )
    try:
        calls_per_key = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "GOOGLE_AI_STUDIO_ROUND_ROBIN_CALLS_PER_KEY must be a positive integer"
        ) from exc
    if calls_per_key >= 1:
        return calls_per_key
    raise ValueError(
        "GOOGLE_AI_STUDIO_ROUND_ROBIN_CALLS_PER_KEY must be a positive integer"
    )


def _resolve_ai_studio_resource_exhausted_retries(
    value: Optional[int] = None,
) -> int:
    """Return the retry count for generic AI Studio resource-exhausted 429s."""
    raw_value = (
        os.environ.get(
            "GOOGLE_AI_STUDIO_RESOURCE_EXHAUSTED_RETRIES",
            str(AI_STUDIO_RESOURCE_EXHAUSTED_RETRIES_DEFAULT),
        )
        if value is None
        else value
    )
    try:
        retries = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "GOOGLE_AI_STUDIO_RESOURCE_EXHAUSTED_RETRIES must be a non-negative integer"
        ) from exc
    if retries >= 0:
        return retries
    raise ValueError(
        "GOOGLE_AI_STUDIO_RESOURCE_EXHAUSTED_RETRIES must be a non-negative integer"
    )


def with_retry(
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_min_delay: float = DEFAULT_RETRY_MIN_DELAY,
    retry_max_delay: float = DEFAULT_RETRY_MAX_DELAY,
    exponential_backoff: bool = True,
):
    """Retry provider API calls using the shared policy.

    Args:
        max_retries: Maximum failures per normalized failure type.
        retry_min_delay: Initial exponential delay in seconds.
        retry_max_delay: Maximum delay in seconds, capped globally at 100.
        exponential_backoff: Double the delay after each failure, capped at max delay.

    Each normalized failure type has its own max_retries budget and backoff
    sequence. Exponential backoff is the default; callers may explicitly
    disable it to use random jitter between retry_min_delay and retry_max_delay.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # A local replay is resolved before any provider attempt is counted.
            preflight = (
                getattr(args[0], "_pre_retry_cache_lookup", None)
                if args and func.__name__ == "chat" else None
            )
            if preflight is not None:
                cached = preflight(*args[1:], **kwargs)
                if cached is not None:
                    return cached
            failure_counts: Dict[str, int] = {}
            total_attempts = 0
            logical_started_at = time.perf_counter() if preflight is not None else None
            failure_duration_started = get_usage_tracker().current_failure_duration()

            while True:
                tracker = get_usage_tracker()
                successful_calls_before = tracker.current_successful_calls()
                failure_duration_before = tracker.current_failure_duration()
                attempt_started_at = time.perf_counter()
                tracker.record_attempt()
                try:
                    result = func(*args, **kwargs)
                    if tracker.current_successful_calls() == successful_calls_before:
                        tracker.record_success_without_usage()
                    pending_cache = getattr(result, "_local_cache_pending", None)
                    if pending_cache is not None:
                        accounting = {
                            "attempted_calls": total_attempts + 1,
                            "failed_attempts": total_attempts,
                            "retry_count": sum(failure_counts.values()),
                            "failure_duration_seconds": max(
                                tracker.current_failure_duration() - failure_duration_started, 0.0
                            ),
                            "logical_wall_time_seconds": (
                                max(time.perf_counter() - logical_started_at, 0.0)
                                if logical_started_at is not None else 0.0
                            ),
                        }
                        client = args[0]
                        client._save_local_cache_response(
                            pending_cache["params"], result, pending_cache["raw_response"],
                            accounting, validator=pending_cache.get("validator"),
                        )
                        del result._local_cache_pending
                    return result
                except Exception as exc:
                    tracker.record_failure()
                    _record_untracked_failure_duration(
                        tracker,
                        failure_duration_before,
                        attempt_started_at,
                    )
                    total_attempts += 1
                    is_retryable, reason = _is_retryable_exception(exc)

                    if not is_retryable:
                        # Non-retryable exception, raise immediately
                        logger.error(
                            f"API call failed (non-retryable): {type(exc).__name__}: {truncate_error_message(exc)}; "
                            f"Reason: {reason}"
                        )
                        raise

                    failure_type = _get_retry_failure_type(exc)
                    failure_attempt = failure_counts.get(failure_type, 0) + 1
                    failure_counts[failure_type] = failure_attempt
                    if failure_attempt >= max_retries:
                        logger.error(
                            f"API call retry exhausted for {failure_type} "
                            f"({failure_attempt}/{max_retries}, "
                            f"{total_attempts} total attempts): "
                            f"{type(exc).__name__}: {truncate_error_message(exc)}"
                        )
                        raise LLMRetryExhaustedError(
                            f"API call still failed after {max_retries} "
                            f"{failure_type} failures",
                            last_exception=exc,
                            attempts=total_attempts,
                            failure_type=failure_type,
                            retry_counts=failure_counts,
                        ) from exc

                    if isinstance(exc, TruncatedLLMResponseError):
                        args, kwargs, next_limit = _increase_truncation_token_limit(
                            args,
                            kwargs,
                            exc,
                        )
                        if next_limit is not None:
                            logger.warning(
                                "Retrying truncated response with max_tokens=%d.",
                                next_limit,
                            )

                    if exponential_backoff:
                        delay = _get_exponential_retry_delay(
                            failure_attempt,
                            retry_min_delay,
                            min(retry_max_delay, LLM_RETRY_DELAY_CAP_SECONDS),
                        )
                    else:
                        delay = _get_retry_delay(retry_min_delay, retry_max_delay)
                    _log_retry_attempt(
                        failure_attempt,
                        max_retries,
                        delay,
                        exc,
                        reason,
                        failure_type=failure_type,
                    )
                    tracker.record_retry()
                    _sleep_after_failure(delay)

        return wrapper
    return decorator


@with_retry()
def run_with_llm_retry(operation, *args, **kwargs):
    """Run a raw provider SDK call with the shared retry policy."""
    return operation(*args, **kwargs)


def run_with_gemini_retry(operation, *args, **kwargs):
    """Backward-compatible alias for raw Gemini SDK callers."""
    return run_with_llm_retry(operation, *args, **kwargs)


def is_vertex_gemini_provider(provider: Optional[str]) -> bool:
    """Return whether a provider uses service-account-backed Vertex Gemini."""
    return bool(provider and provider.lower() == VERTEX_GEMINI_PROVIDER)


def is_google_ai_studio_provider(provider: Optional[str]) -> bool:
    """Return whether a provider uses the API-key-backed Gemini Developer API."""
    return bool(provider and provider.lower() == GOOGLE_AI_STUDIO_PROVIDER)


def is_hybrid_gemini_provider(provider: Optional[str]) -> bool:
    """Return whether a provider rotates between Vertex and AI Studio."""
    return bool(provider and provider.lower() == HYBRID_GEMINI_PROVIDER)


def is_vertex_batch_provider(provider: Optional[str]) -> bool:
    """Return whether batch requests can be pinned to Vertex AI."""
    return is_vertex_gemini_provider(provider) or is_hybrid_gemini_provider(provider)


def is_openrouter_batch_provider(provider: Optional[str]) -> bool:
    """Return whether batch requests can use OpenRouter's Batch API."""
    return bool(provider and provider.lower() == "openrouter")


def is_batch_provider(provider: Optional[str]) -> bool:
    """Return whether the provider has a repository batch transport."""
    return (
        is_vertex_batch_provider(provider)
        or is_openrouter_batch_provider(provider)
        or bool(provider and provider.lower() == "openai")
    )


def is_gemini_provider(provider: Optional[str]) -> bool:
    """Return whether a provider is any supported Gemini transport."""
    return bool(provider and provider.lower() in GEMINI_PROVIDERS)


def _usage_value(usage: Any, *names: str) -> int:
    """Read one integer token field from an SDK object or JSON dictionary."""
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if value is not None:
            try:
                return max(int(value), 0)
            except (TypeError, ValueError):
                return 0
    return 0


def extract_usage_token_counts(usage: Any) -> Tuple[int, int, int, int]:
    """Normalize provider usage into input, total output, visible, and thinking tokens.

    OpenAI-compatible APIs report reasoning in ``completion_tokens_details``;
    Gemini reports it as ``thoughts_token_count``. Providers without either
    field retain their aggregate output as visible output.
    """
    if not usage:
        return 0, 0, 0, 0

    input_tokens = _usage_value(
        usage,
        "prompt_tokens",
        "input_tokens",
        "prompt_token_count",
        "promptTokenCount",
    )
    output_tokens = _usage_value(
        usage,
        "completion_tokens",
        "output_tokens",
        "candidates_token_count",
        "candidatesTokenCount",
    )
    details = None
    for name in ("completion_tokens_details", "completionTokensDetails"):
        details = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if details is not None:
            break
    thinking_tokens = _usage_value(
        details,
        "reasoning_tokens",
        "thinking_tokens",
        "reasoningTokenCount",
        "thinkingTokenCount",
    ) if details is not None else _usage_value(
        usage,
        "reasoning_tokens",
        "thinking_tokens",
        "thoughts_token_count",
        "thoughtsTokenCount",
        "reasoningTokenCount",
        "thinkingTokenCount",
    )
    thinking_tokens = min(thinking_tokens, output_tokens)
    return input_tokens, output_tokens, output_tokens - thinking_tokens, thinking_tokens


def extract_provider_cache_token_counts(usage: Any) -> Tuple[int, int]:
    """Return provider cached input/read and cache-write tokens, if reported."""
    if not usage:
        return 0, 0
    details = (
        usage.get("prompt_tokens_details") if isinstance(usage, dict)
        else getattr(usage, "prompt_tokens_details", None)
    )
    if details is None:
        details = (
            usage.get("input_tokens_details") if isinstance(usage, dict)
            else getattr(usage, "input_tokens_details", None)
        )
    cached = _usage_value(
        details, "cached_tokens", "cached_read_tokens", "cached_input_tokens", "cache_read_tokens"
    )
    written = _usage_value(
        details, "cache_write_tokens", "cached_write_tokens", "cached_creation_tokens"
    )
    return cached, written


def build_prompt_cache_key(
    provider: str, model: str, operation: str, messages: List[Dict[str, str]]
) -> str:
    """Group requests by stable prefix without exposing prompt text."""
    system_messages = [
        message for message in messages if message.get("role") in {"system", "developer"}
    ]
    try:
        stable_hash = hashlib.sha256(canonical_json(system_messages).encode("utf-8")).hexdigest()[:16]
    except (TypeError, ValueError):
        stable_hash = "none"
    model_hash = hashlib.sha256(str(model).encode("utf-8")).hexdigest()[:12]
    operation_hash = hashlib.sha256(str(operation).encode("utf-8")).hexdigest()[:12]
    return f"mmb:v1:{provider}:{model_hash}:{operation_hash}:{stable_hash}"


def extract_text_content(content: Any) -> str:
    """Extract plain text from string, list of content parts, or structured response content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: List[str] = []
        for item in content:
            if item is None:
                continue
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, (list, tuple)):
                parts.append(extract_text_content(item))
            elif isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type in ("thinking", "reasoning"):
                    continue
                if item.get("text") is not None:
                    parts.append(str(item["text"]))
                elif item.get("content") is not None:
                    parts.append(extract_text_content(item["content"]))
            elif hasattr(item, "text"):
                item_type = str(getattr(item, "type", "")).lower()
                if item_type in ("thinking", "reasoning"):
                    continue
                text_val = getattr(item, "text", None)
                if text_val is not None:
                    parts.append(str(text_val))
            elif hasattr(item, "content"):
                item_type = str(getattr(item, "type", "")).lower()
                if item_type in ("thinking", "reasoning"):
                    continue
                content_val = getattr(item, "content", None)
                if content_val is not None:
                    parts.append(extract_text_content(content_val))
            elif isinstance(item, (int, float)):
                parts.append(str(item))
        return "".join(parts)
    if isinstance(content, dict):
        if str(content.get("type", "")).lower() in ("thinking", "reasoning"):
            return ""
        if content.get("text") is not None:
            return str(content["text"])
        if content.get("content") is not None:
            return extract_text_content(content["content"])
        return str(content)
    if hasattr(content, "text"):
        if str(getattr(content, "type", "")).lower() in ("thinking", "reasoning"):
            return ""
        text_val = getattr(content, "text", None)
        if text_val is not None:
            return str(text_val)
    if hasattr(content, "content"):
        if str(getattr(content, "type", "")).lower() in ("thinking", "reasoning"):
            return ""
        content_val = getattr(content, "content", None)
        if content_val is not None:
            return extract_text_content(content_val)
    return str(content)


def extract_reasoning_content(message: Any = None, content: Any = None) -> Optional[str]:
    """Extract reasoning or thinking content from message attributes or content parts."""
    if message is not None:
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        if reasoning:
            return str(reasoning) if not isinstance(reasoning, str) else reasoning
    raw_content = content if content is not None else (getattr(message, "content", None) if message is not None else None)
    if isinstance(raw_content, (list, tuple)):
        reasoning_parts = []
        for item in raw_content:
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).lower()
                if item_type in ("thinking", "reasoning"):
                    val = item.get("thinking") or item.get("reasoning") or item.get("text")
                    if val:
                        reasoning_parts.append(str(val))
            elif hasattr(item, "type"):
                item_type = str(getattr(item, "type", "")).lower()
                if item_type in ("thinking", "reasoning"):
                    val = getattr(item, "thinking", None) or getattr(item, "reasoning", None) or getattr(item, "text", None)
                    if val:
                        reasoning_parts.append(str(val))
        if reasoning_parts:
            return "".join(reasoning_parts)
    return None


@dataclass
class LLMResponse:
    """LLM response result."""
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency: float = 0.0
    model: str = ""
    raw_response: Any = None
    visible_output_tokens: Optional[int] = None
    thinking_tokens: int = 0
    finish_reason: Optional[str] = None
    provider_cached_input_tokens: int = 0
    provider_cache_write_tokens: int = 0
    local_cache_hit: bool = False
    provider_service_tier: Optional[str] = None
    provider_cost_usd: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            self.content = extract_text_content(self.content)
        self.input_tokens = max(int(self.input_tokens or 0), 0)
        self.output_tokens = max(int(self.output_tokens or 0), 0)
        self.thinking_tokens = min(
            max(int(self.thinking_tokens or 0), 0), self.output_tokens
        )
        if self.visible_output_tokens is None:
            self.visible_output_tokens = self.output_tokens - self.thinking_tokens
        self.visible_output_tokens = min(
            max(int(self.visible_output_tokens or 0), 0),
            self.output_tokens - self.thinking_tokens,
        )


class BaseLLMClient:
    """LLM client base class."""

    def __init__(
        self,
        model: str,
        temperature: float = 1.0,
        max_tokens: int = 2000,
        reasoning_effort: Optional[Union[str, int]] = None,
        nim_thinking_enabled: Optional[bool] = None,
        nim_reasoning_budget: Optional[int] = None,
        think: Optional[bool] = None,
        service_tier: Optional[str] = None,
        local_cache: LocalCachePreference = None,
        **kwargs
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.nim_thinking_enabled = nim_thinking_enabled
        self.nim_reasoning_budget = nim_reasoning_budget
        self.think = think
        self.service_tier = service_tier
        self.local_cache = validate_local_cache_preference(local_cache)

        # Tokenizer (prefer local model, fallback to tiktoken)
        self._tokenizer: TokenizerProtocol = get_tokenizer(
            model_name=model,
            prefer_local=True,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """Send chat request."""
        raise NotImplementedError

    def count_tokens(self, text: str) -> int:
        """Count tokens."""
        return len(self._tokenizer.encode(text))

    def _use_max_completion_tokens(self) -> bool:
        """Check if should use max_completion_tokens param (new models)."""
        new_patterns = ["gpt-5", "o1-", "o3-"]
        return any(p in self.model.lower() for p in new_patterns)


def _summarize_log_text(value: Any, limit: int = 500) -> str:
    """Bound provider reasoning text before writing it to logs."""
    if value is None:
        return "<none>"
    text = str(value).replace("\n", "\\n")
    if len(text) > limit:
        return repr(text[:limit] + "...")
    return repr(text)


def _is_nim_nemotron_model(model: str) -> bool:
    """Return whether a model uses NIM Nemotron's Bifrost controls."""
    return str(model or "").lower().startswith("nim/nvidia/nemotron-")


class OpenAIClient(BaseLLMClient):
    """OpenAI client."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs
    ):
        super().__init__(model, temperature, max_tokens, **kwargs)

        from openai import OpenAI
        import httpx
        import socket

        # Extended timeout for long-text generation (e.g. gist extraction)
        timeout = httpx.Timeout(
            timeout=LLM_REQUEST_TIMEOUT_SECONDS,
            connect=30.0,
            read=LLM_REQUEST_TIMEOUT_SECONDS,
            write=30.0,
        )

        # Minimal connection pooling - proxy connections are unreliable for keepalive
        limits = httpx.Limits(
            max_keepalive_connections=1,  # Minimal keepalive
            max_connections=5,
            keepalive_expiry=10.0,  # Very short expiry - proxy connections die fast
        )

        # Create transport with socket-level options for better dead connection detection
        transport = httpx.HTTPTransport(
            retries=0,  # We handle retries ourselves
            limits=limits,
            socket_options=[
                (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),  # Enable TCP keepalive
                (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10),  # Keepalive interval: 10s
                (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3),  # Max keepalive probes
            ]
        )

        http_client = httpx.Client(timeout=timeout, transport=transport)

        self.client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
            http_client=http_client,
        )

    def _cache_route(self) -> Tuple[str, str]:
        provider = "openrouter" if isinstance(self, OpenRouterClient) else "openai"
        fallback = "https://openrouter.ai/api/v1" if provider == "openrouter" else "https://api.openai.com/v1"
        return provider, endpoint_identity(getattr(self.client, "base_url", fallback))

    def _supports_prompt_cache_key(self) -> bool:
        override = os.environ.get("LLM_PROMPT_CACHE_KEY_ENABLED")
        if override is not None:
            return override.lower() in {"1", "true", "yes"}
        _, endpoint = self._cache_route()
        host = urlsplit(endpoint).hostname or ""
        return host in {"api.openai.com", "openrouter.ai"} or "bifrost" in host

    def _effective_chat_params(
        self, messages: List[Dict[str, str]], temperature: Optional[float],
        max_tokens: Optional[int], kwargs: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], int]:
        kwargs = dict(kwargs)
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
        }
        token_limit = max_tokens if max_tokens is not None else self.max_tokens
        if self._use_max_completion_tokens():
            params["max_completion_tokens"] = token_limit
        else:
            params["max_tokens"] = token_limit

        reasoning_effort = kwargs.pop("reasoning_effort", getattr(self, "reasoning_effort", None))
        service_tier = kwargs.pop("service_tier", getattr(self, "service_tier", None))
        if service_tier is not None:
            params["service_tier"] = service_tier
        if reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        think = kwargs.pop("think", getattr(self, "think", None))
        if think is not None:
            extra_body = dict(kwargs.pop("extra_body", {}) or {})
            extra_body["think"] = think
            extra_params = dict(extra_body.get("extra_params", {}) or {})
            extra_params["think"] = think
            extra_body["extra_params"] = extra_params
            kwargs["extra_body"] = extra_body
            extra_headers = dict(kwargs.pop("extra_headers", {}) or {})
            extra_headers["x-bf-passthrough-extra-params"] = "true"
            kwargs["extra_headers"] = extra_headers
            if think is False and reasoning_effort is None:
                kwargs["reasoning_effort"] = "none"
        if _is_nim_nemotron_model(self.model) and (
            getattr(self, "nim_thinking_enabled", None) is not None
            or getattr(self, "nim_reasoning_budget", None) is not None
        ):
            extra_body = dict(kwargs.pop("extra_body", {}) or {})
            template_kwargs = dict(extra_body.get("chat_template_kwargs", {}) or {})
            if getattr(self, "nim_thinking_enabled", None) is not None:
                template_kwargs["enable_thinking"] = self.nim_thinking_enabled
            if template_kwargs:
                extra_body["chat_template_kwargs"] = template_kwargs
            if getattr(self, "nim_reasoning_budget", None) is not None:
                extra_body["reasoning_budget"] = self.nim_reasoning_budget
            params["extra_body"] = extra_body
            extra_headers = dict(kwargs.pop("extra_headers", {}) or {})
            extra_headers["x-bf-passthrough-extra-params"] = "true"
            params["extra_headers"] = extra_headers
        params.update(kwargs)
        if "prompt_cache_key" not in params and self._supports_prompt_cache_key():
            provider, _ = self._cache_route()
            params["prompt_cache_key"] = build_prompt_cache_key(
                provider, params["model"], get_usage_tracker().current_operation(), messages
            )
        return params, token_limit

    def _cache_request(self, params: Dict[str, Any]) -> Tuple[LLMResponseCache, str, str, str, str] | None:
        try:
            cache = LLMResponseCache.from_environment(getattr(self, "local_cache", None))
        except ValueError as exc:
            logger.warning("Local LLM cache disabled: %s", exc)
            return None
        if cache.mode == "off":
            return None
        provider, endpoint = self._cache_route()
        try:
            key, request_json = semantic_request(cache.namespace, provider, endpoint, params)
        except (TypeError, ValueError) as exc:
            logger.debug("Bypassing local LLM cache: %s", exc)
            return None
        return cache, key, request_json, provider, endpoint

    def _pre_retry_cache_lookup(
        self, messages: List[Dict[str, str]], temperature: Optional[float] = None,
        max_tokens: Optional[int] = None, **kwargs: Any,
    ) -> Optional[LLMResponse]:
        lookup_started = time.perf_counter()
        bypass = kwargs.pop("_local_cache_bypass", False)
        if bypass:
            return None
        validator = kwargs.pop("_local_cache_validator", None)
        params, _ = self._effective_chat_params(messages, temperature, max_tokens, kwargs)
        request = self._cache_request(params)
        if request is None:
            return None
        cache, key, _, _, _ = request
        if cache.mode == "refresh":
            return None
        try:
            record = cache.lookup(key)
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            logger.warning("Local LLM cache lookup failed: %s", type(exc).__name__)
            get_usage_tracker().exclude_cache_lookup(time.perf_counter() - lookup_started)
            return None
        if record is None:
            get_usage_tracker().record_local_miss(
                lookup_duration=time.perf_counter() - lookup_started,
            )
            return None
        original = record["normalized"]
        metadata = record.get("metadata") or {}
        if not local_cache_response_is_usable(
            original, raw_response=record.get("raw"), metadata=metadata,
        ):
            logger.warning("Local LLM cache record is invalid; using provider")
            get_usage_tracker().record_local_miss(
                lookup_duration=time.perf_counter() - lookup_started,
            )
            return None
        response_format = params.get("response_format")
        if (
            not self._accept_local_cache(original["content"], validator)
            or not self._structured_cache_content_is_valid(
                original["content"], response_format,
            )
        ):
            get_usage_tracker().record_local_miss(
                lookup_duration=time.perf_counter() - lookup_started,
            )
            return None
        response = LLMResponse(
            content=original["content"], model=original.get("model", self.model),
            raw_response=record["raw"], finish_reason=original.get("finish_reason"),
            input_tokens=original.get("input_tokens", 0),
            output_tokens=original.get("output_tokens", 0),
            visible_output_tokens=original.get("visible_output_tokens"),
            thinking_tokens=original.get("thinking_tokens", 0),
            latency=metadata.get("original_latency", original.get("latency", 0.0)),
            provider_cached_input_tokens=original.get("provider_cached_input_tokens", 0),
            provider_cache_write_tokens=original.get("provider_cache_write_tokens", 0),
            provider_service_tier=original.get("provider_service_tier"),
            provider_cost_usd=extract_provider_cost_usd(
                {"cost": original.get("provider_cost_usd")}
            ),
            local_cache_hit=True,
        )
        accounting = metadata.get("accounting") or {
            "attempted_calls": 1,
            "failed_attempts": 0,
            "retry_count": 0,
            "failure_duration_seconds": 0.0,
            "logical_wall_time_seconds": metadata.get("original_latency", response.latency),
        }
        get_usage_tracker().record_local_replay(
            response, accounting, time.perf_counter() - lookup_started,
        )
        return response

    @staticmethod
    def _accept_local_cache(content: str, validator: Any) -> bool:
        if validator is None:
            return True
        try:
            return bool(validator(content))
        except Exception:
            logger.debug("Local cache admission validator rejected response", exc_info=True)
            return False

    @staticmethod
    def _structured_cache_content_is_valid(content: str, response_format: Any) -> bool:
        format_type = response_format.get("type") if isinstance(response_format, dict) else None
        if format_type not in {"json_object", "json_schema"}:
            return True
        try:
            parsed_content = json.loads(content)
        except (TypeError, ValueError):
            return False
        return format_type != "json_object" or isinstance(parsed_content, dict)

    def _save_local_cache_response(
        self, params: Dict[str, Any], response: LLMResponse, raw_response: Any,
        accounting: Dict[str, Any], *, validator: Any = None,
    ) -> None:
        request = self._cache_request(params)
        if request is None:
            return
        cache, key, request_json, provider, endpoint = request
        if cache.mode not in {"read_write", "refresh"}:
            return
        cache_normalized = {
            "content": response.content,
            "finish_reason": response.finish_reason,
        }
        if not local_cache_response_is_usable(
            cache_normalized, raw_response=raw_response,
        ):
            return
        if not self._accept_local_cache(response.content, validator):
            return
        response_format = params.get("response_format")
        if not self._structured_cache_content_is_valid(response.content, response_format):
            logger.debug("Skipping local cache for malformed structured output")
            return
        normalized = {
            "content": response.content, "model": response.model,
            "finish_reason": response.finish_reason,
            "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
            "visible_output_tokens": response.visible_output_tokens,
            "thinking_tokens": response.thinking_tokens,
            "provider_cached_input_tokens": response.provider_cached_input_tokens,
            "provider_cache_write_tokens": response.provider_cache_write_tokens,
            "provider_service_tier": response.provider_service_tier,
            "provider_cost_usd": response.provider_cost_usd,
            "latency": response.latency,
        }
        metadata = {
            "operation": get_usage_tracker().current_operation(),
            "phase": get_usage_tracker().current_phase(),
            "original_latency": response.latency,
            "original_input_tokens": response.input_tokens,
            "original_output_tokens": response.output_tokens,
            "original_visible_output_tokens": response.visible_output_tokens,
            "original_thinking_tokens": response.thinking_tokens,
            "original_provider_cached_input_tokens": response.provider_cached_input_tokens,
            "original_provider_cache_write_tokens": response.provider_cache_write_tokens,
            "original_provider_service_tier": response.provider_service_tier,
            "original_provider_cost_usd": response.provider_cost_usd,
            "finish_reason": response.finish_reason,
            "requested_model": params["model"],
            "response_model": str(getattr(raw_response, "model", "") or ""),
            "accounting": accounting,
            "cache_schema_version": 1,
        }
        try:
            cache.save(key, request_json, provider, str(params["model"]), endpoint,
                       raw_response, normalized, metadata)
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            logger.warning("Local LLM cache write skipped: %s", type(exc).__name__)

    @with_retry()
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        start_time = time.time()
        local_cache_bypass = bool(kwargs.pop("_local_cache_bypass", False))
        validator = kwargs.pop("_local_cache_validator", None)
        params, token_limit = self._effective_chat_params(messages, temperature, max_tokens, kwargs)

        response = self.client.chat.completions.create(**params)
        latency = time.time() - start_time

        message = response.choices[0].message
        content = extract_text_content(message.content)
        finish_reason = response.choices[0].finish_reason
        refusal = getattr(message, "refusal", None)
        if refusal is None and isinstance(message.content, (list, tuple)):
            for part in message.content:
                if isinstance(part, dict) and part.get("type") == "refusal":
                    refusal = part.get("refusal")
                elif getattr(part, "type", None) == "refusal":
                    refusal = getattr(part, "refusal", None)
                if refusal:
                    break

        reasoning = getattr(message, "reasoning", None)
        reasoning_content = getattr(message, "reasoning_content", None)
        if reasoning_content is None:
            reasoning_content = extract_reasoning_content(message, message.content)
        logger.debug(
            "OpenAI response metadata: finish_reason=%r, message.reasoning=%s, "
            "message.reasoning_content=%s",
            finish_reason,
            _summarize_log_text(reasoning),
            _summarize_log_text(reasoning_content),
        )

        if str(finish_reason or "").lower() in {"length", "max_tokens"}:
            content_present = bool(content.strip())
            logger.warning(
                "OpenAI response truncated: finish_reason=%r, max_tokens=%s, "
                "visible_content_present=%s, message.reasoning=%s, "
                "message.reasoning_content=%s, model=%s",
                finish_reason,
                token_limit,
                content_present,
                _summarize_log_text(reasoning),
                _summarize_log_text(reasoning_content),
                self.model,
            )
            raise TruncatedLLMResponseError(
                "OpenAI response reached its output token limit "
                f"(finish_reason={finish_reason}, max_tokens={token_limit}, "
                f"model={self.model}, visible_content_present={content_present}).",
                max_tokens=token_limit,
            )

        if str(finish_reason or "").lower() == "content_filter":
            logger.warning(
                "OpenAI response refused by content filter: finish_reason=%r, refusal=%r, model=%s",
                finish_reason,
                refusal,
                self.model,
            )
            raise ContentFilterLLMResponseError(
                "OpenAI returned empty response due to content filter "
                f"(finish_reason={finish_reason}, refusal={refusal}, model={self.model})."
            )

        if not content.strip():
            raise EmptyLLMResponseError(
                "OpenAI returned an empty response "
                f"(finish_reason={finish_reason}, refusal={refusal}, model={self.model})."
            )

        input_tokens, output_tokens, visible_output_tokens, thinking_tokens = (
            extract_usage_token_counts(getattr(response, "usage", None))
        )
        provider_cached_input_tokens, provider_cache_write_tokens = (
            extract_provider_cache_token_counts(getattr(response, "usage", None))
        )
        llm_response = LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
            latency=latency,
            model=self.model,
            raw_response=response,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            provider_cached_input_tokens=provider_cached_input_tokens,
            provider_cache_write_tokens=provider_cache_write_tokens,
            provider_service_tier=(response.get("service_tier") if isinstance(response, dict)
                                   else getattr(response, "service_tier", None)),
            provider_cost_usd=extract_provider_cost_usd(getattr(response, "usage", None)),
        )
        get_usage_tracker().record(llm_response)
        if not local_cache_bypass:
            llm_response._local_cache_pending = {
                "params": params,
                "raw_response": response,
                "validator": validator,
            }
        return llm_response


class OpenRouterClient(OpenAIClient):
    """OpenAI-compatible client for OpenRouter."""

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider_routing: Optional[Dict[str, Any]] = None,
        service_tier: Optional[str] = None,
        **kwargs,
    ):
        self.provider_routing = (
            dict(provider_routing) if provider_routing is not None else None
        )
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY"),
            base_url=(
                base_url
                or os.environ.get("OPENROUTER_BASE_URL")
                or "https://openrouter.ai/api/v1"
            ),
            service_tier=service_tier,
            **kwargs,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        provider_routing = kwargs.pop("provider_routing", self.provider_routing)
        service_tier = kwargs.pop("service_tier", self.service_tier)
        reasoning_effort = kwargs.pop("reasoning_effort", getattr(self, "reasoning_effort", None))
        extra_body = dict(kwargs.pop("extra_body", {}) or {})
        if provider_routing is not None:
            extra_body.setdefault("provider", provider_routing)
        if service_tier is not None:
            kwargs["service_tier"] = service_tier
        if reasoning_effort is not None:
            reasoning = dict(extra_body.get("reasoning", {}) or {})
            reasoning.setdefault("effort", reasoning_effort)
            extra_body["reasoning"] = reasoning
        if extra_body:
            kwargs["extra_body"] = extra_body
        return super().chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

class ModalModelNotReadyError(TimeoutError):
    """Raised when a Modal endpoint does not advertise the requested model."""

class OpenAIModelReadinessGate:
    """Wait once for an OpenAI-compatible server to advertise a model."""

    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model
        self._ready = False
        self._lock = threading.Lock()

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        try:
            return max(float(os.environ.get(name, default)), 0.0)
        except (TypeError, ValueError):
            return default

    def wait(self) -> None:
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return

            timeout = self._env_float("MODAL_READY_TIMEOUT_SECONDS", 20 * 60)
            poll_interval = self._env_float("MODAL_READY_POLL_SECONDS", 5.0)
            deadline = time.monotonic() + timeout
            last_status = "the endpoint has not responded"
            logger.info(
                "Waiting for Modal model %s to become ready (timeout %.0fs)",
                self.model,
                timeout,
            )
            while True:
                try:
                    response = self.client.models.list()
                    model_ids = {
                        str(item.id)
                        for item in getattr(response, "data", [])
                        if getattr(item, "id", None)
                    }
                    if self.model in model_ids:
                        self._ready = True
                        logger.info("Modal model %s is ready", self.model)
                        return
                    last_status = (
                        "available models: " + ", ".join(sorted(model_ids))
                        if model_ids
                        else "the endpoint returned no models"
                    )
                except Exception as exc:
                    status_code = _get_status_code(exc)
                    status_context = (
                        f" (HTTP {status_code})" if status_code is not None else ""
                    )
                    last_status = (
                        f"{type(exc).__name__}{status_context}: "
                        f"{truncate_error_message(exc)}"
                    )
                    retryable, _ = _is_retryable_exception(exc)
                    if (
                        status_code is not None
                        and 400 <= status_code < 500
                        and not retryable
                    ):
                        raise ModalModelNotReadyError(
                            f"Modal model {self.model!r} readiness check failed "
                            f"with a non-retryable error ({last_status})"
                        ) from exc

                if time.monotonic() >= deadline:
                    raise ModalModelNotReadyError(
                        f"Modal model {self.model!r} was not ready after "
                        f"{timeout:.0f}s ({last_status})"
                    )
                time.sleep(min(poll_interval, max(deadline - time.monotonic(), 0.0)))

class ModalClient(OpenAIClient):
    """OpenAI-compatible client for a Modal-hosted vLLM server."""

    def __init__(
        self,
        model: str = "Qwen3-30B-A3B-Instruct-2507-AWQ",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ):
        resolved_api_key = (
            api_key
            or os.environ.get("MODAL_API_KEY")
            or os.environ.get("MODAL_PROXY_TOKEN")
        )
        resolved_base_url = base_url or os.environ.get("MODAL_BASE_URL")
        if not resolved_api_key:
            raise ValueError(
                "Modal provider requires MODAL_API_KEY or MODAL_PROXY_TOKEN"
            )
        if not resolved_base_url:
            raise ValueError("Modal provider requires MODAL_BASE_URL")

        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            **kwargs,
        )
        self._readiness_gate = OpenAIModelReadinessGate(self.client, self.model)

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        self._readiness_gate.wait()
        return super().chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )


class AzureOpenAIClient(BaseLLMClient):
    """Azure OpenAI client."""

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        api_version: str = "2024-02-01",
        deployment: Optional[str] = None,
        **kwargs
    ):
        super().__init__(model, temperature, max_tokens, **kwargs)

        from openai import AzureOpenAI

        self.deployment = deployment or model
        self.client = AzureOpenAI(
            api_key=api_key or os.environ.get("AZURE_OPENAI_API_KEY"),
            azure_endpoint=endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT"),
            api_version=api_version,
        )

    @with_retry()
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        start_time = time.time()

        params = {
            "model": self.deployment,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
        }

        token_limit = max_tokens if max_tokens is not None else self.max_tokens
        if self._use_max_completion_tokens():
            params["max_completion_tokens"] = token_limit
        else:
            params["max_tokens"] = token_limit

        reasoning_effort = kwargs.pop("reasoning_effort", getattr(self, "reasoning_effort", None))
        if reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        think = kwargs.pop("think", getattr(self, "think", None))
        if think is not None:
            extra_body = dict(kwargs.pop("extra_body", {}) or {})
            extra_body["think"] = think
            extra_params = dict(extra_body.get("extra_params", {}) or {})
            extra_params["think"] = think
            extra_body["extra_params"] = extra_params
            kwargs["extra_body"] = extra_body
            extra_headers = dict(kwargs.pop("extra_headers", {}) or {})
            extra_headers["x-bf-passthrough-extra-params"] = "true"
            kwargs["extra_headers"] = extra_headers
            if think is False and reasoning_effort is None:
                kwargs["reasoning_effort"] = "none"
        params.update(kwargs)

        response = self.client.chat.completions.create(**params)
        latency = time.time() - start_time

        message = response.choices[0].message
        content = extract_text_content(message.content)
        finish_reason = response.choices[0].finish_reason
        refusal = getattr(message, "refusal", None)
        if refusal is None and isinstance(message.content, (list, tuple)):
            for part in message.content:
                if isinstance(part, dict) and part.get("type") == "refusal":
                    refusal = part.get("refusal")
                elif getattr(part, "type", None) == "refusal":
                    refusal = getattr(part, "refusal", None)
                if refusal:
                    break

        reasoning = getattr(message, "reasoning", None)
        reasoning_content = getattr(message, "reasoning_content", None)
        if reasoning_content is None:
            reasoning_content = extract_reasoning_content(message, message.content)

        if not content.strip():
            raise EmptyLLMResponseError(
                "Azure OpenAI returned an empty response "
                f"(finish_reason={finish_reason}, refusal={refusal}, model={self.deployment})."
            )

        input_tokens, output_tokens, visible_output_tokens, thinking_tokens = (
            extract_usage_token_counts(getattr(response, "usage", None))
        )
        llm_response = LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
            latency=latency,
            model=self.deployment,
            raw_response=response,
        )
        get_usage_tracker().record(llm_response)
        return llm_response


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude client."""

    def __init__(
        self,
        model: str = "claude-3-sonnet-20240229",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        api_key: Optional[str] = None,
        **kwargs
    ):
        super().__init__(model, temperature, max_tokens, **kwargs)

        import anthropic

        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
        )

    @with_retry()
    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        start_time = time.time()

        # Separate system message
        system_content = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                chat_messages.append(msg)

        params = {
            "model": self.model,
            "messages": chat_messages,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
        }
        if system_content:
            params["system"] = system_content

        reasoning_effort = kwargs.pop("reasoning_effort", getattr(self, "reasoning_effort", None))
        output_config = dict(kwargs.pop("output_config", {}) or {})
        if reasoning_effort is not None:
            output_config.setdefault("effort", reasoning_effort)
        if output_config:
            params["output_config"] = output_config
        params.update(kwargs)

        response = self.client.messages.create(**params)
        latency = time.time() - start_time

        content = extract_text_content(response.content)
        if not content.strip():
            raise EmptyLLMResponseError(
                f"Anthropic returned an empty response (model={self.model})."
            )

        input_tokens, output_tokens, visible_output_tokens, thinking_tokens = (
            extract_usage_token_counts(getattr(response, "usage", None))
        )
        llm_response = LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
            latency=latency,
            model=self.model,
            raw_response=response,
        )
        get_usage_tracker().record(llm_response)
        return llm_response


class BaseGeminiClient(BaseLLMClient):
    """Shared request and response handling for both Google Gemini transports."""

    def _chat_once(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        client: Any = None,
        **kwargs,
    ) -> LLMResponse:
        from google.genai import types

        start_time = time.time()
        attempt_started_at = time.perf_counter()
        system_messages = []
        contents = []
        for message in messages:
            role = message.get("role")
            content = message.get("content", "")
            if role == "system":
                system_messages.append(content)
                continue
            if role not in ("user", "assistant"):
                raise ValueError(f"Unsupported Gemini message role: {role}")
            contents.append(
                types.Content(
                    role="model" if role == "assistant" else "user",
                    parts=[types.Part.from_text(text=content)],
                )
            )

        if not contents:
            raise ValueError("Gemini requires at least one user or assistant message.")

        config = {
            "max_output_tokens": max_tokens if max_tokens is not None else self.max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
        }
        if system_messages:
            config["system_instruction"] = "\n\n".join(system_messages)

        # Translate OpenAI's JSON-object marker for this provider.
        response_format = kwargs.pop("response_format", None)
        expects_json = bool(response_format and response_format.get("type") == "json_object")
        if expects_json:
            config["response_mime_type"] = "application/json"

        for key in ("top_p", "top_k", "seed", "response_mime_type", "response_json_schema"):
            if key in kwargs:
                config[key] = kwargs.pop(key)

        # Gemini 3 exposes named thinking levels; Gemini 2.5 exposes an integer
        # thinking budget.  Keep the generic setting provider-neutral while
        # rejecting combinations that the selected Gemini family cannot use.
        thinking_config = kwargs.pop("thinking_config", None)
        thinking_budget = kwargs.pop("thinking_budget", None)
        thinking_level = kwargs.pop("thinking_level", None)
        reasoning_effort = kwargs.pop("reasoning_effort", getattr(self, "reasoning_effort", None))
        if thinking_config is None and (thinking_budget is not None or thinking_level is not None):
            thinking_config = types.ThinkingConfig(
                thinkingBudget=thinking_budget,
                thinkingLevel=thinking_level,
            )
        if thinking_config is None and reasoning_effort is not None:
            model_name = self.model.lower()
            if isinstance(reasoning_effort, int) and not isinstance(reasoning_effort, bool):
                thinking_config = types.ThinkingConfig(thinkingBudget=reasoning_effort)
            elif isinstance(reasoning_effort, str) and "gemini-3" in model_name:
                level = reasoning_effort.strip().upper()
                valid_levels = {"MINIMAL", "LOW", "MEDIUM", "HIGH"}
                if level not in valid_levels:
                    raise ValueError(
                        "Gemini 3 reasoning_effort must be one of: minimal, low, medium, high"
                    )
                thinking_config = types.ThinkingConfig(
                    thinkingLevel=types.ThinkingLevel(level),
                )
            elif isinstance(reasoning_effort, str):
                raise ValueError(
                    "Gemini 2.5 reasoning_effort must be an integer thinking budget; "
                    "named effort levels require a Gemini 3 model."
                )
            else:
                raise TypeError("reasoning_effort must be a string or integer")
        if thinking_config is not None:
            config["thinking_config"] = thinking_config

        active_client = client or self.client
        tracker = get_usage_tracker()
        tracker.record_attempt()
        try:
            response = active_client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**config),
            )
        except Exception:
            tracker.record_failure()
            tracker.record_failure_duration(time.perf_counter() - attempt_started_at)
            raise
        latency = time.time() - start_time
        try:
            raw_text = getattr(response, "text", "") or ""
        except Exception:
            raw_text = ""
        content = extract_text_content(raw_text)
        if not content.strip():
            candidates = getattr(response, "candidates", None) or []
            finish_reason = str(getattr(candidates[0], "finish_reason", "")) if candidates else ""
            prompt_feedback = getattr(response, "prompt_feedback", None)
            block_reason = str(getattr(prompt_feedback, "block_reason", "") or "")
            is_blocked = block_reason and "UNSPECIFIED" not in block_reason.upper()
            if "SAFETY" in finish_reason.upper() or is_blocked:
                tracker.record_failure()
                tracker.record_failure_duration(time.perf_counter() - attempt_started_at)
                raise LLMAPIError(
                    "Gemini returned no text because the response was blocked "
                    f"(finish_reason={finish_reason or 'unknown'})."
                )
            tracker.record_failure()
            tracker.record_failure_duration(time.perf_counter() - attempt_started_at)
            raise EmptyGeminiResponseError(
                "Gemini returned an empty response without a blocking reason."
            )
        if expects_json:
            try:
                json.loads(content)
            except (json.JSONDecodeError, TypeError) as exc:
                tracker.record_failure()
                tracker.record_failure_duration(time.perf_counter() - attempt_started_at)
                raise InvalidLLMResponseError(
                    "Gemini returned malformed JSON for a structured response."
                ) from exc
        usage = getattr(response, "usage_metadata", None)
        input_tokens, output_tokens, visible_output_tokens, thinking_tokens = (
            extract_usage_token_counts(usage)
        )
        llm_response = LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            visible_output_tokens=visible_output_tokens,
            thinking_tokens=thinking_tokens,
            latency=latency,
            model=self.model,
            raw_response=response,
        )
        get_usage_tracker().record(llm_response)
        return llm_response


def get_google_service_account_files(
    service_account_files: Union[
        str,
        Path,
        Sequence[Union[str, Path]],
        None,
    ] = None,
) -> List[Path]:
    """Resolve ordered Vertex service-account paths relative to the project root."""
    configured = service_account_files
    if configured is None:
        configured = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE")

    if configured is None:
        raw_paths: List[Union[str, Path]] = ["service-account.json"]
    elif isinstance(configured, (str, Path)):
        raw_paths = [
            part.strip()
            for part in re.split(r"[,;\n]+", str(configured))
            if part.strip()
        ]
    else:
        raw_paths = list(configured)

    project_root = Path(__file__).resolve().parent.parent
    resolved_paths: List[Path] = []
    for raw_path in raw_paths:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = project_root / path
        path = path.resolve()
        if path not in resolved_paths:
            resolved_paths.append(path)

    if not resolved_paths:
        raise ValueError("At least one Vertex service-account file must be configured")

    missing_paths = [path for path in resolved_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Vertex Gemini service-account file(s) not found: "
            + ", ".join(str(path) for path in missing_paths)
        )
    return resolved_paths


def resolve_google_vertex_auth_mode(
    auth_mode: Optional[str] = None,
    service_account_file: Union[str, Path, Sequence[Union[str, Path]], None] = None,
    service_account_files: Union[str, Path, Sequence[Union[str, Path]], None] = None,
) -> str:
    """Resolve the authentication mode for Vertex Gemini.

    Returns:
        "service_account" or "adc"
    """
    configured = (
        auth_mode
        or os.environ.get("GOOGLE_VERTEX_AUTH_MODE")
        or os.environ.get("GOOGLE_AUTH_MODE")
    )
    if configured:
        mode = str(configured).strip().lower()
        if mode in {"adc", "cli", "application_default_credentials"}:
            return "adc"
        if mode in {"service_account", "service-account", "sa", "json"}:
            return "service_account"
        if mode != "auto":
            raise ValueError(
                f"Invalid Google Vertex auth mode: {configured!r}. "
                "Supported modes: 'service_account' (or 'sa'), 'adc' (or 'cli'), 'auto'."
            )

    # Auto-detection mode:
    if service_account_files is not None or service_account_file is not None:
        return "service_account"

    env_sa = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE")
    if env_sa and env_sa.strip():
        if env_sa.strip().lower() in {"adc", "cli"}:
            return "adc"
        return "service_account"

    project_root = Path(__file__).resolve().parent.parent
    if (project_root / "service-account.json").is_file():
        return "service_account"

    return "adc"


def _is_vertex_service_account_retryable(exc: Exception) -> Tuple[bool, str]:
    """Include credential/auth failures that can be fixed by account rotation."""
    retryable, reason = _is_retryable_exception(exc)
    if retryable:
        return True, reason

    status_code = _get_status_code(exc)
    message = str(exc).lower()
    credential_failure_type = _get_message_failure_type(
        message,
        _VERTEX_CREDENTIAL_FAILURE_TYPES,
    )
    if status_code in {401, 403} or credential_failure_type:
        return True, "Vertex service-account authentication or permission failure"
    return False, reason


class GeminiVertexClient(BaseGeminiClient):
    """Vertex Gemini client with per-failure-type service-account rotation or ADC authentication."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        project: Optional[str] = None,
        location: Optional[str] = None,
        service_account_file: Union[str, Path, Sequence[Union[str, Path]], None] = None,
        service_account_files: Union[str, Path, Sequence[Union[str, Path]], None] = None,
        service_account_failure_threshold: Optional[int] = None,
        auth_mode: Optional[str] = None,
        **kwargs
    ):
        super().__init__(model, temperature, max_tokens, **kwargs)

        try:
            import google.auth
            from google import genai
            from google.oauth2 import service_account
        except ImportError as exc:
            raise ImportError(
                "Vertex Gemini support requires google-genai and google-auth. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        self.location = location or os.environ.get("GOOGLE_CLOUD_LOCATION", "global")
        if service_account_failure_threshold is None:
            service_account_failure_threshold = LLM_MAX_RETRIES
        if service_account_failure_threshold < 1:
            raise ValueError("service_account_failure_threshold must be at least 1")
        self.service_account_failure_threshold = service_account_failure_threshold

        self.auth_mode = resolve_google_vertex_auth_mode(
            auth_mode=auth_mode or kwargs.get("auth_mode"),
            service_account_file=service_account_file,
            service_account_files=service_account_files,
        )

        self._vertex_accounts: List[Tuple[Optional[Path], Any, str, Any]] = []

        if self.auth_mode == "service_account":
            configured_files = service_account_files or service_account_file
            self.service_account_files = get_google_service_account_files(configured_files)
            for credential_file in self.service_account_files:
                credentials = service_account.Credentials.from_service_account_file(
                    str(credential_file),
                    scopes=["https://www.googleapis.com/auth/cloud-platform"],
                )
                account_project = project or credentials.project_id
                if not account_project:
                    raise ValueError(
                        "Vertex Gemini requires a project_id in every service-account file "
                        "or a project argument."
                    )
                # enterprise=True selects Google Agent Platform, not the Developer API.
                account_client = genai.Client(
                    enterprise=True,
                    credentials=credentials,
                    project=account_project,
                    location=self.location,
                )
                self._vertex_accounts.append(
                    (credential_file, credentials, account_project, account_client)
                )
        elif self.auth_mode == "adc":
            try:
                credentials, default_project = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to load Google Application Default Credentials (ADC). "
                    "Authenticate via CLI with: 'gcloud auth application-default login' "
                    "or set GOOGLE_APPLICATION_CREDENTIALS."
                ) from exc

            account_project = (
                project
                or os.environ.get("GOOGLE_CLOUD_PROJECT")
                or os.environ.get("CLOUDSDK_CORE_PROJECT")
                or os.environ.get("GCP_PROJECT")
                or getattr(credentials, "quota_project_id", None)
                or getattr(credentials, "project_id", None)
                or default_project
            )
            if not account_project:
                raise ValueError(
                    "Vertex Gemini in ADC mode requires a project ID. "
                    "Set GOOGLE_CLOUD_PROJECT in .env, pass 'project', or run "
                    "'gcloud auth application-default set-quota-project <PROJECT_ID>'."
                )

            account_client = genai.Client(
                vertexai=True,
                credentials=credentials,
                project=account_project,
                location=self.location,
            )
            self.service_account_files = []
            self._vertex_accounts.append(
                (None, credentials, account_project, account_client)
            )

        self._account_lock = threading.Lock()
        self._active_account_index = 0
        self._failure_counts: Dict[str, int] = {}
        self._activate_account(0)

    @property
    def active_service_account_index(self) -> int:
        """Return the active zero-based service-account index."""
        with self._account_lock:
            return self._active_account_index

    def _activate_account(self, account_index: int) -> None:
        """Expose one account through the legacy single-account attributes."""
        credential_file, credentials, project, client = self._vertex_accounts[account_index]
        self._active_account_index = account_index
        self.service_account_file = credential_file
        self.credentials = credentials
        self.project = project
        self.client = client

    def _active_account(self) -> Tuple[int, Optional[Path], Any, str, Any]:
        with self._account_lock:
            account_index = self._active_account_index
            credential_file, credentials, project, client = self._vertex_accounts[account_index]
        return account_index, credential_file, credentials, project, client

    def _select_account(self, account_index: int) -> None:
        """Select an account when an outer hybrid transport owns rotation."""
        with self._account_lock:
            self._activate_account(account_index)

    def _select_project(self, project: Optional[str]) -> bool:
        """Select the first account for a saved Vertex project, if configured."""
        if not project:
            return False
        with self._account_lock:
            for account_index, account in enumerate(self._vertex_accounts):
                if account[2] == project:
                    self._activate_account(account_index)
                    return True
        return False

    def _record_account_success(self, account_index: int) -> None:
        with self._account_lock:
            if self._active_account_index == account_index:
                self._failure_counts.clear()

    def _record_account_failure(
        self,
        account_index: int,
        failure_type: str,
    ) -> Tuple[int, bool, bool, int]:
        with self._account_lock:
            if self._active_account_index != account_index:
                return 0, False, False, self._active_account_index

            failure_count = self._failure_counts.get(failure_type, 0) + 1
            self._failure_counts[failure_type] = failure_count
            threshold_reached = failure_count >= self.service_account_failure_threshold
            rotated = threshold_reached and len(self._vertex_accounts) > 1
            if rotated:
                next_index = (self._active_account_index + 1) % len(self._vertex_accounts)
                self._activate_account(next_index)
            if threshold_reached:
                self._failure_counts.clear()
            return failure_count, threshold_reached, rotated, self._active_account_index

    def _run_with_service_account_rotation(self, operation, operation_name: str):
        """Run a Vertex operation through every configured service account."""
        last_exception: Optional[Exception] = None
        retry_counts: Dict[str, int] = {}
        total_attempts = 0
        exhausted_accounts = 0

        while exhausted_accounts < len(self._vertex_accounts):
            account_index, credential_file, credentials, project, client = self._active_account()
            tracker = get_usage_tracker()
            failure_duration_before = tracker.current_failure_duration()
            attempt_started_at = time.perf_counter()
            try:
                result = operation(client, credentials, project)
                self._record_account_success(account_index)
                return result
            except Exception as exc:
                _record_untracked_failure_duration(
                    tracker,
                    failure_duration_before,
                    attempt_started_at,
                )
                total_attempts += 1
                last_exception = exc
                retryable, reason = _is_vertex_service_account_retryable(exc)
                if not retryable:
                    account_desc = (
                        f"service account {account_index + 1}/{len(self._vertex_accounts)}"
                        if credential_file
                        else "ADC credentials"
                    )
                    logger.error(
                        "Vertex %s failed (non-retryable) with %s: %s: %s",
                        operation_name,
                        account_desc,
                        type(exc).__name__,
                        truncate_error_message(exc),
                    )
                    raise

                failure_type = _get_retry_failure_type(exc)
                account_attempt, threshold_reached, rotated, active_index = (
                    self._record_account_failure(account_index, failure_type)
                )
                retry_counts[failure_type] = retry_counts.get(failure_type, 0) + 1
                if threshold_reached:
                    exhausted_accounts += 1
                if rotated:
                    account_name = credential_file.name if credential_file else "ADC"
                    next_name = (
                        self.service_account_files[active_index].name
                        if active_index < len(self.service_account_files)
                        else "ADC"
                    )
                    logger.warning(
                        "Vertex account %d/%d (%s) reached %d/%d for %s; "
                        "rotating to account %d/%d (%s).",
                        account_index + 1,
                        len(self._vertex_accounts),
                        account_name,
                        account_attempt,
                        self.service_account_failure_threshold,
                        failure_type,
                        active_index + 1,
                        len(self._vertex_accounts),
                        next_name,
                    )
                    get_usage_tracker().record_retry()
                    continue
                if threshold_reached:
                    break

                delay = _get_exponential_retry_delay(
                    max(account_attempt, 1),
                )
                _log_retry_attempt(
                    max(account_attempt, 1),
                    self.service_account_failure_threshold,
                    delay,
                    exc,
                    reason,
                    failure_type=failure_type,
                )
                get_usage_tracker().record_retry()
                _sleep_after_failure(delay)

        exhausted_msg = (
            "Vertex call failed after trying every configured service account"
            if getattr(self, "auth_mode", "") == "service_account"
            else "Vertex call failed with ADC authentication after maximum retries"
        )
        raise LLMRetryExhaustedError(
            exhausted_msg,
            last_exception=last_exception,
            attempts=total_attempts,
            failure_type=_get_retry_failure_type(last_exception),
            retry_counts=retry_counts,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        return self._run_with_service_account_rotation(
            lambda client, credentials, project: self._chat_once(
                messages,
                temperature,
                max_tokens,
                client=client,
                **kwargs,
            ),
            "chat call",
        )

    def generate_content(self, **kwargs):
        """Run a raw Vertex generate-content call with account rotation."""
        return self._run_with_service_account_rotation(
            lambda client, credentials, project: client.models.generate_content(**kwargs),
            "generate-content call",
        )


def _split_api_keys(value: Union[str, Sequence[str], None]) -> List[str]:
    """Normalize comma-, semicolon-, whitespace-, or list-separated API keys."""
    if value is None:
        return []
    values = [value] if isinstance(value, str) else list(value)
    keys: List[str] = []
    for item in values:
        keys.extend(part for part in re.split(r"[\s,;]+", str(item).strip()) if part)
    return keys


def _get_google_ai_studio_api_keys_file_path(path_value: str) -> Path:
    """Resolve the project-relative AI Studio key-file path."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        raise ValueError(
            "GOOGLE_AI_STUDIO_API_KEYS_FILE must be a path relative to the project root"
        )

    project_root = Path(__file__).resolve().parent.parent
    path = (project_root / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Google AI Studio API key file not found: {path}")
    return path


def _load_google_ai_studio_api_keys_file(path_value: str) -> List[str]:
    """Load one AI Studio API key per line from a project-relative text file."""
    path = _get_google_ai_studio_api_keys_file_path(path_value)

    keys = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not keys:
        raise ValueError(f"Google AI Studio API key file contains no keys: {path}")
    return keys


def _remove_google_ai_studio_api_key_from_file(path: Path, api_key: str) -> bool:
    """Atomically remove all matching key lines without logging the credential."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    retained_lines = [line for line in lines if line.strip() != api_key]
    if len(retained_lines) == len(lines):
        return False

    original_mode = path.stat().st_mode
    file_descriptor, temporary_path = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        text=True,
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.writelines(retained_lines)
        os.chmod(temporary_path, original_mode)
        os.replace(temporary_path, path)
    except Exception:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise
    return True


def get_google_ai_studio_api_keys(
    api_key: Union[str, Sequence[str], None] = None,
    api_keys: Union[str, Sequence[str], None] = None,
) -> List[str]:
    """Load AI Studio keys, preserving order and removing duplicates."""
    if api_keys:
        configured = _split_api_keys(api_keys)
    elif api_key:
        configured = _split_api_keys(api_key)
    else:
        key_file = os.environ.get("GOOGLE_AI_STUDIO_API_KEYS_FILE", "").strip()
        if key_file:
            configured = _load_google_ai_studio_api_keys_file(key_file)
        else:
            configured = _split_api_keys(os.environ.get("GOOGLE_AI_STUDIO_API_KEYS"))
            if not configured:
                configured = _split_api_keys(os.environ.get("GOOGLE_AI_STUDIO_API_KEY"))
            if not configured:
                # Match Google's documented precedence when both standard variables exist.
                configured = _split_api_keys(
                    os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
                )

    return list(dict.fromkeys(configured))


def _is_google_ai_studio_retryable(exc: Exception) -> Tuple[bool, str]:
    """Include authentication/key restriction failures in rotation decisions."""
    retryable, reason = _is_retryable_exception(exc)
    if retryable:
        return True, reason

    status_code = _get_status_code(exc)
    message = str(exc).lower()
    key_failure_type = _get_message_failure_type(message, _AI_STUDIO_KEY_FAILURE_TYPES)
    if status_code in {401, 403} or key_failure_type:
        return True, "AI Studio API key authentication, restriction, or quota failure"
    return False, reason


def _is_ai_studio_permanently_invalid_key_error(exc: Exception) -> bool:
    """Identify explicit project or credential removal states that cannot recover."""
    if _get_status_code(exc) not in {401, 403, 404}:
        return False

    message = _get_ai_studio_provider_message(exc).lower()
    if "service account" in message and any(
        phrase in message
        for phrase in (
            "deleted",
            "disabled",
            "must be active",
        )
    ):
        return True
    if "project" in message and any(
        phrase in message
        for phrase in (
            "deleted",
            "disabled",
            "suspended",
        )
    ):
        return True
    return "api key" in message and any(
        phrase in message
        for phrase in (
            "deleted",
            "disabled",
            "revoked",
        )
    )


class GeminiAIStudioClient(BaseGeminiClient):
    """Gemini Developer API client with failure or call-count key rotation."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        api_key: Union[str, Sequence[str], None] = None,
        api_keys: Union[str, Sequence[str], None] = None,
        key_failure_threshold: Optional[int] = None,
        max_rotation_rounds: Optional[int] = None,
        key_rotation_mode: Optional[str] = None,
        round_robin_calls_per_key: Optional[int] = None,
        resource_exhausted_retries: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(model, temperature, max_tokens, **kwargs)

        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "Google AI Studio support requires google-genai. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        key_file = os.environ.get("GOOGLE_AI_STUDIO_API_KEYS_FILE", "").strip()
        self._api_key_file_path = (
            _get_google_ai_studio_api_keys_file_path(key_file)
            if key_file and not api_key and not api_keys
            else None
        )
        self.api_keys = get_google_ai_studio_api_keys(api_key=api_key, api_keys=api_keys)
        if not self.api_keys:
            raise ValueError(
                "Google AI Studio requires GOOGLE_AI_STUDIO_API_KEYS_FILE, "
                "GOOGLE_AI_STUDIO_API_KEYS, "
                "GOOGLE_AI_STUDIO_API_KEY, GEMINI_API_KEY, GOOGLE_API_KEY, or api_key."
            )
        if key_failure_threshold is None:
            key_failure_threshold = LLM_MAX_RETRIES
        if key_failure_threshold < 1:
            raise ValueError("key_failure_threshold must be at least 1")

        self.key_failure_threshold = key_failure_threshold
        self.max_rotation_rounds = _resolve_ai_studio_max_rotation_rounds(
            max_rotation_rounds
        )
        self.key_rotation_mode = _resolve_ai_studio_key_rotation_mode(
            key_rotation_mode
        )
        self.round_robin_calls_per_key = (
            _resolve_ai_studio_round_robin_calls_per_key(round_robin_calls_per_key)
            if self.key_rotation_mode == "round_robin"
            else 1
        )
        self.resource_exhausted_retries = (
            _resolve_ai_studio_resource_exhausted_retries(resource_exhausted_retries)
        )
        self._clients = [genai.Client(api_key=key) for key in self.api_keys]
        self._key_lock = threading.Lock()
        self._key_file_lock = threading.Lock()
        self._active_key_index = 0
        self._failure_counts: Dict[str, int] = {}
        self._successful_calls_on_active_key = 0
        self.client = self._clients[0]

    @property
    def active_key_index(self) -> int:
        """Return the zero-based active key index without exposing credentials."""
        with self._key_lock:
            return self._active_key_index

    def _active_client(self) -> Tuple[int, Any]:
        with self._key_lock:
            return self._active_key_index, self._clients[self._active_key_index]

    def _record_success(self, key_index: int) -> None:
        with self._key_lock:
            if self._active_key_index == key_index:
                self._failure_counts.clear()
                if (
                    self.key_rotation_mode == "round_robin"
                    and len(self._clients) > 1
                ):
                    self._successful_calls_on_active_key += 1
                    if (
                        self._successful_calls_on_active_key
                        >= self.round_robin_calls_per_key
                    ):
                        self._active_key_index = (
                            self._active_key_index + 1
                        ) % len(self._clients)
                        self._successful_calls_on_active_key = 0
                        self.client = self._clients[self._active_key_index]

    def _record_failure(
        self,
        key_index: int,
        failure_type: str,
        failure_threshold: int,
    ) -> Tuple[int, bool, bool, int]:
        with self._key_lock:
            if self._active_key_index != key_index:
                return 0, False, False, self._active_key_index

            failure_count = self._failure_counts.get(failure_type, 0) + 1
            self._failure_counts[failure_type] = failure_count
            threshold_reached = failure_count >= failure_threshold
            rotated = threshold_reached and len(self._clients) > 1
            if rotated:
                self._active_key_index = (self._active_key_index + 1) % len(self._clients)
                self._successful_calls_on_active_key = 0
            if threshold_reached:
                self._failure_counts.clear()
                self.client = self._clients[self._active_key_index]
            return failure_count, threshold_reached, rotated, self._active_key_index

    def _get_failure_policy(
        self,
        exc: Exception,
        failure_type: str,
    ) -> Tuple[str, int]:
        """Choose a separate pool and threshold for known AI Studio 429s."""
        if failure_type != "http_429":
            return failure_type, self.key_failure_threshold

        message = _get_ai_studio_provider_message(exc).lower()
        if "you exceeded your current quota" in message:
            return "ai_studio_quota_exceeded", 1
        if re.search(r"\bresource(?:\s+has\s+been|\s+is)?\s+exhausted\b", message):
            return (
                "ai_studio_resource_exhausted",
                self.resource_exhausted_retries + 1,
            )
        return failure_type, self.key_failure_threshold

    def _retire_client(self, client: Any) -> Tuple[Optional[str], int]:
        """Remove a permanently invalid key from this process's active pool."""
        with self._key_lock:
            try:
                key_index = self._clients.index(client)
            except ValueError:
                return None, len(self._clients)

            retired_key = self.api_keys.pop(key_index)
            self._clients.pop(key_index)
            self._failure_counts.clear()
            self._successful_calls_on_active_key = 0
            if self._clients:
                self._active_key_index = key_index % len(self._clients)
                self.client = self._clients[self._active_key_index]
            else:
                self._active_key_index = 0
                self.client = None
            return retired_key, len(self._clients)

    def _remove_retired_key_from_file(self, api_key: str) -> bool:
        """Persist a retired key only when this client loaded the configured text file."""
        if self._api_key_file_path is None:
            return False
        with self._key_file_lock:
            return _remove_google_ai_studio_api_key_from_file(
                self._api_key_file_path,
                api_key,
            )

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        last_exception: Optional[Exception] = None
        retry_counts: Dict[str, int] = {}
        total_attempts = 0
        exhausted_keys = 0
        completed_rounds = 0

        while (
            self.max_rotation_rounds == -1
            or completed_rounds < self.max_rotation_rounds
        ):
            key_index, client = self._active_client()
            tracker = get_usage_tracker()
            failure_duration_before = tracker.current_failure_duration()
            attempt_started_at = time.perf_counter()
            try:
                response = self._chat_once(
                    messages,
                    temperature,
                    max_tokens,
                    client=client,
                    **kwargs,
                )
                self._record_success(key_index)
                return response
            except Exception as exc:
                _record_untracked_failure_duration(
                    tracker,
                    failure_duration_before,
                    attempt_started_at,
                )
                total_attempts += 1
                last_exception = exc
                if _is_ai_studio_permanently_invalid_key_error(exc):
                    total_keys = len(self._clients)
                    retired_key, remaining_keys = self._retire_client(client)
                    if retired_key is None:
                        # Another concurrent call already retired this client.
                        continue
                    try:
                        removed_from_file = self._remove_retired_key_from_file(retired_key)
                    except OSError as file_exc:
                        logger.error(
                            "Failed to remove a permanently invalid AI Studio key from its file: %s",
                            truncate_error_message(file_exc),
                        )
                        removed_from_file = False

                    logger.warning(
                        "%d/%d | %s | critical project or credential error | %s",
                        key_index + 1,
                        total_keys,
                        _get_retry_failure_type(exc).removeprefix("http_"),
                        "removed" if removed_from_file else "retired",
                    )
                    if remaining_keys:
                        get_usage_tracker().record_retry()
                        continue
                    raise LLMRetryExhaustedError(
                        "Google AI Studio call has no usable API keys after a permanent credential error",
                        last_exception=exc,
                        attempts=total_attempts,
                        failure_type=_get_retry_failure_type(exc),
                        retry_counts=retry_counts,
                    )

                retryable, reason = _is_google_ai_studio_retryable(exc)
                if not retryable:
                    logger.error(
                        f"Google AI Studio call failed (non-retryable): "
                        f"{type(exc).__name__}: {truncate_error_message(exc)}"
                    )
                    raise

                failure_type = _get_retry_failure_type(exc)
                failure_pool, failure_threshold = self._get_failure_policy(
                    exc,
                    failure_type,
                )
                key_attempt, threshold_reached, rotated, active_index = self._record_failure(
                    key_index,
                    failure_pool,
                    failure_threshold,
                )
                retry_counts[failure_type] = retry_counts.get(failure_type, 0) + 1
                if threshold_reached:
                    exhausted_keys += 1
                    if exhausted_keys == len(self._clients):
                        completed_rounds += 1
                        exhausted_keys = 0
                        if (
                            self.max_rotation_rounds != -1
                            and completed_rounds >= self.max_rotation_rounds
                        ):
                            break
                if rotated:
                    logger.warning(
                        "%d/%d | %s | %s | rotating",
                        key_index + 1,
                        len(self._clients),
                        failure_type.removeprefix("http_"),
                        _format_rotation_error(exc),
                    )
                    get_usage_tracker().record_retry()
                    _sleep_after_failure(AI_STUDIO_KEY_ROTATION_DELAY_SECONDS)
                    continue
                if threshold_reached:
                    # A one-key pool can repeat only when another round is allowed.
                    get_usage_tracker().record_retry()
                    _sleep_after_failure(AI_STUDIO_KEY_ROTATION_DELAY_SECONDS)
                    continue

                backoff_attempt = max(key_attempt, 1)
                delay = _get_exponential_retry_delay(
                    backoff_attempt,
                )
                if failure_pool == "ai_studio_resource_exhausted":
                    logger.warning(
                        "%d/%d | 429 | %s | retrying %d/%d",
                        key_index + 1,
                        len(self._clients),
                        _format_rotation_error(exc),
                        key_attempt,
                        self.resource_exhausted_retries,
                    )
                else:
                    _log_retry_attempt(
                        backoff_attempt,
                        failure_threshold,
                        delay,
                        exc,
                        reason,
                        failure_type=failure_type,
                    )
                get_usage_tracker().record_retry()
                _sleep_after_failure(delay)

        raise LLMRetryExhaustedError(
            "Google AI Studio call failed after exhausting configured key rotation rounds",
            last_exception=last_exception,
            attempts=total_attempts,
            failure_type=_get_retry_failure_type(last_exception),
            retry_counts=retry_counts,
        )


class GeminiHybridClient(BaseGeminiClient):
    """Rotate real-time Gemini calls between Vertex and AI Studio transports."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        temperature: float = 1.0,
        max_tokens: int = 2000,
        api_key: Union[str, Sequence[str], None] = None,
        api_keys: Union[str, Sequence[str], None] = None,
        key_failure_threshold: Optional[int] = None,
        service_account_failure_threshold: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(model, temperature, max_tokens, **kwargs)

        if service_account_failure_threshold is None and key_failure_threshold is not None:
            service_account_failure_threshold = key_failure_threshold
        vertex_kwargs = {
            key: kwargs[key]
            for key in (
                "project",
                "location",
                "service_account_file",
                "service_account_files",
                "auth_mode",
            )
            if key in kwargs
        }
        if service_account_failure_threshold is not None:
            vertex_kwargs["service_account_failure_threshold"] = (
                service_account_failure_threshold
            )
        self.vertex_client = GeminiVertexClient(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **vertex_kwargs,
        )
        self.ai_studio_client = GeminiAIStudioClient(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            api_keys=api_keys,
            key_failure_threshold=key_failure_threshold,
        )
        self.key_failure_threshold = self.ai_studio_client.key_failure_threshold

        # Vertex attributes are exposed so the batch transport can always use it.
        self.project = self.vertex_client.project
        self.location = self.vertex_client.location
        self.credentials = self.vertex_client.credentials
        self.service_account_file = self.vertex_client.service_account_file
        self.client = self.vertex_client.client
        self.auth_mode = getattr(self.vertex_client, "auth_mode", "auto")

        vertex_accounts = getattr(
            self.vertex_client,
            "_vertex_accounts",
            [
                (
                    self.vertex_client.service_account_file,
                    self.vertex_client.credentials,
                    self.vertex_client.project,
                    self.vertex_client.client,
                )
            ],
        )
        vertex_account_count = len(vertex_accounts)
        vertex_transports = [
            (
                VERTEX_GEMINI_PROVIDER
                if vertex_account_count == 1
                else f"{VERTEX_GEMINI_PROVIDER}[{index + 1}]",
                account[3],
            )
            for index, account in enumerate(vertex_accounts)
        ]
        ai_studio_transports = [
            (f"{GOOGLE_AI_STUDIO_PROVIDER}[{index}]", client)
            for index, client in enumerate(self.ai_studio_client._clients, start=1)
        ]
        self._transports = [*vertex_transports, *ai_studio_transports]
        self._vertex_transport_accounts = {
            transport_index: transport_index
            for transport_index in range(vertex_account_count)
        }
        self._transport_thresholds = [
            *(
                [
                    getattr(
                        self.vertex_client,
                        "service_account_failure_threshold",
                        service_account_failure_threshold
                        or LLM_MAX_RETRIES,
                    )
                ]
                * vertex_account_count
            ),
            *([self.key_failure_threshold] * len(ai_studio_transports)),
        ]
        self._transport_lock = threading.Lock()
        self._active_transport_index = 0
        self._failure_counts: Dict[str, int] = {}

    @property
    def active_transport(self) -> str:
        """Return the active real-time transport without exposing credentials."""
        with self._transport_lock:
            return self._transports[self._active_transport_index][0]

    def _active_transport_client(self) -> Tuple[int, str, Any]:
        with self._transport_lock:
            transport_index = self._active_transport_index
            transport_name, client = self._transports[transport_index]
        vertex_account_index = self._vertex_transport_accounts.get(transport_index)
        if vertex_account_index is not None and hasattr(self.vertex_client, "_select_account"):
            self.vertex_client._select_account(vertex_account_index)
        return transport_index, transport_name, client

    def _record_transport_success(self, transport_index: int) -> None:
        with self._transport_lock:
            if self._active_transport_index == transport_index:
                self._failure_counts.clear()

    def _record_transport_failure(
        self,
        transport_index: int,
        failure_type: str,
    ) -> Tuple[int, bool, int]:
        with self._transport_lock:
            if self._active_transport_index != transport_index:
                return 0, False, self._active_transport_index

            failure_count = self._failure_counts.get(failure_type, 0) + 1
            self._failure_counts[failure_type] = failure_count
            threshold = self._transport_thresholds[transport_index]
            rotated = failure_count >= threshold
            if rotated:
                self._active_transport_index = (
                    self._active_transport_index + 1
                ) % len(self._transports)
                self._failure_counts.clear()
            return failure_count, rotated, self._active_transport_index

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> LLMResponse:
        # One complete Vertex + AI Studio-key cycle. Later calls continue from
        # the transport left active by the previous request.
        last_exception: Optional[Exception] = None
        retry_counts: Dict[str, int] = {}
        total_attempts = 0
        exhausted_transports = 0

        while exhausted_transports < len(self._transports):
            transport_index, transport_name, client = self._active_transport_client()
            tracker = get_usage_tracker()
            failure_duration_before = tracker.current_failure_duration()
            attempt_started_at = time.perf_counter()
            try:
                response = self._chat_once(
                    messages,
                    temperature,
                    max_tokens,
                    client=client,
                    **kwargs,
                )
                self._record_transport_success(transport_index)
                return response
            except Exception as exc:
                _record_untracked_failure_duration(
                    tracker,
                    failure_duration_before,
                    attempt_started_at,
                )
                total_attempts += 1
                last_exception = exc
                retryable, reason = _is_google_ai_studio_retryable(exc)
                if not retryable:
                    logger.error(
                        "Gemini %s call failed (non-retryable): %s: %s",
                        transport_name,
                        type(exc).__name__,
                        truncate_error_message(exc),
                    )
                    raise

                failure_type = _get_retry_failure_type(exc)
                transport_attempt, rotated, active_index = self._record_transport_failure(
                    transport_index,
                    failure_type,
                )
                retry_counts[failure_type] = retry_counts.get(failure_type, 0) + 1
                if rotated:
                    exhausted_transports += 1
                    next_transport = self._transports[active_index][0]
                    transport_threshold = self._transport_thresholds[transport_index]
                    logger.warning(
                        "Gemini %s transport reached %d/%d for %s; rotating to %s.",
                        transport_name,
                        transport_attempt,
                        transport_threshold,
                        failure_type,
                        next_transport,
                    )
                    get_usage_tracker().record_retry()
                    continue

                delay = _get_exponential_retry_delay(
                    max(transport_attempt, 1),
                )
                _log_retry_attempt(
                    max(transport_attempt, 1),
                    self._transport_thresholds[transport_index],
                    delay,
                    exc,
                    reason,
                    failure_type=failure_type,
                )
                get_usage_tracker().record_retry()
                _sleep_after_failure(delay)

        raise LLMRetryExhaustedError(
            "Gemini call failed after trying Vertex and every AI Studio API key",
            last_exception=last_exception,
            attempts=total_attempts,
            failure_type=_get_retry_failure_type(last_exception),
            retry_counts=retry_counts,
        )

def create_llm_client(
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    temperature: float = 1.0,
    max_tokens: int = 2000,
    **kwargs
) -> BaseLLMClient:
    """Create LLM client."""
    provider_map = {
        "openai": OpenAIClient,
        "openrouter": OpenRouterClient,
        "modal": ModalClient,
        "azure": AzureOpenAIClient,
        "anthropic": AnthropicClient,
        VERTEX_GEMINI_PROVIDER: GeminiVertexClient,
        GOOGLE_AI_STUDIO_PROVIDER: GeminiAIStudioClient,
        HYBRID_GEMINI_PROVIDER: GeminiHybridClient,
    }

    client_class = provider_map.get(provider.lower())
    if client_class is None:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    if provider.lower() not in {"openai", "openrouter", "modal"}:
        kwargs.pop("service_tier", None)
        kwargs.pop("provider_routing", None)

    return client_class(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs
    )


def format_messages(
    user_message: str,
    system_message: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Format chat messages."""
    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": user_message})
    return messages

__all__ = [
    # Response class
    "LLMResponse",
    # Client base class
    "BaseLLMClient",
    # Client implementations
    "OpenAIClient",
    "OpenRouterClient",
    "ModalClient",
    "AzureOpenAIClient",
    "AnthropicClient",
    "BaseGeminiClient",
    "GeminiVertexClient",
    "GeminiAIStudioClient",
    "GeminiHybridClient",
    # Exceptions
    "LLMAPIError",
    "RetryableLLMAPIError",
    "LLMRetryExhaustedError",
    "ModalModelNotReadyError",
    "EmptyLLMResponseError",
    "EmptyGeminiResponseError",
    "InvalidLLMResponseError",
    "TruncatedLLMResponseError",
    # Factory functions
    "create_llm_client",
    "extract_text_content",
    "extract_reasoning_content",
    "extract_usage_token_counts",
    "format_messages",
    # Retry config
    "LLM_MAX_RETRIES",
    "LLM_RETRY_INITIAL_DELAY",
    "LLM_RETRY_MAX_DELAY",
    "LLM_RETRY_DELAY_CAP_SECONDS",
    "LLM_REQUEST_TIMEOUT_SECONDS",
    "LLM_TRUNCATION_MAX_TOKENS",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_RETRY_MIN_DELAY",
    "DEFAULT_RETRY_MAX_DELAY",
    "GEMINI_MAX_RETRIES",
    "GEMINI_RETRY_INITIAL_DELAY",
    "GEMINI_RETRY_MAX_DELAY",
    "GOOGLE_AI_STUDIO_KEY_RETRIES",
    "GOOGLE_VERTEX_SERVICE_ACCOUNT_RETRIES",
    "VERTEX_GEMINI_PROVIDER",
    "GOOGLE_AI_STUDIO_PROVIDER",
    "HYBRID_GEMINI_PROVIDER",
    "GEMINI_PROVIDERS",
    "with_retry",
    "run_with_llm_retry",
    "run_with_gemini_retry",
    "is_vertex_gemini_provider",
    "is_google_ai_studio_provider",
    "is_hybrid_gemini_provider",
    "is_vertex_batch_provider",
    "is_openrouter_batch_provider",
    "is_batch_provider",
    "is_gemini_provider",
    "get_google_ai_studio_api_keys",
    "get_google_service_account_files",
    "resolve_google_vertex_auth_mode",
    # Usage tracking
    "TokenUsage",
    "LLMUsageTracker",
    "get_usage_tracker",
]
