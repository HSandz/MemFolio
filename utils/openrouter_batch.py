"""OpenRouter Batch API transport with real-time fallback."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlsplit

import httpx

from utils.llm_client import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_MAX_DELAY,
    DEFAULT_RETRY_MIN_DELAY,
    LLMRetryExhaustedError,
    LLMResponse,
    OpenRouterClient,
    _get_exponential_retry_delay,
    _get_retry_failure_type,
    _is_retryable_exception,
    _log_retry_attempt,
    _sleep_after_failure,
    build_prompt_cache_key,
    extract_text_content,
    extract_provider_cache_token_counts,
    extract_provider_cost_usd,
    extract_usage_token_counts,
    get_usage_tracker,
)
from utils.vertex_batch import (
    BATCH_PROGRESS_HEARTBEAT_POLLS,
    MANIFEST_VERSION,
    SUPPORTED_MANIFEST_VERSIONS,
    BatchChatRequest,
    BatchChatResponse,
    VertexBatchClient,
    VertexBatchError,
    VertexBatchPending,
    _utc_now,
)
from utils.logger import truncate_error_message


OPENROUTER_TERMINAL_STATES = {"completed", "failed", "expired", "cancelled"}
OPENROUTER_RUNNING_STATES = {"in_progress", "processing", "running"}
OPENROUTER_INITIAL_VISIBILITY_DELAY = 5
OPENROUTER_VISIBILITY_RETRY_DELAYS = (5, 10, 20, 30)


class OpenRouterBatchError(VertexBatchError):
    """Raised for an invalid or unrecoverable OpenRouter batch operation."""


class OpenRouterBatchUnsupported(OpenRouterBatchError):
    """Raised when the configured OpenRouter route cannot use Batch API."""


class OpenRouterBatchNotVisible(OpenRouterBatchError):
    """An acknowledged OpenRouter job is temporarily absent from lookup."""


class OpenRouterBatchPending(VertexBatchPending):
    """Raised when submit-only mode leaves an OpenRouter batch unfinished."""

    def __init__(
        self, stage: str, job_name: str, manifest_path: Path,
        message: Optional[str] = None,
    ):
        RuntimeError.__init__(
            self,
            message or (
                f"OpenRouter batch stage '{stage}' is pending: {job_name}. "
                "Resume with --resume --batch-api after it completes."
            ),
        )
        self.stage = stage
        self.job_name = job_name
        self.manifest_path = manifest_path


class _OpenRouterHTTPError(OpenRouterBatchError):
    def __init__(self, status_code: int, message: str):
        super().__init__(
            truncate_error_message(
                f"OpenRouter Batch API returned HTTP {status_code}: {message}"
            )
        )
        self.status_code = status_code


def _batch_api_base_url(base_url: str) -> str:
    """Use the same stable API root as OpenRouter Chat Completions."""
    return str(base_url).rstrip("/")


def _provider_slug_matches(configured: str, endpoint: str) -> bool:
    configured = configured.lower().rstrip("/")
    endpoint = endpoint.lower().rstrip("/")
    if configured == endpoint:
        return True
    # Base slugs match regional variants, but not service-tier variants.
    suffix = endpoint[len(configured):] if endpoint.startswith(f"{configured}/") else ""
    return bool(suffix and suffix not in {"/fast", "/priority", "/flex", "/ultrafast"})


def _eligible_endpoint_tags(
    endpoints: List[Dict[str, Any]],
    provider_routing: Optional[Dict[str, Any]],
    service_tier: Optional[str],
) -> List[str]:
    tags = [
        str(endpoint.get("tag", "")).lower()
        for endpoint in endpoints
        if endpoint.get("tag")
    ]
    routing = provider_routing or {}
    ignored = [str(value) for value in routing.get("ignore", [])]
    allowed = routing.get("only")
    if allowed is None and routing.get("allow_fallbacks") is False:
        allowed = routing.get("order")

    tier = (service_tier or "default").lower()
    if tier in {"priority", "fast"}:
        tags = [tag for tag in tags if tag.endswith(("/fast", "/priority"))]
    elif tier == "flex":
        tags = [tag for tag in tags if tag.endswith("/flex")]
    elif tier == "ultrafast":
        tags = [tag for tag in tags if tag.endswith("/ultrafast")]
    elif tier not in {"auto", "default"}:
        tags = [tag for tag in tags if tag.endswith(f"/{tier}")]
    else:
        tags = [tag for tag in tags if not tag.endswith(("/fast", "/priority", "/flex", "/ultrafast"))]

    def routed_tag(tag: str) -> str:
        if tier not in {"auto", "default"}:
            for suffix in ("/fast", "/priority", "/flex", "/ultrafast", f"/{tier}"):
                if tag.endswith(suffix):
                    return tag[:-len(suffix)]
        return tag

    if ignored:
        tags = [
            tag for tag in tags
            if not any(_provider_slug_matches(value, routed_tag(tag)) for value in ignored)
        ]
    if allowed:
        tags = [
            tag for tag in tags
            if any(_provider_slug_matches(str(value), routed_tag(tag)) for value in allowed)
        ]

    return tags


class OpenRouterBatchClient(VertexBatchClient):
    """Submit and collect OpenRouter inline batch jobs."""

    def __init__(
        self,
        *,
        direct_client: OpenRouterClient,
        manifest_path: Path,
        wait: bool,
        config_hash: str = "",
        poll_interval: int = 30,
        http_client: Optional[Any] = None,
        progress_callback=None,
    ):
        self.model = direct_client.model.removesuffix(":batch")
        self.project = "openrouter"
        self.location = ""
        self.gcs_uri = ""
        self.manifest_path = Path(manifest_path)
        self.wait_for_completion = wait
        self.config_hash = config_hash
        self.poll_interval = poll_interval
        self._direct_client = direct_client
        self._progress_callback = progress_callback
        self.provider_routing = direct_client.provider_routing
        self.service_tier = direct_client.service_tier
        self.sync_base_url = str(direct_client.client.base_url).rstrip("/")
        self.base_url = _batch_api_base_url(self.sync_base_url)
        self._http_client = http_client or httpx.Client(
            timeout=httpx.Timeout(180.0, connect=30.0),
            headers={
                "Authorization": f"Bearer {direct_client.client.api_key}",
                "Content-Type": "application/json",
            },
        )
        self._manifest_cache: Optional[Dict[str, Any]] = None
        self._manifest_request_index: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._recent_job_payloads: Dict[str, Dict[str, Any]] = {}
        self._accounted_partition_requests = set()
        self._support: Optional[Tuple[bool, str]] = None

    @classmethod
    def from_openrouter_client(
        cls,
        client: Any,
        *,
        manifest_path: Path,
        wait: bool,
        config_hash: str = "",
        poll_interval: int = 30,
        progress_callback=None,
        http_client: Optional[Any] = None,
    ) -> "OpenRouterBatchClient":
        if not isinstance(client, OpenRouterClient):
            raise OpenRouterBatchError("OpenRouter batch API requires provider: openrouter.")
        return cls(
            direct_client=client,
            manifest_path=manifest_path,
            wait=wait,
            config_hash=config_hash,
            poll_interval=poll_interval,
            http_client=http_client,
            progress_callback=progress_callback,
        )

    def _progress(self, message: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(f"[OpenRouter Batch] {message}")

    def _request(
        self, method: str, url: str, *, operation: str = "", **kwargs,
    ) -> Dict[str, Any]:
        retry = kwargs.pop("retry", True)
        failure_counts: Dict[str, int] = {}
        total_attempts = 0
        while True:
            try:
                response = self._http_client.request(method, url, **kwargs)
                if response.status_code >= 400:
                    try:
                        payload = response.json()
                        message = json.dumps(payload, ensure_ascii=False, sort_keys=True)
                    except Exception:
                        message = getattr(response, "text", "") or "request failed"
                    error = _OpenRouterHTTPError(response.status_code, message)
                    lowered = str(message).lower()
                    unsupported_message = any(marker in lowered for marker in (
                        "batch not supported", "batch is not supported", "unsupported batch",
                        "batch endpoint not available", "no batch endpoint",
                        "does not have a :batch endpoint",
                        "unsupported model", "model not available", "model is not available",
                        "provider not available", "no provider available",
                    ))
                    capability_not_found = (
                        operation == "capability"
                        and response.status_code in {404, 405, 501}
                    )
                    capability_rejection = (
                        operation == "capability"
                        and response.status_code in {400, 422}
                        and unsupported_message
                    )
                    definitive_submit_rejection = (
                        operation == "submit"
                        and (
                            response.status_code == 404
                            or (
                                response.status_code in {400, 422}
                                and unsupported_message
                            )
                        )
                    )
                    if capability_not_found or capability_rejection or definitive_submit_rejection:
                        raise OpenRouterBatchUnsupported(truncate_error_message(error)) from error
                    raise error
                payload = response.json()
                if not isinstance(payload, dict):
                    raise OpenRouterBatchError(
                        "OpenRouter Batch API returned a non-object response."
                    )
                return payload
            except Exception as exc:
                if not retry:
                    raise
                retryable, reason = _is_retryable_exception(exc)
                if operation == "submit" and retryable and not isinstance(
                    exc, OpenRouterBatchUnsupported,
                ):
                    raise OpenRouterBatchError(
                        "OpenRouter Batch submission outcome is ambiguous; the durable "
                        "SUBMITTING intent was preserved and no automatic retry was made. "
                        "Reconcile the manifest/provider job before attempting submission again."
                    ) from exc
                if not retryable:
                    raise
                total_attempts += 1
                failure_type = _get_retry_failure_type(exc)
                failure_attempt = failure_counts.get(failure_type, 0) + 1
                failure_counts[failure_type] = failure_attempt
                if failure_attempt >= DEFAULT_MAX_RETRIES:
                    raise LLMRetryExhaustedError(
                        "OpenRouter Batch API retry budget exhausted",
                        last_exception=exc,
                        attempts=total_attempts,
                        failure_type=failure_type,
                        retry_counts=failure_counts,
                    ) from exc
                delay = _get_exponential_retry_delay(
                    failure_attempt,
                    DEFAULT_RETRY_MIN_DELAY,
                    DEFAULT_RETRY_MAX_DELAY,
                )
                _log_retry_attempt(
                    failure_attempt,
                    DEFAULT_MAX_RETRIES,
                    delay,
                    exc,
                    reason,
                    failure_type=failure_type,
                )
                get_usage_tracker().record_retry()
                _sleep_after_failure(delay)

    def _check_support(self) -> Tuple[bool, str]:
        if self._support is not None:
            return self._support
        batch_model = quote(f"{self.model}:batch", safe="/")
        try:
            payload = self._request(
                "GET",
                f"{self.sync_base_url}/models/{batch_model}/endpoints",
                operation="capability",
                retry=False,
                timeout=15.0,
            )
        except OpenRouterBatchUnsupported as exc:
            self._support = (False, truncate_error_message(exc))
            return self._support
        endpoints = (payload.get("data") or {}).get("endpoints") or []
        tags = _eligible_endpoint_tags(
            endpoints,
            self.provider_routing,
            self.service_tier,
        )
        if tags:
            self._support = (True, f"eligible upstreams: {', '.join(tags)}")
        else:
            route = "configured model/provider/service tier"
            self._support = (
                False,
                f"no batch endpoint matches the {route}",
            )
        return self._support

    def preflight(self, role: str = "model") -> None:
        """Check this model's OpenRouter Batch endpoint without creating a job."""
        parsed = urlsplit(self.sync_base_url)
        host = (parsed.hostname or "unknown").lower()
        port = f":{parsed.port}" if parsed.port else ""
        path = "/v1" if parsed.path.rstrip("/").endswith("/v1") else "/<custom-path>"
        endpoint = f"{parsed.scheme}://{host}{port}{path}"
        try:
            supported, reason = self._check_support()
        except Exception as exc:
            cause = exc
            while getattr(cause, "__cause__", None) is not None:
                cause = cause.__cause__
            status = getattr(exc, "status_code", getattr(cause, "status_code", None))
            detail = truncate_error_message(exc)
            if status in {401, 403}:
                raise OpenRouterBatchError(
                    f"OpenRouter Batch preflight authentication/permission failure for "
                    f"role '{role}', provider 'openrouter', endpoint {endpoint}: {detail}. "
                    "Check the configured credentials and Batch permissions. "
                    "No benchmark LLM calls were made."
                ) from exc
            transient = status == 429 or (isinstance(status, int) and 500 <= status <= 599)
            if not transient:
                retryable, _ = _is_retryable_exception(exc)
                transient = retryable or isinstance(
                    exc, (httpx.TimeoutException, httpx.NetworkError, TimeoutError, ConnectionError)
                )
            if transient:
                raise OpenRouterBatchError(
                    f"OpenRouter Batch preflight encountered a transient provider error for "
                    f"role '{role}', provider 'openrouter', endpoint {endpoint}: {detail}. "
                    "Retry after the endpoint recovers. No benchmark LLM calls were made."
                ) from exc
            raise OpenRouterBatchError(
                f"OpenRouter Batch capability could not be confirmed for role '{role}', "
                f"provider 'openrouter', endpoint {endpoint}: {detail}. The run stopped "
                "before submission; no realtime fallback was started and no benchmark "
                "LLM calls were made."
            ) from exc
        if supported:
            self._progress(f"[Batch preflight] {role}: OpenRouter endpoint {endpoint}")
            self._progress(f"[Batch preflight] {role}: Batch API: OK ({reason})")
            return
        raise OpenRouterBatchUnsupported(
            f"Batch preflight failed for role '{role}', provider 'openrouter', "
            f"endpoint {endpoint}, Batch capability: {reason}. No realtime fallback "
            "was started. No benchmark LLM calls were made."
        )

    def _load_manifest(self) -> Dict[str, Any]:
        if self._manifest_cache is not None:
            return self._manifest_cache
        if not self.manifest_path.exists():
            manifest = {
                "version": MANIFEST_VERSION,
                "provider": "openrouter",
                "created_at": _utc_now(),
                "model": self.model,
                "config_hash": self.config_hash,
                "run_id": uuid.uuid4().hex,
                "jobs": {},
            }
            self._set_manifest_cache(manifest)
            return manifest
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("version") not in SUPPORTED_MANIFEST_VERSIONS:
            raise OpenRouterBatchError(
                f"Unsupported batch manifest version in {self.manifest_path}."
            )
        if manifest.get("provider") != "openrouter" or manifest.get("model") != self.model:
            raise OpenRouterBatchError("Batch manifest does not match the OpenRouter model.")
        if manifest.get("config_hash", "") != self.config_hash:
            raise OpenRouterBatchError(
                "Batch manifest does not match this evaluator configuration."
            )
        self._set_manifest_cache(manifest)
        return manifest

    def compact_terminal_manifest(self) -> bool:
        """Compact completed OpenRouter manifests with Vertex's durable policy."""
        # The shared implementation uses this client's atomic manifest writer
        # and preserves OpenRouter's request IDs, remote job IDs, and results.
        return super().compact_terminal_manifest()

    @classmethod
    def _validate_request_correlation(
        cls, requests: List[BatchChatRequest]
    ) -> Dict[str, str]:
        request_ids = [request.request_id for request in requests]
        if len(request_ids) != len(set(request_ids)):
            raise OpenRouterBatchError("OpenRouter batch custom_id values must be unique.")
        return {request_id: request_id for request_id in request_ids}

    def _response_format(self, request: BatchChatRequest) -> Optional[Dict[str, Any]]:
        response_format = request.response_format
        if not response_format:
            return None
        schema = response_format.get("response_json_schema") or response_format.get(
            "response_schema"
        )
        if schema is not None:
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "batch_response",
                    "strict": True,
                    "schema": schema,
                },
            }
        return {
            key: value
            for key, value in response_format.items()
            if key not in {"response_json_schema", "response_schema"}
        }

    def _local_cache_request(self, request: BatchChatRequest):
        """Build the realtime semantic key for an equivalent Batch request."""
        params = self._local_cache_params(request)
        client = self._direct_client
        return client._cache_request(params)

    def _cached_batch_response(self, request: BatchChatRequest, record: Dict[str, Any]):
        normalized = record.get("normalized") or {}
        metadata = record.get("metadata") or {}
        response = BatchChatResponse(
            request_id=request.request_id,
            content=normalized.get("content", ""),
            input_tokens=normalized.get("input_tokens", 0),
            output_tokens=normalized.get("output_tokens", 0),
            visible_output_tokens=normalized.get("visible_output_tokens"),
            thinking_tokens=normalized.get("thinking_tokens", 0),
            provider_cached_input_tokens=normalized.get("provider_cached_input_tokens", 0),
            provider_cache_write_tokens=normalized.get("provider_cache_write_tokens", 0),
            provider_service_tier=normalized.get("provider_service_tier"),
            provider_cost_usd=normalized.get("provider_cost_usd"),
            finish_reason=normalized.get("finish_reason"),
            duration_seconds=metadata.get("original_latency", normalized.get("latency", 0.0)),
            per_request_latency_available=True,
            raw_response=record.get("raw"),
        )
        return response, metadata.get("accounting") or {
            "attempted_calls": 1, "failed_attempts": 0, "retry_count": 0,
            "failure_duration_seconds": 0.0,
            "logical_wall_time_seconds": metadata.get("original_latency", response.duration_seconds),
        }

    @staticmethod
    def _response_projection(response: BatchChatResponse) -> Dict[str, Any]:
        return {
            "content": response.content,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "visible_output_tokens": response.visible_output_tokens,
            "thinking_tokens": response.thinking_tokens,
            "provider_cached_input_tokens": response.provider_cached_input_tokens,
            "provider_cache_write_tokens": response.provider_cache_write_tokens,
            "provider_service_tier": response.provider_service_tier,
            "provider_cost_usd": response.provider_cost_usd,
            "finish_reason": response.finish_reason,
            "status": response.status,
            "duration_seconds": response.duration_seconds,
            "per_request_latency_available": response.per_request_latency_available,
        }

    def _record_batch_cache_hit(
        self, request: BatchChatRequest, response: BatchChatResponse,
        accounting: Dict[str, Any],
    ) -> None:
        tracker = get_usage_tracker()
        with tracker.phase(request.accounting_phase or request.phase), tracker.scope(
            request.operation or "batch"
        ):
            tracker.record_local_replay(response.to_llm_response(self.model), accounting)

    @staticmethod
    def _new_batch_cache_accounting(response: BatchChatResponse) -> Dict[str, Any]:
        return {
            "attempted_calls": 1, "failed_attempts": 0, "retry_count": 0,
            "failure_duration_seconds": 0.0,
            "logical_wall_time_seconds": response.duration_seconds
            if response.per_request_latency_available else 0.0,
        }

    def _cache_record_valid(
        self, request: BatchChatRequest, response: BatchChatResponse,
        response_validator=None,
    ) -> bool:
        if not response.succeeded:
            return False
        if not self._direct_client._accept_local_cache(response.content, response_validator):
            return False
        candidate = BatchChatResponse(**self._response_projection(response), request_id=request.request_id)
        try:
            VertexBatchClient._validate_responses(
                {"validation_failures": {}, "responses": {}},
                {request.request_id: candidate}, response_validator, [request],
            )
        except Exception:
            return False
        return candidate.succeeded

    @staticmethod
    def _restore_batch_response(request_id: str, value: Dict[str, Any]) -> BatchChatResponse:
        return BatchChatResponse(request_id=request_id, **value)

    def _record_completed_partition(
        self, requests: List[BatchChatRequest], partition: Dict[str, Any],
        responses: Dict[str, BatchChatResponse], account_request_ids=None, *, stage: str,
    ) -> None:
        cached_ids = set(partition.get("cached_request_ids", []))
        miss_ids = set(partition.get("local_cache_miss_ids", []))
        cached = partition.get("cached_responses", {})
        for request in requests:
            request_id = request.request_id
            if account_request_ids is not None and request_id not in account_request_ids:
                continue
            accounting_key = (stage, request_id)
            if accounting_key in self._accounted_partition_requests:
                continue
            tracker = get_usage_tracker()
            with tracker.phase(request.accounting_phase or request.phase), tracker.scope(
                request.operation or "batch"
            ):
                if request_id in cached_ids:
                    saved = cached[request_id]
                    response = self._restore_batch_response(request_id, saved["response"])
                    tracker.record_local_replay(
                        response.to_llm_response(self.model), saved.get("accounting") or {},
                    )
                elif request_id in responses:
                    tracker.record(responses[request_id].to_llm_response(self.model))
                if request_id in miss_ids:
                    tracker.record_local_miss(
                        request.accounting_phase or request.phase,
                        request.operation or "batch",
                    )
            self._accounted_partition_requests.add(accounting_key)

    def _save_partition_completion(
        self, stage: str, partition: Dict[str, Any],
        responses: Dict[str, BatchChatResponse], requests: List[BatchChatRequest],
        response_validator=None, runtime_cache_requests=None,
    ) -> Dict[str, BatchChatResponse]:
        runtime_cache_requests = runtime_cache_requests or {}
        cached = partition.get("cached_responses", {})
        completed = {key: value["response"] for key, value in cached.items()}
        by_id = {request.request_id: request for request in requests}
        cache_mode = partition.get("cache_mode")
        for request_id in partition.get("submitted_request_ids", []):
            response = responses.get(request_id)
            if response is None:
                continue
            completed[request_id] = self._response_projection(response)
            request = by_id[request_id]
            if cache_mode in {"read_write", "refresh"} and self._cache_record_valid(
                request, response, response_validator,
            ):
                cache_params = runtime_cache_requests.get(request_id)
                if cache_params is not None:
                    llm_response = response.to_llm_response(self.model)
                    self._direct_client._save_local_cache_response(
                        cache_params, llm_response, response.raw_response,
                        self._new_batch_cache_accounting(response),
                        validator=response_validator,
                    )
        partition["completed_responses"] = completed
        partition["completed"] = len(completed) == len(requests)
        manifest = self._load_manifest()
        manifest.setdefault("local_cache_partitions", {})[stage] = partition
        if partition["completed"] and not partition.get("submitted_request_ids"):
            manifest.setdefault("jobs", {})[stage] = {
                "stage": stage, "state": "completed", "local_cache_only": True,
                "request_count": len(requests), "responses": completed,
                "request_fingerprint": partition["request_fingerprint"],
                "logical_request_fingerprint": partition["logical_request_fingerprint"],
            }
        self._save_manifest(manifest)
        return {
            request.request_id: self._restore_batch_response(
                request.request_id, completed[request.request_id],
            )
            for request in requests if request.request_id in completed
        }

    def _build_cache_partition(
        self, stage: str, requests: List[BatchChatRequest], response_validator=None,
    ):
        runtime_cache_requests = {}
        cache_mode = None
        records = {}
        for request in requests:
            cache_request = self._local_cache_request(request)
            if cache_request is None:
                return None
            cache, key, _, _, _ = cache_request
            if cache_mode is not None and cache.mode != cache_mode:
                return None
            cache_mode = cache.mode
            runtime_cache_requests[request.request_id] = self._local_cache_params(request)
            if cache.mode in {"read_write", "read_only"}:
                try:
                    record = cache.lookup(key)
                except Exception:
                    record = None
                if record is not None:
                    response, accounting = self._cached_batch_response(request, record)
                    if self._cache_record_valid(request, response, response_validator):
                        records[request.request_id] = {
                            "response": self._response_projection(response),
                            "accounting": accounting,
                        }
        cached_ids = sorted(records)
        submitted = [request for request in requests if request.request_id not in records]
        miss_ids = (
            sorted(request.request_id for request in submitted)
            if cache_mode in {"read_write", "read_only"} else []
        )
        partition = {
            "logical_request_fingerprint": self._request_fingerprint(requests),
            "request_fingerprint": self._request_fingerprint(submitted),
            "cached_request_ids": cached_ids,
            "submitted_request_ids": [request.request_id for request in submitted],
            "local_cache_miss_ids": miss_ids,
            "cached_responses": records,
            "cache_mode": cache_mode,
            "completed": False,
        }
        manifest = self._load_manifest()
        manifest.setdefault("local_cache_partitions", {})[stage] = partition
        self._save_manifest(manifest)
        return partition, submitted, runtime_cache_requests

    def _local_cache_params(self, request: BatchChatRequest) -> Dict[str, Any]:
        client = self._direct_client
        kwargs: Dict[str, Any] = {}
        response_format = self._response_format(request)
        if response_format is not None:
            kwargs["response_format"] = response_format
        reasoning_effort = (
            request.reasoning_effort if request.reasoning_effort is not None
            else getattr(client, "reasoning_effort", None)
        )
        if isinstance(client, OpenRouterClient):
            extra_body = {}
            if client.provider_routing is not None:
                extra_body["provider"] = dict(client.provider_routing)
            if reasoning_effort is not None:
                extra_body["reasoning"] = {"effort": reasoning_effort}
            if extra_body:
                kwargs["extra_body"] = extra_body
        elif reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        params, _ = client._effective_chat_params(
            request.messages, request.temperature, request.max_tokens, kwargs,
        )
        return params

    def _completed_partition_result(
        self, requests: List[BatchChatRequest], partition: Dict[str, Any],
        account_request_ids=None, *, stage: str,
    ) -> Dict[str, BatchChatResponse]:
        completed = partition.get("completed_responses") or {}
        responses = {
            request.request_id: self._restore_batch_response(
                request.request_id, completed[request.request_id],
            )
            for request in requests if request.request_id in completed
        }
        if len(responses) == len(requests):
            self._record_completed_partition(
                requests, partition, responses, account_request_ids, stage=stage,
            )
            return responses
        return {}

    def _record_partition_extras(
        self, requests: List[BatchChatRequest], partition: Dict[str, Any],
        account_request_ids=None, *, stage: str,
    ) -> None:
        cached_ids = set(partition.get("cached_request_ids", []))
        cached = partition.get("cached_responses", {})
        miss_ids = set(partition.get("local_cache_miss_ids", []))
        tracker = get_usage_tracker()
        for request in requests:
            request_id = request.request_id
            if account_request_ids is not None and request_id not in account_request_ids:
                continue
            accounting_key = (stage, request_id)
            if accounting_key in self._accounted_partition_requests:
                continue
            if request_id in cached_ids:
                saved = cached[request_id]
                response = self._restore_batch_response(request_id, saved["response"])
                self._record_batch_cache_hit(request, response, saved.get("accounting") or {})
            if request_id in miss_ids:
                tracker.record_local_miss(
                    request.accounting_phase or request.phase,
                    request.operation or "batch",
                )
            self._accounted_partition_requests.add(accounting_key)

    def _cache_manifest_successes(
        self, stage, requests, partition, response_validator, runtime_cache_requests,
    ) -> None:
        """Cache validated rows already collected when another row exhausts retries."""
        manifest = self._load_manifest()
        job = (manifest.get("jobs") or {}).get(stage) or {}
        responses = {}
        for request in requests:
            value = (job.get("responses") or {}).get(request.request_id)
            if isinstance(value, dict):
                response = self._restore_batch_response(request.request_id, value)
                if self._cache_record_valid(request, response, response_validator):
                    responses[request.request_id] = response
        if responses:
            self._save_partition_completion(
                stage, partition, responses, requests, response_validator,
                runtime_cache_requests,
            )

    def _request_body(self, request: BatchChatRequest) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "messages": request.messages,
            "temperature": request.temperature,
        }
        token_key = (
            "max_completion_tokens"
            if self._direct_client._use_max_completion_tokens()
            else "max_tokens"
        )
        body[token_key] = request.max_tokens
        response_format = self._response_format(request)
        if response_format is not None:
            body["response_format"] = response_format
        if self.provider_routing is not None:
            body["provider"] = dict(self.provider_routing)
        if self.service_tier is not None:
            body["service_tier"] = self.service_tier
        reasoning_effort = (
            request.reasoning_effort
            if request.reasoning_effort is not None
            else getattr(self._direct_client, "reasoning_effort", None)
        )
        if reasoning_effort is not None:
            reasoning = dict(body.get("reasoning", {}) or {})
            reasoning.setdefault("effort", reasoning_effort)
            body["reasoning"] = reasoning
        if self._direct_client._supports_prompt_cache_key():
            body["prompt_cache_key"] = build_prompt_cache_key(
                "openrouter", self.model, request.operation or "batch", request.messages
            )
        return body

    def _submit(
        self,
        stage: str,
        requests: List[BatchChatRequest],
        run_id: str,
        on_before_create=None,
    ) -> Dict[str, Any]:
        self._progress(
            f"Stage '{stage}': submitting {len(requests):,} request(s) for model {self.model}."
        )
        request_payload = {
            "endpoint": "/v1/chat/completions",
            "model": self.model,
            "requests": [
                {
                    "custom_id": request.request_id,
                    "body": self._request_body(request),
                }
                for request in requests
            ],
        }
        request_body = json.dumps(request_payload, ensure_ascii=False, separators=(",", ":"))
        if on_before_create is not None:
            on_before_create({
                "stage": stage,
                "state": "SUBMITTING",
                "project": self.project,
                "input_uri": None,
                "output_uri": None,
                "input_bytes": len(request_body.encode("utf-8")),
                "requests": [request.to_manifest_projection() for request in requests],
                "request_fingerprint": self._request_fingerprint(requests),
                "responses": {},
            })
        payload = self._request(
            "POST",
            f"{self.base_url}/batches",
            operation="submit",
            content=request_body,
        )
        job_name = str(payload.get("id") or "")
        if not job_name:
            raise OpenRouterBatchError("OpenRouter batch submission returned no batch ID.")
        state = str(payload.get("status") or "validating").lower()
        self._progress(f"Stage '{stage}': submitted {job_name} (state: {state}).")
        submitted_at = _utc_now()
        job_entry = {
            "stage": stage,
            "job_name": job_name,
            "state": state,
            "project": self.project,
            "input_uri": None,
            "output_uri": None,
            "input_bytes": len(request_body.encode("utf-8")),
            "submitted_at": submitted_at,
            "requests": [request.to_manifest_projection() for request in requests],
            "request_fingerprint": self._request_fingerprint(requests),
            "responses": {},
        }
        if state in OPENROUTER_RUNNING_STATES:
            job_entry["running_at"] = submitted_at
        return job_entry

    def _get_job(self, job_name: str, project: Optional[str] = None) -> Dict[str, Any]:
        try:
            return self._request(
                "GET", f"{self.base_url}/batches/{quote(job_name, safe='')}",
                operation="lookup",
            )
        except _OpenRouterHTTPError as exc:
            if exc.status_code == 404:
                raise OpenRouterBatchNotVisible(
                    f"OpenRouter accepted batch {job_name}, but it is not currently retrievable."
                ) from exc
            raise

    def _visible_job_with_grace(
        self,
        stage: str,
        job_entry: Dict[str, Any],
        manifest: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Reconcile an accepted job ID through a bounded visibility window."""
        job_name = job_entry["job_name"]
        time.sleep(OPENROUTER_INITIAL_VISIBILITY_DELAY)
        try:
            job = self._get_job(job_name)
        except OpenRouterBatchNotVisible as last_error:
            job = None
            for delay in OPENROUTER_VISIBILITY_RETRY_DELAYS:
                job_entry["visibility_pending"] = True
                job_entry["visibility_diagnostic"] = truncate_error_message(last_error)
                job_entry["visibility_checked_at"] = _utc_now()
                self._save_manifest(manifest)
                time.sleep(delay)
                try:
                    job = self._get_job(job_name)
                    break
                except OpenRouterBatchNotVisible as exc:
                    last_error = exc
            if job is None:
                job_entry["visibility_pending"] = True
                job_entry["visibility_diagnostic"] = truncate_error_message(last_error)
                job_entry["visibility_checked_at"] = _utc_now()
                self._save_manifest(manifest)
                message = (
                    f"OpenRouter accepted batch {job_name}, but it is not currently retrievable. "
                    "The provider job ID has been saved. No realtime fallback was started "
                    "because the accepted Batch may still execute. Resume later with "
                    "--resume --batch-api."
                )
                self._progress(f"Stage '{stage}': {message}")
                raise OpenRouterBatchPending(
                    stage, job_name, self.manifest_path, message=message,
                ) from last_error
        job_entry.pop("visibility_pending", None)
        job_entry.pop("visibility_diagnostic", None)
        job_entry.pop("visibility_checked_at", None)
        job_entry["state"] = str(job.get("status") or "").lower()
        self._record_running_at(job_entry, job_entry["state"])
        self._save_manifest(manifest)
        return job

    def _wait_for_job(
        self,
        job_entry: Dict[str, Any],
        manifest: Optional[Dict[str, Any]] = None,
        *,
        initial_job: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        job = initial_job or self._get_job(job_entry["job_name"])
        state = str(job.get("status") or "").lower()
        if self._record_running_at(job_entry, state) and manifest is not None:
            self._save_manifest(manifest)
        attempts = 0
        self._progress(
            f"Stage '{job_entry['stage']}': {job_entry['job_name']} is {state or 'unknown'}; "
            f"polling every {self.poll_interval}s."
        )
        while state not in OPENROUTER_TERMINAL_STATES:
            time.sleep(self.poll_interval)
            attempts += 1
            try:
                job = self._get_job(job_entry["job_name"])
            except OpenRouterBatchNotVisible:
                job = self._visible_job_with_grace(
                    job_entry["stage"], job_entry, manifest or {},
                )
            new_state = str(job.get("status") or "").lower()
            if new_state != state:
                self._progress(
                    f"Stage '{job_entry['stage']}': poll {attempts}; "
                    f"{job_entry['job_name']} is {new_state or 'unknown'}."
                )
            elif attempts % BATCH_PROGRESS_HEARTBEAT_POLLS == 0:
                self._progress(
                    f"Stage '{job_entry['stage']}': poll {attempts}; "
                    f"{job_entry['job_name']} remains {new_state or 'unknown'}."
                )
            if self._record_running_at(job_entry, new_state) and manifest is not None:
                self._save_manifest(manifest)
            state = new_state
        job_entry["state"] = state
        job_entry["completed_at"] = _utc_now()
        if manifest is not None:
            self._save_manifest(manifest)
        recent = getattr(self, "_recent_job_payloads", None)
        if recent is not None:
            recent[job_entry["job_name"]] = job
        return job

    @staticmethod
    def _record_running_at(job_entry: Dict[str, Any], state: str) -> bool:
        """Persist the first observed running state for execution-latency reporting."""
        if state in OPENROUTER_RUNNING_STATES and not job_entry.get("running_at"):
            job_entry["running_at"] = _utc_now()
            return True
        return False

    def _wait_or_raise_pending(
        self,
        stage: str,
        job_entry: Dict[str, Any],
        manifest: Dict[str, Any],
    ) -> None:
        if not self.wait_for_completion:
            # The shared lifecycle has already durably saved the provider ID
            # and POST status. Submit-only mode must not issue a lookup.
            self._save_manifest(manifest)
            raise OpenRouterBatchPending(stage, job_entry["job_name"], self.manifest_path)

        job = self._visible_job_with_grace(stage, job_entry, manifest)
        job_entry["state"] = str(job.get("status") or "").lower()
        running_at_recorded = self._record_running_at(job_entry, job_entry["state"])
        if job_entry["state"] in OPENROUTER_TERMINAL_STATES:
            if not job_entry.get("completed_at"):
                job_entry["completed_at"] = _utc_now()
            self._save_manifest(manifest)
            recent = getattr(self, "_recent_job_payloads", None)
            if recent is not None:
                recent[job_entry["job_name"]] = job
            return
        if running_at_recorded:
            self._save_manifest(manifest)
        self._wait_for_job(job_entry, manifest, initial_job=job)

    @staticmethod
    def _content(body: Dict[str, Any]) -> str:
        choices = body.get("choices") or []
        if not choices:
            return ""
        content = (choices[0].get("message") or {}).get("content") or ""
        return extract_text_content(content)

    def _collect(self, job_entry: Dict[str, Any]) -> Dict[str, BatchChatResponse]:
        recent = getattr(self, "_recent_job_payloads", {})
        job = recent.pop(job_entry["job_name"], None) or self._get_job(job_entry["job_name"])
        state = str(job.get("status") or "").lower()
        job_entry["state"] = state
        if state != "completed":
            error = job.get("error") or f"batch ended with status {state or 'unknown'}"
            message = (
                json.dumps(error, ensure_ascii=False)
                if isinstance(error, dict)
                else truncate_error_message(error)
            )
            lowered = message.lower()
            if any(
                marker in lowered
                for marker in (
                    "unsupported",
                    "not support",
                    "no endpoint",
                    "no provider available",
                    "model not available",
                    "provider not available",
                    "endpoint not available",
                    "invalid model",
                    "invalid provider",
                    "invalid route",
                    "invalid tier",
                    "invalid quantization",
                )
            ):
                raise OpenRouterBatchUnsupported(message)
            job_entry["responses"] = {}
            job_entry["missing_request_ids"] = [
                request["request_id"] for request in job_entry.get("requests", [])
                if isinstance(request, dict) and request.get("request_id")
            ]
            job_entry["failure_reason"] = truncate_error_message(message)
            self._progress(
                f"Stage '{job_entry['stage']}': job failed; retrying its "
                f"{len(job_entry['missing_request_ids']):,} request(s) as a batch."
            )
            return {}

        results = job.get("results") or []
        if isinstance(results, list):
            # OpenRouter returns the completed response payload in this call.
            # Account for its canonical UTF-8 JSON representation, which is the
            # durable payload retained by the manifest's response projection.
            job_entry["output_bytes"] = len(json.dumps(
                results, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8"))
        requests = {
            request["request_id"]: BatchChatRequest.from_manifest_dict(request)
            for request in job_entry["requests"]
        }
        responses: Dict[str, BatchChatResponse] = {}
        for result in results:
            request_id = str(result.get("custom_id") or "")
            if request_id not in requests:
                raise OpenRouterBatchError(
                    f"OpenRouter batch returned unknown custom_id {request_id!r}."
                )
            if request_id in responses:
                raise OpenRouterBatchError(
                    f"OpenRouter batch returned duplicate custom_id {request_id!r}."
                )
            error = result.get("error")
            response = result.get("response") or {}
            body = response.get("body") or {}
            usage = body.get("usage") or {}
            status = ""
            if error:
                status = json.dumps(error, ensure_ascii=False, sort_keys=True)
            elif int(response.get("status_code", 200) or 200) >= 400:
                status = f"HTTP {response.get('status_code')}"
            content = self._content(body)
            if not status and not content.strip():
                status = "Empty response"
            input_tokens, output_tokens, visible_output_tokens, thinking_tokens = (
                extract_usage_token_counts(usage)
            )
            cached_tokens, cache_write_tokens = extract_provider_cache_token_counts(usage)
            provider_cost_usd = extract_provider_cost_usd(usage)
            choices = body.get("choices") or []
            finish_reason = choices[0].get("finish_reason") if choices else None
            responses[request_id] = BatchChatResponse(
                request_id=request_id,
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                visible_output_tokens=visible_output_tokens,
                thinking_tokens=thinking_tokens,
                provider_cached_input_tokens=cached_tokens,
                provider_cache_write_tokens=cache_write_tokens,
                provider_cost_usd=provider_cost_usd,
                provider_service_tier=body.get("service_tier"),
                finish_reason=str(finish_reason) if finish_reason is not None else None,
                status=status,
                raw_response=result,
            )

        job_entry["responses"] = {
            request_id: {
                "content": response.content,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "visible_output_tokens": response.visible_output_tokens,
                "thinking_tokens": response.thinking_tokens,
                "provider_cached_input_tokens": response.provider_cached_input_tokens,
                "provider_cache_write_tokens": response.provider_cache_write_tokens,
                "provider_cost_usd": response.provider_cost_usd,
                "provider_service_tier": response.provider_service_tier,
                "finish_reason": response.finish_reason,
                "status": response.status,
            }
            for request_id, response in responses.items()
        }
        job_entry["missing_request_ids"] = sorted(set(requests) - set(responses))
        return responses

    def _run_direct(
        self,
        stage: str,
        requests: List[BatchChatRequest],
        *,
        response_validator=None,
        local_cache_bypass: bool = False,
    ) -> Dict[str, BatchChatResponse]:
        self._progress(
            f"Stage '{stage}': using the existing real-time OpenRouter client for "
            f"{len(requests):,} request(s)."
        )
        responses: Dict[str, BatchChatResponse] = {}
        for request in requests:
            kwargs: Dict[str, Any] = {}
            if self._direct_client.model != self.model:
                kwargs["model"] = self.model
            response_format = self._response_format(request)
            if response_format is not None:
                kwargs["response_format"] = response_format
            if request.reasoning_effort is not None:
                kwargs["reasoning_effort"] = request.reasoning_effort
            if response_validator is not None:
                kwargs["_local_cache_validator"] = response_validator
            if local_cache_bypass:
                kwargs["_local_cache_bypass"] = True
            started_at = time.perf_counter()
            try:
                tracker = get_usage_tracker()
                with tracker.phase(request.accounting_phase or request.phase), tracker.scope(request.operation or "batch_direct"):
                    response = self._direct_client.chat(
                        request.messages,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens,
                        **kwargs,
                    )
                responses[request.request_id] = BatchChatResponse(
                    request_id=request.request_id,
                    content=response.content,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    visible_output_tokens=response.visible_output_tokens,
                    thinking_tokens=response.thinking_tokens,
                    provider_cached_input_tokens=response.provider_cached_input_tokens,
                    provider_cache_write_tokens=response.provider_cache_write_tokens,
                    provider_cost_usd=response.provider_cost_usd,
                    provider_service_tier=response.provider_service_tier,
                    finish_reason=response.finish_reason,
                    duration_seconds=time.perf_counter() - started_at,
                    per_request_latency_available=True,
                    raw_response=response.raw_response,
                )
            except Exception as exc:
                responses[request.request_id] = BatchChatResponse(
                    request_id=request.request_id,
                    status=truncate_error_message(
                        f"{type(exc).__name__}: {exc}"
                    ),
                    duration_seconds=time.perf_counter() - started_at,
                    per_request_latency_available=True,
                )
        return responses

    def _run_stage_uncached(
        self,
        stage: str,
        requests: List[BatchChatRequest],
        *,
        response_validator=None,
        account_request_ids=None,
        cache_partition=None,
    ) -> Dict[str, BatchChatResponse]:
        if not requests:
            return {}
        # A finalized manifest is an audit record, not a request template.
        # Return its durable responses before probing or submitting remotely.
        manifest = self._load_manifest()
        job_entry = (manifest.get("jobs") or {}).get(stage)
        if isinstance(job_entry, dict) and job_entry.get("terminal_compaction") == "complete":
            if job_entry.get("request_fingerprint") != self._manifest_request_fingerprint(manifest, requests):
                raise OpenRouterBatchError(
                    f"Batch stage '{stage}' was already submitted with different requests."
                )
            return {
                request_id: BatchChatResponse(request_id=request_id, **response)
                for request_id, response in (job_entry.get("responses") or {}).items()
                if isinstance(response, dict)
            }
        accepted_or_ambiguous = (
            isinstance(job_entry, dict)
            and (bool(job_entry.get("job_name")) or job_entry.get("state") == "SUBMITTING")
        )
        if not accepted_or_ambiguous:
            supported, reason = self._check_support()
            if not supported:
                self._progress(
                    f"Stage '{stage}': {reason}; ignoring --batch-api and using real-time calls."
                )
                return self._run_direct(
                    stage, requests, response_validator=response_validator,
                    local_cache_bypass=cache_partition is not None,
                )
        try:
            return super().run_stage(
                stage, requests, response_validator=response_validator,
                account_request_ids=account_request_ids,
            )
        except OpenRouterBatchUnsupported as exc:
            manifest = self._load_manifest()
            job_entry = manifest.get("jobs", {}).get(stage)
            if (
                self.project == "openrouter"
                and isinstance(job_entry, dict)
                and job_entry.get("job_name")
            ):
                # Once acknowledged, never turn a collection/reconciliation
                # error into duplicate realtime inference or billing.
                self._save_manifest(manifest)
                raise OpenRouterBatchError(
                    f"OpenRouter accepted batch {job_entry['job_name']} for stage '{stage}', "
                    "but a later operation reported an unsupported condition. The accepted "
                    "job was preserved; no realtime fallback was started. Resume with "
                    "--resume --batch-api to reconcile it."
                ) from exc
            if isinstance(job_entry, dict):
                job_entry["state"] = "failed"
                job_entry["fallback_reason"] = truncate_error_message(exc)
                self._save_manifest(manifest)
            self._progress(
                f"Stage '{stage}': batch route is unsupported ({truncate_error_message(exc)}); using real-time calls."
            )
            return self._run_direct(
                stage, requests, response_validator=response_validator,
                local_cache_bypass=cache_partition is not None,
            )

    def run_stage(
        self,
        stage: str,
        requests: List[BatchChatRequest],
        *,
        response_validator=None,
        account_request_ids=None,
    ) -> Dict[str, BatchChatResponse]:
        """Partition OpenAI-compatible requests by the shared local cache."""
        if not requests:
            return {}
        if not hasattr(self, "_direct_client"):
            # Lightweight lifecycle fakes used by callers/tests may provide
            # the inherited Batch protocol without a realtime cache client.
            return self._run_stage_uncached(
                stage, requests, response_validator=response_validator,
                account_request_ids=account_request_ids,
            )
        manifest = self._load_manifest()
        entry = (manifest.get("jobs") or {}).get(stage)
        partitions = manifest.get("local_cache_partitions") or {}
        partition = partitions.get(stage)

        if isinstance(partition, dict):
            if partition.get("logical_request_fingerprint") != self._request_fingerprint(requests):
                raise OpenRouterBatchError(
                    f"Batch stage '{stage}' was already prepared with different logical requests."
                )
            completed = self._completed_partition_result(
                requests, partition, account_request_ids, stage=stage,
            )
            if completed:
                return completed
            submitted_ids = set(partition.get("submitted_request_ids", []))
            provider_requests = [request for request in requests if request.request_id in submitted_ids]
            if {request.request_id for request in provider_requests} != submitted_ids:
                raise OpenRouterBatchError(
                    f"Batch stage '{stage}' cache partition does not match the caller request set."
                )
            runtime_cache_requests = {
                request.request_id: self._local_cache_params(request)
                for request in provider_requests
            }
        else:
            # Existing accepted/ambiguous jobs predating cache partitions must
            # retain their original request set and durable submission guard.
            accepted_or_ambiguous = isinstance(entry, dict) and (
                bool(entry.get("job_name")) or entry.get("state") == "SUBMITTING"
            )
            if accepted_or_ambiguous or isinstance(entry, dict):
                return self._run_stage_uncached(
                    stage, requests, response_validator=response_validator,
                    account_request_ids=account_request_ids,
                )
            built = self._build_cache_partition(stage, requests, response_validator)
            if built is None:
                return self._run_stage_uncached(
                    stage, requests, response_validator=response_validator,
                    account_request_ids=account_request_ids,
                )
            partition, provider_requests, runtime_cache_requests = built

        if not provider_requests:
            responses = self._save_partition_completion(
                stage, partition, {}, requests, response_validator,
                runtime_cache_requests,
            )
            self._record_partition_extras(
                requests, partition, account_request_ids, stage=stage,
            )
            return responses

        # A previously unsupported route remains a realtime path until its
        # run stage is deliberately restarted with a different output scope.
        entry = (self._load_manifest().get("jobs") or {}).get(stage)
        if isinstance(entry, dict) and entry.get("fallback_reason"):
            responses = self._run_direct(
                stage, provider_requests, response_validator=response_validator,
                local_cache_bypass=True,
            )
        else:
            try:
                responses = self._run_stage_uncached(
                    stage, provider_requests, response_validator=response_validator,
                    account_request_ids=account_request_ids, cache_partition=partition,
                )
            except Exception:
                self._cache_manifest_successes(
                    stage, provider_requests, partition, response_validator,
                    runtime_cache_requests,
                )
                raise
        self._record_partition_extras(
            requests, partition, account_request_ids, stage=stage,
        )
        combined = self._save_partition_completion(
            stage, partition, responses, requests, response_validator,
            runtime_cache_requests,
        )
        return combined

    def has_unfinished_stage(self) -> Optional[Dict[str, Any]]:
        manifest = self._load_manifest()
        for job in manifest.get("jobs", {}).values():
            if job.get("state") not in OPENROUTER_TERMINAL_STATES:
                return job
            for retry in job.get("retries", []):
                if retry.get("state") not in OPENROUTER_TERMINAL_STATES:
                    return retry
        return None


__all__ = [
    "OpenRouterBatchClient",
    "OpenRouterBatchError",
    "OpenRouterBatchPending",
    "OpenRouterBatchUnsupported",
]
