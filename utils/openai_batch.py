"""OpenAI-compatible Files and Batch transport, including Bifrost gateways."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from utils.llm_client import (
    OpenAIClient,
    OpenRouterClient,
    build_prompt_cache_key,
    extract_provider_cache_token_counts,
    extract_provider_cost_usd,
    extract_usage_token_counts,
    get_usage_tracker,
)
from utils.logger import truncate_error_message
from utils.openrouter_batch import (
    OpenRouterBatchClient,
    OpenRouterBatchUnsupported,
)
from utils.vertex_batch import (
    MANIFEST_VERSION,
    SUPPORTED_MANIFEST_VERSIONS,
    BatchChatRequest,
    BatchChatResponse,
    VertexBatchPending,
    _utc_now,
)


class OpenAICompatibleBatchError(RuntimeError):
    """An OpenAI-compatible batch operation failed."""


class OpenAICompatibleBatchUnsupported(OpenRouterBatchUnsupported):
    """The endpoint or configured request cannot use Batch."""


class OpenAICompatibleBatchPending(VertexBatchPending):
    """Submit-only mode left an OpenAI-compatible batch pending."""

    def __init__(self, stage: str, job_name: str, manifest_path: Path):
        RuntimeError.__init__(
            self,
            f"OpenAI batch stage '{stage}' is pending: {job_name}. "
            "Resume with --resume --batch-api after it completes.",
        )
        self.stage = stage
        self.job_name = job_name
        self.manifest_path = manifest_path


def _as_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    raise OpenAICompatibleBatchError("Batch API returned an invalid response object.")


class OpenAICompatibleBatchClient(OpenRouterBatchClient):
    """Reuse the durable batch lifecycle with the OpenAI Files/Batch protocol."""

    def __init__(
        self,
        *,
        direct_client: OpenAIClient,
        manifest_path: Path,
        wait: bool,
        config_hash: str = "",
        poll_interval: int = 30,
        progress_callback=None,
    ):
        self.model = direct_client.model
        self.project = "openai"
        self.location = ""
        self.gcs_uri = ""
        self.manifest_path = Path(manifest_path)
        self.wait_for_completion = wait
        self.config_hash = config_hash
        self.poll_interval = poll_interval
        self._direct_client = direct_client
        self._progress_callback = progress_callback
        self._sdk = direct_client.client
        self._manifest_cache = None
        self._manifest_request_index = {}
        self._accounted_partition_requests = set()
        host = (urlsplit(str(self._sdk.base_url)).hostname or "").lower()
        hint = os.environ.get("OPENAI_BATCH_PROVIDER_HINT") if host != "api.openai.com" else None
        if hint is not None:
            hint = hint.strip()
            if not hint or any(character in hint for character in "\r\n"):
                raise OpenAICompatibleBatchError("OPENAI_BATCH_PROVIDER_HINT must be a provider name.")
        # Direct OpenAI never needs a gateway hint. Other endpoints opt in.
        self._control_options = (
            {"extra_headers": {"x-model-provider": hint}}
            if hint
            else {}
        )
        if hint:
            self.config_hash = f"{config_hash}:{hashlib.sha256(hint.encode()).hexdigest()[:12]}"

    def _safe_endpoint(self) -> str:
        parsed = urlsplit(str(self._sdk.base_url))
        host = (parsed.hostname or "unknown").lower()
        port = f":{parsed.port}" if parsed.port else ""
        # Custom gateways sometimes embed routing data in the path. Only show
        # the conventional API suffix in diagnostics, never arbitrary paths.
        path = "/v1" if parsed.path.rstrip("/").endswith("/v1") else "/<custom-path>"
        return f"{parsed.scheme}://{host}{port}{path}"

    def preflight(self, role: str = "model") -> None:
        """Verify Files and Batch control-plane routing without uploading or generating."""
        endpoint = self._safe_endpoint()
        hint = self._control_options.get("extra_headers", {}).get("x-model-provider")
        self._progress(f"[Batch preflight] {role}: OpenAI-compatible endpoint {endpoint}")
        if hint:
            self._progress(f"[Batch preflight] {role}: provider hint {hint}")
        checks = (
            ("Files API", lambda: self._sdk.files.list(limit=1, **self._control_options)),
            ("Batch API", lambda: self._sdk.batches.list(limit=1, **self._control_options)),
        )
        for capability, request in checks:
            try:
                request()
            except Exception as exc:
                self._raise_preflight_error(exc, role, capability, endpoint, hint)
            self._progress(f"[Batch preflight] {role}: {capability}: OK")

    @staticmethod
    def _error_details(exc: Exception) -> Tuple[Optional[int], str]:
        status = getattr(exc, "status_code", None)
        try:
            status = int(status) if status is not None else None
        except (TypeError, ValueError):
            status = None
        body = getattr(exc, "body", None)
        try:
            body_text = json.dumps(body, ensure_ascii=False, sort_keys=True) if body else ""
        except (TypeError, ValueError):
            body_text = str(body or "")
        return status, f"{exc} {body_text}".lower()

    @classmethod
    def _raise_preflight_error(
        cls, exc: Exception, role: str, capability: str, endpoint: str,
        hint: Optional[str],
    ) -> None:
        status, message = cls._error_details(exc)
        context = f"role '{role}', provider 'openai', endpoint {endpoint}, {capability}"
        routing_error = (
            "provider query parameter" in message
            or ("x-model-provider" in message and "required" in message)
            or ("provider routing" in message and ("required" in message or "missing" in message))
        )
        if routing_error:
            raise OpenAICompatibleBatchError(
                "OpenAI-compatible Batch preflight failed. The endpoint requires explicit "
                "provider routing for Files/Batch requests. Set OPENAI_BATCH_PROVIDER_HINT "
                "to the same Bifrost upstream used by realtime requests, for example "
                "OPENAI_BATCH_PROVIDER_HINT=openai or OPENAI_BATCH_PROVIDER_HINT=openrouter. "
                f"Failed {context}. No benchmark LLM calls were made."
            ) from exc
        if status in {401, 403}:
            raise OpenAICompatibleBatchError(
                f"OpenAI-compatible Batch preflight authentication/permission failure "
                f"(HTTP {status}) for {context}. Check the configured credentials and "
                "Files/Batch permissions. No benchmark LLM calls were made."
            ) from exc
        transient_exception = isinstance(exc, (TimeoutError, ConnectionError)) or any(
            marker in type(exc).__name__.lower()
            for marker in ("timeout", "connection", "network")
        )
        transient_status = status == 429 or (
            status is not None and status >= 500 and status != 501
        )
        unsupported = status in {404, 405, 501} or (
            not transient_status and not transient_exception and any(marker in message for marker in (
                "unsupported operation", "not supported", "batchlist", "batch list",
                "filelist", "file list", "fileupload", "file upload",
            ))
        )
        if unsupported:
            hint_text = f", provider hint '{hint}'" if hint else ""
            if "batchlist" in message or "batch list" in message:
                reason = "BatchList not supported"
            elif "filelist" in message or "file list" in message:
                reason = "FileList not supported"
            elif "fileupload" in message or "file upload" in message:
                reason = "FileUpload not supported"
            elif "unsupported operation" in message:
                reason = "unsupported operation"
            elif status in {404, 405, 501}:
                reason = f"HTTP {status}"
            else:
                reason = "provider reports this control-plane operation is not supported"
            raise OpenAICompatibleBatchUnsupported(
                f"OpenAI-compatible Batch preflight failed: {capability} is unsupported "
                f"for {context}{hint_text} ({reason}). This requested Batch route cannot be used; "
                "the stage may use its configured pre-acceptance fallback."
            ) from exc
        if transient_status or transient_exception:
            category = f"transient provider error (HTTP {status})" if status is not None else "transient network/timeout error"
            raise OpenAICompatibleBatchError(
                f"OpenAI-compatible Batch preflight failed with a {category} for "
                f"{context}. The run stopped before benchmark LLM calls; retry after "
                "the endpoint recovers."
            ) from exc
        raise OpenAICompatibleBatchError(
            f"OpenAI-compatible Batch preflight failed for {context}: "
            f"{truncate_error_message(exc)}. No benchmark LLM calls were made."
        ) from exc

    @classmethod
    def from_openai_client(cls, client: Any, **kwargs) -> "OpenAICompatibleBatchClient":
        if not isinstance(client, OpenAIClient) or isinstance(client, OpenRouterClient):
            raise OpenAICompatibleBatchError("OpenAI Batch requires provider: openai.")
        return cls(direct_client=client, **kwargs)

    def _progress(self, message: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(f"[OpenAI Batch] {message}")

    def _load_manifest(self) -> Dict[str, Any]:
        if self._manifest_cache is not None:
            return self._manifest_cache
        if not self.manifest_path.exists():
            manifest = {
                "version": MANIFEST_VERSION,
                "provider": "openai",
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
            raise OpenAICompatibleBatchError("Unsupported OpenAI batch manifest version.")
        if manifest.get("provider") != "openai" or manifest.get("model") != self.model:
            raise OpenAICompatibleBatchError("Batch manifest does not match the OpenAI model.")
        if manifest.get("config_hash", "") != self.config_hash:
            raise OpenAICompatibleBatchError("Batch manifest does not match this evaluator configuration.")
        self._set_manifest_cache(manifest)
        return manifest

    def _check_support(self) -> Tuple[bool, str]:
        direct = self._direct_client
        if any(getattr(direct, field, None) is not None for field in (
            "think", "nim_thinking_enabled", "nim_reasoning_budget",
        )):
            return False, "request needs per-request Bifrost passthrough headers"
        try:
            self.preflight()
        except OpenAICompatibleBatchUnsupported as exc:
            return False, str(exc)
        return True, ""

    def run_stage(
        self, stage: str, requests: List[BatchChatRequest], **kwargs
    ) -> Dict[str, BatchChatResponse]:
        if requests:
            manifest = self._load_manifest()
            entry = (manifest.get("jobs") or {}).get(stage)
            partition = (manifest.get("local_cache_partitions") or {}).get(stage)
            accepted_or_ambiguous = isinstance(entry, dict) and (
                bool(entry.get("job_name")) or entry.get("state") == "SUBMITTING"
            )
            if (
                isinstance(entry, dict) and entry.get("fallback_reason")
                and not isinstance(partition, dict) and not accepted_or_ambiguous
            ):
                self._progress(
                    f"Stage '{stage}': previous batch route was unsupported; using real-time calls."
                )
                return self._run_direct(
                    stage, requests,
                    response_validator=kwargs.get("response_validator"),
                    local_cache_bypass=kwargs.get("local_cache_bypass", False),
                )
        return super().run_stage(stage, requests, **kwargs)

    def _request_body(self, request: BatchChatRequest) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": request.messages,
            "temperature": request.temperature,
            ("max_completion_tokens" if self._direct_client._use_max_completion_tokens()
             else "max_tokens"): request.max_tokens,
        }
        reasoning_effort = (
            request.reasoning_effort if request.reasoning_effort is not None
            else getattr(self._direct_client, "reasoning_effort", None)
        )
        if reasoning_effort is not None:
            body["reasoning_effort"] = reasoning_effort
        response_format = self._response_format(request)
        if response_format is not None:
            body["response_format"] = response_format
        service_tier = getattr(self._direct_client, "service_tier", None)
        if service_tier is not None:
            body["service_tier"] = service_tier
        if self._direct_client._supports_prompt_cache_key():
            body["prompt_cache_key"] = build_prompt_cache_key(
                "openai", self.model, request.operation or "batch", request.messages
            )
        return body

    def _raise_if_unsupported(self, exc: Exception, capability: str) -> None:
        status, message = self._error_details(exc)
        endpoint = self._safe_endpoint()
        hint = self._control_options.get("extra_headers", {}).get("x-model-provider")
        if (
            "provider query parameter" in message
            or ("x-model-provider" in message and "required" in message)
            or ("provider routing" in message and ("required" in message or "missing" in message))
        ):
            self._raise_preflight_error(exc, "active Batch", capability, endpoint, hint)
        explicit_model_failure = status in {400, 422} and (
            any(marker in message for marker in (
                "unsupported model", "model not supported", "unsupported endpoint",
                "batch not supported", "does not support batch", "unsupported operation",
            ))
            or ("batch" in message and ("not supported" in message or "unsupported" in message))
        )
        if status in {404, 405, 501} or explicit_model_failure:
            raise OpenAICompatibleBatchUnsupported(
                f"OpenAI-compatible Batch {capability} unsupported at {endpoint}"
                f"{f' with provider hint {hint!r}' if hint else ''}: {truncate_error_message(exc)}"
            ) from exc

    def _submit(
        self,
        stage: str,
        requests: List[BatchChatRequest],
        run_id: str,
        on_before_create=None,
    ) -> Dict[str, Any]:
        self._progress(f"Stage '{stage}': uploading {len(requests):,} request(s) for {self.model}.")
        jsonl = "".join(json.dumps({
            "custom_id": request.request_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": self._request_body(request),
        }, ensure_ascii=False, separators=(",", ":")) + "\n" for request in requests).encode("utf-8")
        try:
            uploaded = _as_dict(self._sdk.files.create(
                file=("batch.jsonl", jsonl, "application/jsonl"),
                purpose="batch",
                **self._control_options,
            ))
        except Exception as exc:
            self._raise_if_unsupported(exc, "Files API")
            raise
        input_file_id = str(uploaded.get("id") or "")
        if not input_file_id:
            raise OpenAICompatibleBatchError("Batch upload returned no input file ID.")
        projection = [request.to_manifest_projection() for request in requests]
        intent = {
            "stage": stage,
            "state": "SUBMITTING",
            "project": self.project,
            "input_uri": input_file_id,
            "input_file_id": input_file_id,
            "output_uri": None,
            "input_bytes": len(jsonl),
            "requests": projection,
            "request_fingerprint": self._request_fingerprint(requests),
            "responses": {},
        }
        if on_before_create is not None:
            on_before_create(intent)
        try:
            job = _as_dict(self._sdk.batches.create(
                input_file_id=input_file_id,
                endpoint="/v1/chat/completions",
                completion_window="24h",
                **self._control_options,
            ))
        except Exception as exc:
            self._raise_if_unsupported(exc, "Batch API")
            raise
        job_name = str(job.get("id") or "")
        if not job_name:
            raise OpenAICompatibleBatchError("Batch creation returned no batch ID.")
        submitted_at = _utc_now()
        state = str(job.get("status") or "validating").lower()
        intent.update({"job_name": job_name, "state": state, "submitted_at": submitted_at})
        if state in {"in_progress", "finalizing"}:
            intent["running_at"] = submitted_at
        self._progress(f"Stage '{stage}': submitted {job_name} (state: {state}).")
        return intent

    def _get_job(self, job_name: str, project: Optional[str] = None) -> Dict[str, Any]:
        return _as_dict(self._sdk.batches.retrieve(job_name, **self._control_options))

    def _wait_or_raise_pending(
        self, stage: str, job_entry: Dict[str, Any], manifest: Dict[str, Any]
    ) -> None:
        job = self._get_job(job_entry["job_name"])
        state = str(job.get("status") or "").lower()
        job_entry["state"] = state
        running_at_recorded = self._record_running_at(job_entry, state)
        if state in {"completed", "failed", "expired", "cancelled"}:
            job_entry.setdefault("completed_at", _utc_now())
            self._save_manifest(manifest)
            return
        if not self.wait_for_completion:
            self._save_manifest(manifest)
            raise OpenAICompatibleBatchPending(stage, job_entry["job_name"], self.manifest_path)
        if running_at_recorded:
            self._save_manifest(manifest)
        self._wait_for_job(job_entry, manifest)

    @staticmethod
    def _record_running_at(job_entry: Dict[str, Any], state: str) -> bool:
        if state in {"in_progress", "finalizing"} and not job_entry.get("running_at"):
            job_entry["running_at"] = _utc_now()
            return True
        return False

    def _download_rows(self, file_id: str) -> Tuple[List[Dict[str, Any]], int]:
        result = self._sdk.files.content(file_id, **self._control_options)
        content = result.content if hasattr(result, "content") else result.read()
        if isinstance(content, str):
            content = content.encode("utf-8")
        try:
            rows = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
        except (UnicodeError, ValueError) as exc:
            raise OpenAICompatibleBatchError(f"Invalid batch output JSONL: {exc}") from exc
        if not all(isinstance(row, dict) for row in rows):
            raise OpenAICompatibleBatchError("Batch output JSONL contains a non-object row.")
        return rows, len(content)

    @classmethod
    def _parse_row(cls, row: Dict[str, Any], request_id: str) -> BatchChatResponse:
        error = row.get("error")
        response = row.get("response") or {}
        body = response.get("body") or {}
        status_code = response.get("status_code")
        status = ""
        if error:
            status = truncate_error_message(json.dumps(error, ensure_ascii=False, sort_keys=True))
        elif status_code is not None and str(status_code) != "200":
            status = f"HTTP {status_code}: {truncate_error_message(body.get('error') or body)}"
        content = cls._content(body) if not status else ""
        if not status and not content.strip():
            status = "Empty response"
        choices = body.get("choices") or []
        finish_reason = choices[0].get("finish_reason") if choices else None
        usage = body.get("usage") or {}
        input_tokens, output_tokens, visible_output_tokens, thinking_tokens = (
            extract_usage_token_counts(usage)
        )
        cached_tokens, cache_write_tokens = extract_provider_cache_token_counts(usage)
        provider_cost_usd = extract_provider_cost_usd(usage)
        return BatchChatResponse(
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
            raw_response=row,
        )

    def _collect(self, job_entry: Dict[str, Any]) -> Dict[str, BatchChatResponse]:
        job = self._get_job(job_entry["job_name"])
        state = str(job.get("status") or "").lower()
        job_entry["state"] = state
        job_entry["output_file_id"] = job.get("output_file_id")
        job_entry["error_file_id"] = job.get("error_file_id")
        job_entry["output_uri"] = job.get("output_file_id")
        # Keep provider file IDs durable even if output download is interrupted.
        self._save_manifest(self._load_manifest())
        if state != "completed":
            detail = job.get("errors") or job.get("error") or state
            raise OpenAICompatibleBatchError(
                f"Batch {job_entry['job_name']} ended in {state}: {truncate_error_message(detail)}"
            )
        requests = {request["request_id"] for request in job_entry["requests"]}
        responses: Dict[str, BatchChatResponse] = {}
        output_bytes = 0
        for file_id in (job.get("output_file_id"), job.get("error_file_id")):
            if not file_id:
                continue
            rows, size = self._download_rows(str(file_id))
            output_bytes += size
            for row in rows:
                request_id = str(row.get("custom_id") or "")
                if request_id not in requests or request_id in responses:
                    raise OpenAICompatibleBatchError(
                        f"Batch output has unknown or duplicate custom_id {request_id!r}."
                    )
                responses[request_id] = self._parse_row(row, request_id)
        job_entry["output_bytes"] = output_bytes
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
        job_entry["missing_request_ids"] = sorted(requests - set(responses))
        self._progress(
            f"Stage '{job_entry['stage']}': collected {len(responses):,}/{len(requests):,} rows."
        )
        return responses

    def _run_direct(
        self, stage: str, requests: List[BatchChatRequest], *,
        response_validator=None, local_cache_bypass: bool = False,
    ) -> Dict[str, BatchChatResponse]:
        self._progress(f"Stage '{stage}': using real-time OpenAI-compatible calls.")
        responses: Dict[str, BatchChatResponse] = {}
        for request in requests:
            kwargs: Dict[str, Any] = {}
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
                        request.messages, temperature=request.temperature,
                        max_tokens=request.max_tokens, **kwargs,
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
                    status=truncate_error_message(f"{type(exc).__name__}: {exc}"),
                    duration_seconds=time.perf_counter() - started_at,
                    per_request_latency_available=True,
                )
        return responses


__all__ = [
    "OpenAICompatibleBatchClient",
    "OpenAICompatibleBatchError",
    "OpenAICompatibleBatchPending",
    "OpenAICompatibleBatchUnsupported",
]
