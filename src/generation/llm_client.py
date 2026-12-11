"""LLM/embedding client wrappers, resilience (retry/circuit-breaker), and processing callbacks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import functools
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, TypeVar

logger = logging.getLogger(__name__)

# === Resilience Utilities ===
F = TypeVar("F", bound=Callable[..., Any])

# Default transient exceptions that are safe to retry.
# Intentionally focused on network / upstream failures.
# Local programming errors (TypeError, ValueError, KeyError, etc.) and most
# OSError subclasses (FileNotFoundError, PermissionError, ...) should not be
# retried by default.
_DEFAULT_RETRYABLE: tuple[Type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
)

try:
    import httpx

    _DEFAULT_RETRYABLE = _DEFAULT_RETRYABLE + (
        httpx.ConnectError,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.PoolTimeout,
    )
except ImportError:
    pass

try:
    import openai

    _DEFAULT_RETRYABLE = _DEFAULT_RETRYABLE + (
        openai.APIConnectionError,
        openai.APITimeoutError,
        openai.RateLimitError,
        openai.InternalServerError,
    )
except ImportError:
    pass


def retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retryable_exceptions: Optional[Sequence[Type[BaseException]]] = None,
    on_retry: Optional[Callable[[BaseException, int, float], None]] = None,
) -> Callable[[F], F]:
    """Decorator that retries a **synchronous** function on transient failures.

    Uses exponential backoff with optional jitter to avoid thundering-herd
    problems when multiple workers hit rate limits simultaneously.

    Args:
        max_attempts: Total number of attempts (including the first call).
        base_delay: Initial delay in seconds between retries.
        max_delay: Upper-bound on the delay between retries.
        exponential_base: Multiplier applied to the delay after each retry.
        jitter: If ``True``, adds random jitter (0–50 % of computed delay).
        retryable_exceptions: Exception types that trigger a retry.
            Defaults to common network / API transient errors.
        on_retry: Optional callback ``(exception, attempt, delay)`` invoked
            before each retry sleep.

    Returns:
        The decorated function, with retry behaviour.

    Example::

        @retry(max_attempts=5, base_delay=2.0)
        def call_llm(prompt: str) -> str:
            return openai.ChatCompletion.create(...)
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if base_delay < 0 or max_delay < 0:
        raise ValueError("base_delay and max_delay must be >= 0")
    if exponential_base <= 0:
        raise ValueError("exponential_base must be > 0")

    if retryable_exceptions is None:
        retryable_exceptions = _DEFAULT_RETRYABLE

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception: BaseException | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except tuple(retryable_exceptions) as exc:
                    last_exception = exc
                    if attempt == max_attempts:
                        logger.error(
                            "%s failed after %d attempts: %s",
                            func.__qualname__,
                            max_attempts,
                            exc,
                        )
                        raise
                    delay = base_delay * (exponential_base ** (attempt - 1))
                    if jitter:
                        import random

                        delay *= 1.0 + random.uniform(0, 0.5)
                    delay = min(delay, max_delay)
                    if on_retry is not None:
                        on_retry(exc, attempt, delay)
                    logger.warning(
                        "%s attempt %d/%d failed (%s), retrying in %.1fs…",
                        func.__qualname__,
                        attempt,
                        max_attempts,
                        type(exc).__name__,
                        delay,
                    )
                    time.sleep(delay)
            raise last_exception  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator


def async_retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retryable_exceptions: Optional[Sequence[Type[BaseException]]] = None,
    on_retry: Optional[Callable[[BaseException, int, float], Any]] = None,
) -> Callable[[F], F]:
    """Decorator that retries an **async** function on transient failures.

    Async counterpart of :func:`retry`.  Uses ``asyncio.sleep`` instead of
    blocking ``time.sleep``.

    Args:
        max_attempts: Total number of attempts (including the first call).
        base_delay: Initial delay in seconds between retries.
        max_delay: Upper-bound on the delay between retries.
        exponential_base: Multiplier applied to the delay after each retry.
        jitter: If ``True``, adds random jitter (0–50 % of computed delay).
        retryable_exceptions: Exception types that trigger a retry.
        on_retry: Optional async-compatible callback.

    Returns:
        The decorated async function, with retry behaviour.

    Example::

        @async_retry(max_attempts=5, base_delay=2.0)
        async def call_llm_async(prompt: str) -> str:
            return await aclient.chat.completions.create(...)
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if base_delay < 0 or max_delay < 0:
        raise ValueError("base_delay and max_delay must be >= 0")
    if exponential_base <= 0:
        raise ValueError("exponential_base must be > 0")

    if retryable_exceptions is None:
        retryable_exceptions = _DEFAULT_RETRYABLE

    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception: BaseException | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except tuple(retryable_exceptions) as exc:
                    last_exception = exc
                    if attempt == max_attempts:
                        logger.error(
                            "%s failed after %d attempts: %s",
                            func.__qualname__,
                            max_attempts,
                            exc,
                        )
                        raise
                    delay = base_delay * (exponential_base ** (attempt - 1))
                    if jitter:
                        import random

                        delay *= 1.0 + random.uniform(0, 0.5)
                    delay = min(delay, max_delay)
                    if on_retry is not None:
                        result = on_retry(exc, attempt, delay)
                        if asyncio.iscoroutine(result):
                            await result
                    logger.warning(
                        "%s attempt %d/%d failed (%s), retrying in %.1fs…",
                        func.__qualname__,
                        attempt,
                        max_attempts,
                        type(exc).__name__,
                        delay,
                    )
                    await asyncio.sleep(delay)
            raise last_exception  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator


class CircuitBreaker:
    """Simple circuit breaker to prevent cascading failures.

    When the failure count exceeds ``failure_threshold`` within the
    ``reset_timeout`` window, the breaker *opens* and subsequent calls
    raise ``CircuitBreakerOpen`` immediately without executing the
    protected function.  After ``reset_timeout`` seconds the breaker
    enters a *half-open* state and allows one trial call through.

    Args:
        failure_threshold: Number of failures before opening the circuit.
        reset_timeout: Seconds to wait before transitioning to half-open.
        name: Human-readable name for log messages.
    """

    class CircuitBreakerOpen(Exception):
        """Raised when the circuit breaker is open."""

    def __init__(
        self,
        failure_threshold: int = 5,
        reset_timeout: float = 60.0,
        name: str = "default",
        failure_exceptions: Optional[Sequence[Type[BaseException]]] = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.name = name

        # Exceptions that are treated as upstream failures.
        # By default these mirror the retry helpers so application bugs do not
        # open the breaker unless explicitly configured to do so.
        self._failure_exceptions: tuple[Type[BaseException], ...] = tuple(
            failure_exceptions or _DEFAULT_RETRYABLE
        )

        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._state: str = "closed"  # closed | open | half-open
        # Concurrency control for half-open single-flight behaviour
        self._lock = threading.Lock()
        self._trial_in_flight: bool = False

    @property
    def state(self) -> str:
        """Current circuit breaker state."""
        with self._lock:
            if self._state == "open":
                if time.time() - self._last_failure_time >= self.reset_timeout:
                    self._state = "half-open"
            return self._state

    def record_success(self) -> None:
        """Record a successful call, resetting the breaker."""
        with self._lock:
            self._failure_count = 0
            self._state = "closed"
            self._trial_in_flight = False

    def record_failure(self) -> None:
        """Record a failed call, potentially opening the breaker."""
        with self._lock:
            now = time.time()
            if self._state == "half-open":
                # A failed half-open probe should reopen the breaker immediately.
                self._failure_count = self.failure_threshold
            else:
                # Only failures within the configured window contribute towards
                # opening the breaker. A stale failure should not count against
                # the next request burst.
                if (
                    self._last_failure_time
                    and now - self._last_failure_time >= self.reset_timeout
                ):
                    self._failure_count = 0
                self._failure_count += 1
            self._last_failure_time = now
            if self._failure_count >= self.failure_threshold:
                self._state = "open"
                self._trial_in_flight = False
                logger.warning(
                    "Circuit breaker '%s' opened after %d failures",
                    self.name,
                    self._failure_count,
                )

    def _acquire_permission(self) -> None:
        """Check and update state before executing a protected call.

        - If the breaker is open and reset_timeout has not elapsed, raise.
        - If the breaker moves to half-open, allow exactly one in-flight
          trial call and reject additional concurrent calls.
        - If the breaker is closed, allow the call.
        """
        with self._lock:
            # Transition open -> half-open if timeout has elapsed.
            if self._state == "open":
                if time.time() - self._last_failure_time >= self.reset_timeout:
                    self._state = "half-open"

            if self._state == "open":
                # Still within timeout window.
                raise self.CircuitBreakerOpen(
                    f"Circuit breaker '{self.name}' is open — call rejected"
                )

            if self._state == "half-open":
                if self._trial_in_flight:
                    # Single-flight: only one trial call is allowed.
                    raise self.CircuitBreakerOpen(
                        f"Circuit breaker '{self.name}' is half-open — trial in progress"
                    )
                # Mark that a trial call is now in-flight.
                self._trial_in_flight = True
                return

            # closed: allow call as normal.
            return

    def __call__(self, func: F) -> F:
        """Use as a decorator around sync functions."""

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self._acquire_permission()
            try:
                result = func(*args, **kwargs)
                self.record_success()
                return result
            except tuple(self._failure_exceptions):
                # Upstream / transient failure: contributes towards opening
                # the breaker.
                self.record_failure()
                raise
            except Exception:
                # Application bug or non-transient local error: do not treat as
                # upstream instability. We still need to clear the half-open
                # trial gate so that future calls are not permanently blocked.
                with self._lock:
                    if self._state == "half-open":
                        self._trial_in_flight = False
                raise

        return wrapper  # type: ignore[return-value]

    def async_call(self, func: F) -> F:
        """Use as a decorator around async functions."""

        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            self._acquire_permission()
            try:
                result = await func(*args, **kwargs)
                self.record_success()
                return result
            except tuple(self._failure_exceptions):
                self.record_failure()
                raise
            except Exception:
                with self._lock:
                    if self._state == "half-open":
                        self._trial_in_flight = False
                raise

        return wrapper  # type: ignore[return-value]

# === Processing Callbacks ===
@dataclass
class ProcessingEvent:
    """Immutable record of a processing pipeline event."""

    event_type: str
    timestamp: float = field(default_factory=time.time)
    file_path: Optional[str] = None
    doc_id: Optional[str] = None
    stage: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    duration_seconds: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a plain dictionary."""
        return {
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "file_path": self.file_path,
            "doc_id": self.doc_id,
            "stage": self.stage,
            "details": self.details,
            "duration_seconds": self.duration_seconds,
            "error": self.error,
        }


class ProcessingCallback:
    """Base class for processing pipeline callbacks.

    Override any of the ``on_*`` methods to hook into the corresponding
    stage.  Methods that are not overridden are silently ignored.

    All methods receive ``**kwargs`` so that future versions can add
    parameters without breaking existing subclasses.
    """

    # ── Parsing stage ─────────────────────────────────────────────
    def on_parse_start(self, file_path: str, parser: str = "", **kwargs: Any) -> None:
        """Called before document parsing begins."""

    def on_parse_complete(
        self,
        file_path: str,
        content_blocks: int = 0,
        doc_id: str = "",
        duration_seconds: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Called after document parsing succeeds."""

    def on_parse_error(
        self, file_path: str, error: BaseException | str = "", **kwargs: Any
    ) -> None:
        """Called when document parsing fails."""

    # ── Text insertion stage ──────────────────────────────────────
    def on_text_insert_start(
        self, file_path: str, text_length: int = 0, **kwargs: Any
    ) -> None:
        """Called before text content is inserted into LightRAG."""

    def on_text_insert_complete(
        self, file_path: str, duration_seconds: float = 0.0, **kwargs: Any
    ) -> None:
        """Called after text content insertion succeeds."""

    # ── Multimodal processing stage ───────────────────────────────
    def on_multimodal_start(
        self, file_path: str, item_count: int = 0, **kwargs: Any
    ) -> None:
        """Called before multimodal content processing begins."""

    def on_multimodal_item_complete(
        self,
        file_path: str,
        item_index: int = 0,
        item_type: str = "",
        total_items: int = 0,
        **kwargs: Any,
    ) -> None:
        """Called after each individual multimodal item is processed."""

    def on_multimodal_complete(
        self,
        file_path: str,
        processed_count: int = 0,
        duration_seconds: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Called after all multimodal content processing completes."""

    # ── Query stage ───────────────────────────────────────────────
    def on_query_start(self, query: str, mode: str = "", **kwargs: Any) -> None:
        """Called before a query is executed."""

    def on_query_complete(
        self,
        query: str,
        mode: str = "",
        duration_seconds: float = 0.0,
        result_length: int = 0,
        **kwargs: Any,
    ) -> None:
        """Called after a query completes."""

    def on_query_error(
        self,
        query: str,
        mode: str = "",
        error: BaseException | str = "",
        **kwargs: Any,
    ) -> None:
        """Called when a query fails."""

    # ── Document complete ─────────────────────────────────────────
    def on_document_complete(
        self,
        file_path: str,
        doc_id: str = "",
        duration_seconds: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Called when the entire document processing pipeline finishes."""

    def on_document_error(
        self,
        file_path: str,
        error: BaseException | str = "",
        stage: str = "",
        **kwargs: Any,
    ) -> None:
        """Called when document processing fails at any stage."""

    # ── Batch processing ──────────────────────────────────────────
    def on_batch_start(self, file_count: int = 0, **kwargs: Any) -> None:
        """Called when batch processing begins."""

    def on_batch_complete(
        self,
        total_files: int = 0,
        successful: int = 0,
        failed: int = 0,
        duration_seconds: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """Called when batch processing completes."""


class MetricsCallback(ProcessingCallback):
    """Built-in callback that collects processing metrics.

    Access aggregated metrics via the :attr:`metrics` attribute.

    Example::

        metrics_cb = MetricsCallback()
        rag.callback_manager.register(metrics_cb)
        # ... process documents ...
        print(metrics_cb.summary())
    """

    def __init__(self) -> None:
        self.metrics: Dict[str, Any] = {
            "documents_processed": 0,
            "documents_failed": 0,
            "total_content_blocks": 0,
            "total_multimodal_items": 0,
            "total_parse_time": 0.0,
            "total_insert_time": 0.0,
            "total_multimodal_time": 0.0,
            "queries_executed": 0,
            "total_query_time": 0.0,
            "errors": [],
        }

    def on_parse_complete(
        self,
        file_path: str,
        content_blocks: int = 0,
        duration_seconds: float = 0.0,
        **kw: Any,
    ) -> None:
        self.metrics["total_content_blocks"] += content_blocks
        self.metrics["total_parse_time"] += duration_seconds

    def on_text_insert_complete(
        self, file_path: str, duration_seconds: float = 0.0, **kw: Any
    ) -> None:
        self.metrics["total_insert_time"] += duration_seconds

    def on_multimodal_complete(
        self,
        file_path: str,
        processed_count: int = 0,
        duration_seconds: float = 0.0,
        **kw: Any,
    ) -> None:
        self.metrics["total_multimodal_items"] += processed_count
        self.metrics["total_multimodal_time"] += duration_seconds

    def on_document_complete(self, file_path: str, **kw: Any) -> None:
        self.metrics["documents_processed"] += 1

    def on_document_error(
        self,
        file_path: str,
        error: BaseException | str = "",
        stage: str = "",
        **kw: Any,
    ) -> None:
        self.metrics["documents_failed"] += 1
        self.metrics["errors"].append(
            {"file": file_path, "error": str(error), "stage": stage}
        )

    def on_query_complete(
        self, query: str, duration_seconds: float = 0.0, **kw: Any
    ) -> None:
        self.metrics["queries_executed"] += 1
        self.metrics["total_query_time"] += duration_seconds

    def on_query_error(
        self, query: str, error: BaseException | str = "", **kw: Any
    ) -> None:
        self.metrics["errors"].append(
            {"file": None, "error": str(error), "stage": "query"}
        )

    def summary(self) -> str:
        """Return a human-readable summary of collected metrics."""
        m = self.metrics
        lines = [
            "DMSUsingRAG Processing Metrics",
            "=" * 40,
            f"Documents processed : {m['documents_processed']}",
            f"Documents failed    : {m['documents_failed']}",
            f"Content blocks      : {m['total_content_blocks']}",
            f"Multimodal items    : {m['total_multimodal_items']}",
            f"Parse time          : {m['total_parse_time']:.2f}s",
            f"Insert time         : {m['total_insert_time']:.2f}s",
            f"Multimodal time     : {m['total_multimodal_time']:.2f}s",
            f"Queries executed    : {m['queries_executed']}",
            f"Query time          : {m['total_query_time']:.2f}s",
        ]
        if m["errors"]:
            lines.append(f"Errors              : {len(m['errors'])}")
            for err in m["errors"][:5]:
                lines.append(f"  - [{err['stage']}] {err['file']}: {err['error']}")
        return "\n".join(lines)

    def reset(self) -> None:
        """Reset all collected metrics."""
        self.__init__()


class CallbackManager:
    """Manages and dispatches events to registered callbacks.

    Thread-safe for registration/unregistration and event logging.
    Event dispatch iterates over a snapshot of currently registered
    callbacks so that callbacks can safely register/unregister others.
    """

    def __init__(self) -> None:
        self._callbacks: List[ProcessingCallback] = []
        self._event_log: List[ProcessingEvent] = []
        self._log_events: bool = False
        self._lock = threading.RLock()

    def register(self, callback: ProcessingCallback) -> None:
        """Register a callback to receive processing events.

        Args:
            callback: An instance of :class:`ProcessingCallback` (or subclass).

        Raises:
            TypeError: If *callback* is not a :class:`ProcessingCallback`.
        """
        if not isinstance(callback, ProcessingCallback):
            raise TypeError(
                f"Expected ProcessingCallback instance, got {type(callback).__name__}"
            )
        with self._lock:
            self._callbacks.append(callback)

    def unregister(self, callback: ProcessingCallback) -> None:
        """Remove a previously registered callback."""
        with self._lock:
            self._callbacks.remove(callback)

    def enable_event_log(self, enabled: bool = True) -> None:
        """Enable or disable internal event logging.

        When enabled, every dispatched event is recorded in
        :attr:`event_log` for later inspection.
        """
        with self._lock:
            self._log_events = enabled

    @property
    def event_log(self) -> List[ProcessingEvent]:
        """Read-only access to the internal event log."""
        with self._lock:
            return list(self._event_log)

    def clear_event_log(self) -> None:
        """Clear the internal event log."""
        with self._lock:
            self._event_log.clear()

    def dispatch(self, event_name: str, **kwargs: Any) -> None:
        """Dispatch an event to all registered callbacks.

        Args:
            event_name: Name of the callback method (e.g., ``"on_parse_start"``).
            **kwargs: Arguments forwarded to the callback method.
        """
        with self._lock:
            callbacks_snapshot = list(self._callbacks)
            log_events = self._log_events
            if log_events:
                event = ProcessingEvent(
                    event_type=event_name,
                    file_path=kwargs.get("file_path"),
                    doc_id=kwargs.get("doc_id"),
                    stage=kwargs.get("stage"),
                    details=kwargs,
                    duration_seconds=kwargs.get("duration_seconds"),
                    error=str(kwargs["error"]) if "error" in kwargs else None,
                )
                self._event_log.append(event)

        for cb in callbacks_snapshot:
            handler = getattr(cb, event_name, None)
            if handler is not None:
                try:
                    handler(**kwargs)
                except Exception:
                    logger.exception(
                        "Error in callback %s.%s",
                        type(cb).__name__,
                        event_name,
                    )

# === LLM & Embedding Client Builders ===

def check_ollama_reachable(host: str = "http://localhost:11434") -> bool:
    """Return True if an Ollama server responds on `/api/version`."""
    import urllib.request

    try:
        urllib.request.urlopen(f"{host.rstrip('/')}/api/version", timeout=2)
        return True
    except Exception:
        return False


def build_models(config: Optional[Dict[str, Any]] = None):
    """Build LLM, vision, and embedding callables from config.yaml and .env."""
    from functools import partial
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc

    models_cfg = (config or {}).get("models", {})
    llm_binding = os.getenv("LLM_BINDING", models_cfg.get("llm_binding", "ollama")).lower()
    llm_model = os.getenv("LLM_MODEL", models_cfg.get("llm_model", "qwen2.5:3b"))
    vision_model = os.getenv("VISION_MODEL", models_cfg.get("vision_model", llm_model))
    llm_host = os.getenv("LLM_BINDING_HOST", models_cfg.get("llm_host", "http://localhost:11434"))
    llm_api_key = os.getenv("LLM_BINDING_API_KEY", "none")

    emb_binding = os.getenv("EMBEDDING_BINDING", models_cfg.get("embedding_binding", "ollama")).lower()
    emb_model = os.getenv("EMBEDDING_MODEL", models_cfg.get("embedding_model", "bge-m3:latest"))
    emb_dim = int(os.getenv("EMBEDDING_DIM", models_cfg.get("embedding_dim", 1024)))
    emb_host = os.getenv("EMBEDDING_BINDING_HOST", models_cfg.get("embedding_host", "http://localhost:11434"))
    emb_api_key = os.getenv("EMBEDDING_BINDING_API_KEY", "none")

    if llm_binding == "ollama":
        from lightrag.llm.ollama import ollama_model_complete

        async def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            kwargs.setdefault("host", llm_host)
            return await ollama_model_complete(
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages or [],
                **kwargs,
            )
    else:
        def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            return openai_complete_if_cache(
                llm_model,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages or [],
                api_key=llm_api_key,
                base_url=llm_host,
                **kwargs,
            )

    def vision_model_func(
        prompt,
        system_prompt=None,
        history_messages=None,
        image_data=None,
        messages=None,
        **kwargs,
    ):
        if messages:
            return openai_complete_if_cache(
                vision_model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=messages,
                api_key=llm_api_key,
                base_url=llm_host,
                **kwargs,
            )
        if image_data:
            payload_messages = []
            if system_prompt:
                payload_messages.append({"role": "system", "content": system_prompt})
            payload_messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                        },
                    ],
                }
            )
            return openai_complete_if_cache(
                vision_model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=payload_messages,
                api_key=llm_api_key,
                base_url=llm_host,
                **kwargs,
            )
        return llm_model_func(prompt, system_prompt, history_messages or [], **kwargs)

    if emb_binding == "ollama":
        from lightrag.llm.ollama import ollama_embed

        embedding_func = EmbeddingFunc(
            embedding_dim=emb_dim,
            max_token_size=8192,
            func=partial(ollama_embed, embed_model=emb_model, host=emb_host),
        )
    else:
        embedding_func = EmbeddingFunc(
            embedding_dim=emb_dim,
            max_token_size=8192,
            func=partial(
                openai_embed.func,
                model=emb_model,
                api_key=emb_api_key,
                base_url=emb_host,
            ),
        )

    return llm_model_func, vision_model_func, embedding_func

__all__ = [
    "retry",
    "async_retry",
    "CircuitBreaker",
    "ProcessingEvent",
    "ProcessingCallback",
    "MetricsCallback",
    "CallbackManager",
    "check_ollama_reachable",
    "build_models",
]
