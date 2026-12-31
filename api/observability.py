"""Arize observability integration (Arize Phoenix local OTLP + optional Arize AX cloud).

Automatically instruments LLM extraction calls with OpenTelemetry spans capturing:
  - input text / reference date
  - backend (vllm / transformers / mock) & model name
  - raw output, parsed JSON, schema validity
  - end-to-end latency, prompt/completion token counts, error status

Fails gracefully to a lightweight no-op tracer when OpenTelemetry / Arize packages
or collector endpoints are not installed or enabled.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

logger = logging.getLogger("sovereign_ai.observability")


class ArizeTracer:
    """Thin wrapper around Arize Phoenix / Arize AX OpenTelemetry tracing."""

    def __init__(self) -> None:
        self.enabled: bool = False
        self.mode: str = "disabled"
        self._tracer: Any = None
        self._setup()

    def _setup(self) -> None:
        project_name = os.getenv("ARIZE_PROJECT_NAME", "sovereign-ai-engine")
        phoenix_endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").strip()
        arize_space_id = os.getenv("ARIZE_SPACE_ID", "").strip()
        arize_api_key = os.getenv("ARIZE_API_KEY", "").strip()

        if not phoenix_endpoint and not (arize_space_id and arize_api_key):
            logger.info("Arize tracing disabled (set PHOENIX_COLLECTOR_ENDPOINT or ARIZE_SPACE_ID/ARIZE_API_KEY).")
            return

        # Option 1: Arize AX cloud export via arize-otel
        if arize_space_id and arize_api_key:
            try:
                from arize.otel import register  # type: ignore[import-not-found]
                from opentelemetry import trace  # type: ignore[import-not-found]

                register(
                    space_id=arize_space_id,
                    api_key=arize_api_key,
                    project_name=project_name,
                )
                self._tracer = trace.get_tracer(project_name)
                self.enabled = True
                self.mode = "arize-ax"
                logger.info("Arize AX tracing initialized for project '%s'.", project_name)
                return
            except Exception as exc:
                logger.warning("Failed to initialize Arize AX tracing (%s); falling back.", exc)

        # Option 2: Self-hosted Arize Phoenix collector via phoenix.otel
        if phoenix_endpoint:
            try:
                from opentelemetry import trace  # type: ignore[import-not-found]
                from phoenix.otel import register  # type: ignore[import-not-found]

                register(
                    project_name=project_name,
                    endpoint=phoenix_endpoint,
                    auto_instrument=False,
                )
                self._tracer = trace.get_tracer(project_name)
                self.enabled = True
                self.mode = "arize-phoenix"
                logger.info("Arize Phoenix tracing initialized -> %s", phoenix_endpoint)
            except Exception as exc:
                logger.warning("Failed to initialize Arize Phoenix tracing (%s); continuing with no-op tracer.", exc)

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
        """Yield an OpenTelemetry span (or None when tracing is disabled)."""
        if not self.enabled or self._tracer is None:
            yield None
            return

        with self._tracer.start_as_current_span(name) as otel_span:
            if attributes:
                for key, value in attributes.items():
                    if value is not None:
                        otel_span.set_attribute(key, value if isinstance(value, (bool, int, float, str)) else str(value))
            yield otel_span


def set_span_attributes(span: Any, attributes: dict[str, Any]) -> None:
    """Safely attach OpenInference/Arize semantic attributes to an active span."""
    if span is None:
        return
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (bool, int, float, str)):
            span.set_attribute(key, value)
        else:
            span.set_attribute(key, str(value))
