"""Telemetry port on an OpenTelemetry collector (the Veriton): OTLP over HTTP, FastAPI instrumented."""

from __future__ import annotations

from typing import Any

from evalkit.capabilities import Capabilities


class OtlpTelemetry:
    capabilities = Capabilities(stack="oss", features=frozenset({"otlp"}))

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint.rstrip("/")

    def configure(self, service: str, app: Any = None) -> None:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": service}))
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{self.endpoint}/v1/traces"))
        )
        trace.set_tracer_provider(provider)
        if app is not None:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(app)
