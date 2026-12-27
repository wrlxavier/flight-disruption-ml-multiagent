"""ML Engine presentation layer.

Responsibility:
    CPU-only FastAPI application, HTTP routes (``/health``, ``/ready``,
    ``/v1/predict/tactical``, ``/v1/replay/scenarios``, backup flights), request and
    response schemas, OpenAPI export, and HTTP error mapping.

Allowed dependencies:
    Python standard library, ``flight_ml.domain``, ``flight_ml.application``,
    ``flight_ml.infrastructure``, ``common``, and approved web/serialization libraries.
"""
