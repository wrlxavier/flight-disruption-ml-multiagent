"""Layer 2: Deterministic FastMCP 4 tool bridge.

Flat, functional package exposing Pydantic-typed deterministic tools over
Streamable HTTP. Consumes the Layer 1 ML API over HTTP and shares pure rules from
``duty_of_care``. Must never import ``flight_ml`` internals.
"""
