"""Layer 1: Predictive ML Engine organized with Clean Architecture.

Subpackages:
- ``domain``: entities, T-2 h causal invariants, targets, and decision thresholds.
- ``application``: use cases and port protocols.
- ``infrastructure``: data, ML, calibration, TreeSHAP, and MLflow 3 adapters.
- ``presentation``: CPU-only FastAPI HTTP service and schemas.
"""
