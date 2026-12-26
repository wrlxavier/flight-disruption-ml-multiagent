"""ML Engine infrastructure layer.

Responsibility:
    Concrete adapters implementing application ports: Polars sanitization and
    point-in-time feature pipelines, LightGBM + calibrator + C++ TreeSHAP inference,
    MLflow 3 registry alias loading, and schedule/replay storage adapters.

Allowed dependencies:
    Python standard library, ``flight_ml.domain``, ``flight_ml.application``,
    ``common``, and approved ML/data libraries. Must never import
    ``flight_ml.presentation``.
"""
