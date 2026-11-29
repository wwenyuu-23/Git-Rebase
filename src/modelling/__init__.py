"""Modelling package: leakage-safe data preparation for model training.

Modules
-------
config        Load and validate ``config/modelling.yaml``.
data          Load the feature-engineered CSV, restore missing temperatures,
              split by the existing chronological ``data_split`` column and
              build X / y.
transformers  scikit-learn transformers: train-fitted ``GroupMedianImputer``,
              stateless ``ThresholdFeatureEngineer`` and ``ColumnSelector``.
pipeline      Assemble the preprocessing pipeline for feature set A, B or C.
"""
