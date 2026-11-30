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
baselines     ``ThresholdRuleClassifier`` (temperature > 90 OR vibration_abs > 80).
models        Build model and baseline pipelines (preprocessing + estimator).
metrics       PR-AUC, ROC-AUC, precision, recall, F1 and confusion counts.
training      Fit pipelines on train and record train/validation metrics.
plots         Figures for the model experiments.
importance    Permutation feature importance of fitted pipelines (raw-input
              and model-input levels) on the validation split.
evaluation    Train extra candidate feature sets (e.g. D) for evaluation.
tuning        Chronological hyperparameter tuning (TimeSeriesSplit on the
              training split only).
diagnostics   Validation error analysis helpers (TP/FP/FN/TN, sensor regions).
final_model   Build, save, load and apply the frozen final model.
run_training  Command-line entry point: ``python -m src.modelling.run_training``.
"""
