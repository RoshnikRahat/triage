"""
Unified logging for inference results.

Saves metrics and tables locally, with optional MLflow logging.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd


def log_results(
    output_dir: str,
    metrics: Dict,
    tables: List[Tuple[str, pd.DataFrame]],
    use_mlflow: bool = False,
    mlflow_experiment: Optional[str] = None,
    mlflow_run_name: Optional[str] = None,
    run_config: Optional[Dict] = None,
) -> None:
    """
    Log metrics and tables locally, with optional MLflow logging.

    Args:
        output_dir: Directory to save results (will be created if needed)
        metrics: Dictionary of metrics to save as JSON
        tables: List of (name, dataframe) tuples to save as CSV
        use_mlflow: Whether to log to MLflow
        mlflow_experiment: MLflow experiment name (required if use_mlflow=True)
        mlflow_run_name: MLflow run name (required if use_mlflow=True)
        run_config: Optional config dict to log as MLflow params
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save metrics as JSON
    metrics_file = output_path / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✓ Saved metrics to {metrics_file}")

    # Save each table as CSV
    for name, df in tables:
        table_file = output_path / f"{name}.csv"
        df.to_csv(table_file, index=False)
        print(f"✓ Saved {name} to {table_file}")

    # Optional MLflow logging
    if use_mlflow:
        import mlflow

        mlflow.set_experiment(mlflow_experiment)
        with mlflow.start_run(run_name=mlflow_run_name):
            if run_config:
                mlflow.log_params(run_config)

            # Log only accuracy metrics to MLflow (keep dashboard clean)
            # All metrics are still saved to metrics.json on disk
            accuracy_metrics = {
                k: v for k, v in metrics.items()
                if isinstance(v, (int, float)) and "accuracy" in k
            }
            if accuracy_metrics:
                mlflow.log_metrics(accuracy_metrics)

            # Log tables as artifacts
            for name, df in tables:
                try:
                    mlflow.log_table(data=df, artifact_file=f"{name}.json")
                    print(f"✓ Logged table {name} ({len(df)} rows)")
                except Exception as e:
                    print(f"✗ ERROR logging table {name}: {e}")

        print("✓ Logged to MLflow")

