"""
Hydra MLOps Pipeline definition for Vertex AI.
"""

from typing import Optional

from kfp import dsl

from src.pipeline.components import preprocess


@dsl.pipeline(
    name="hydra-mlops-pipeline",
    description="End-to-end MLOps pipeline for object detection.",
)
def hydra_mlops_pipeline(
    source_type: str = "gcs",
    train_path: str = "",
    val_path: str = "",
    test_path: str = "",
    test_size: float = 0.2,
    data_config: Optional[str] = None,
) -> None:
    """Define the Hydra MLOps pipeline graph.

    Args:
        source_type: Data source type ("gcs" or "local").
        train_path: Path to training data.
        val_path: Path to validation data.
        test_path: Path to test data.
        test_size: Fraction reserved for testing.
        data_config: Optional YAML config path for preprocessing.
    """
    preprocess_task = preprocess(
        source_type=source_type,
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        test_size=test_size,
        data_config=data_config,
    )
    preprocess_task.set_display_name("Preprocess Data")
