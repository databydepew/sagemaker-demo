"""
KFP v2 pipeline components for the Hydra MLOps pipeline.
"""

from typing import Optional

from kfp import dsl
from kfp.dsl import Dataset, Output


@dsl.component(
    base_image="python:3.10",
    packages_to_install=["google-cloud-storage", "pyyaml"],
)
def preprocess(
    source_type: str,
    train_path: str,
    val_path: str,
    test_path: str,
    test_size: float,
    processed_data: Output[Dataset],
    data_config: Optional[str] = None,
) -> None:
    """Preprocess and validate data for the ML training pipeline.

    Reads train/val/test data from the specified source paths, applies
    optional configuration, validates the data, and writes the consolidated
    output to the processed_data artifact.

    Args:
        source_type: Data source type (e.g. "gcs", "local").
        train_path: Path to training data.
        val_path: Path to validation data.
        test_path: Path to test data.
        test_size: Fraction of data reserved for testing (0-1).
        processed_data: Output Dataset artifact for downstream components.
        data_config: Optional path to a YAML configuration file. May be
            None or empty when no extra config is needed.
    """
    import json
    import logging
    import os

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("preprocess")

    # ---- 1. Load optional config ----------------------------------------
    config: dict = {}
    if data_config:
        logger.info("Loading data config from: %s", data_config)
        if source_type == "gcs" and data_config.startswith("gs://"):
            from google.cloud import storage as gcs_storage

            client = gcs_storage.Client()
            bucket_name = data_config.split("/")[2]
            blob_path = "/".join(data_config.split("/")[3:])
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_path)
            import yaml

            config = yaml.safe_load(blob.download_as_text()) or {}
        else:
            import yaml

            with open(data_config) as fh:
                config = yaml.safe_load(fh) or {}
        logger.info("Loaded config with %d keys", len(config))
    else:
        logger.info("No data_config provided; using defaults.")

    # ---- 2. Validate source paths ---------------------------------------
    split_paths = {
        "train": train_path,
        "val": val_path,
        "test": test_path,
    }

    split_counts: dict = {}

    if source_type == "gcs":
        from google.cloud import storage as gcs_storage

        client = gcs_storage.Client()
        for split_name, gcs_path in split_paths.items():
            if not gcs_path or not gcs_path.startswith("gs://"):
                logger.warning(
                    "Skipping invalid GCS path for %s: %s", split_name, gcs_path
                )
                split_counts[split_name] = 0
                continue

            bucket_name = gcs_path.split("/")[2]
            prefix = "/".join(gcs_path.split("/")[3:])
            if prefix and not prefix.endswith("/"):
                prefix += "/"

            bucket = client.bucket(bucket_name)
            blobs = list(bucket.list_blobs(prefix=prefix))
            count = len(blobs)
            split_counts[split_name] = count
            logger.info(
                "Found %d objects in %s (%s)", count, split_name, gcs_path
            )
    else:
        for split_name, local_path in split_paths.items():
            if local_path and os.path.isdir(local_path):
                count = sum(
                    1
                    for _root, _dirs, files in os.walk(local_path)
                    for _ in files
                )
                split_counts[split_name] = count
                logger.info(
                    "Found %d files in %s (%s)", count, split_name, local_path
                )
            else:
                logger.warning(
                    "Path does not exist for %s: %s", split_name, local_path
                )
                split_counts[split_name] = 0

    total_objects = sum(split_counts.values())
    if total_objects == 0:
        raise RuntimeError(
            "No data objects found across train/val/test splits. "
            "Verify that the provided paths contain data."
        )

    # ---- 3. Write manifest to the output artifact -----------------------
    output_uri = processed_data.uri
    logger.info("Writing processed data manifest to: %s", output_uri)

    manifest = {
        "source_type": source_type,
        "splits": {
            "train": {"path": train_path, "object_count": split_counts.get("train", 0)},
            "val": {"path": val_path, "object_count": split_counts.get("val", 0)},
            "test": {"path": test_path, "object_count": split_counts.get("test", 0)},
        },
        "test_size": test_size,
        "config": config,
        "total_objects": total_objects,
    }

    manifest_json = json.dumps(manifest, indent=2)

    if output_uri.startswith("gs://"):
        from google.cloud import storage as gcs_storage

        client = gcs_storage.Client()
        bucket_name = output_uri.split("/")[2]
        blob_path = "/".join(output_uri.split("/")[3:])
        if not blob_path.endswith("/"):
            blob_path += "/"
        blob_path += "manifest.json"

        bucket = client.bucket(bucket_name)
        bucket.blob(blob_path).upload_from_string(
            manifest_json, content_type="application/json"
        )
        logger.info("Manifest written to gs://%s/%s", bucket_name, blob_path)
    else:
        os.makedirs(output_uri, exist_ok=True)
        manifest_path = os.path.join(output_uri, "manifest.json")
        with open(manifest_path, "w") as fh:
            fh.write(manifest_json)
        logger.info("Manifest written to %s", manifest_path)

    # ---- 4. Set artifact metadata ---------------------------------------
    processed_data.metadata["source_type"] = source_type
    processed_data.metadata["train_path"] = train_path
    processed_data.metadata["val_path"] = val_path
    processed_data.metadata["test_path"] = test_path
    processed_data.metadata["test_size"] = test_size
    processed_data.metadata["total_objects"] = total_objects
    for split_name, count in split_counts.items():
        processed_data.metadata[f"{split_name}_count"] = count

    logger.info(
        "Preprocessing complete. Total objects: %d across %d splits.",
        total_objects,
        len(split_counts),
    )
