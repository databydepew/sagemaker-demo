#!/usr/bin/env python3
"""
Data preparation script for SageMaker Object Detection Pipeline.
Prepares datasets in COCO format for training.
"""

import argparse
import yaml
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from preprocessing.data_preprocessor import DataPreprocessor, create_sample_dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for object detection training")
    parser.add_argument("--config", type=str, default="config/data_config.yaml",
                       help="Path to data configuration file")
    parser.add_argument("--dataset-path", type=str, required=True,
                       help="Path to input dataset directory")
    parser.add_argument("--annotations", type=str,
                       help="Path to COCO annotations file")
    parser.add_argument("--output-dir", type=str, default="./processed_data",
                       help="Output directory for processed dataset")
    parser.add_argument("--upload-s3", action="store_true",
                       help="Upload processed dataset to S3")
    parser.add_argument("--s3-bucket", type=str,
                       help="S3 bucket for dataset upload")
    parser.add_argument("--s3-prefix", type=str, default="datasets/object-detection",
                       help="S3 prefix for dataset upload")
    parser.add_argument("--create-sample", action="store_true",
                       help="Create sample dataset for testing")
    parser.add_argument("--train-ratio", type=float, default=0.8,
                       help="Training set ratio (default: 0.8)")
    
    args = parser.parse_args()
    
    # Load configuration
    config = {}
    if Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    # Create sample dataset if requested
    if args.create_sample:
        logger.info("Creating sample dataset...")
        create_sample_dataset(args.dataset_path)
        
        # Create sample images (placeholder)
        sample_dir = Path(args.dataset_path)
        sample_dir.mkdir(exist_ok=True, parents=True)
        
        # Create placeholder image files
        from PIL import Image
        import numpy as np
        
        for i in [1, 2]:
            img = Image.fromarray(
                np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            )
            img.save(sample_dir / f"sample{i}.jpg")
        
        logger.info(f"Sample dataset created in {args.dataset_path}")
        args.annotations = str(sample_dir / "sample_annotations.json")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(config)
    
    # Determine annotations file
    if not args.annotations:
        # Look for annotations in dataset path
        possible_annotations = [
            Path(args.dataset_path) / "annotations.json",
            Path(args.dataset_path) / "annotations" / "instances_train2017.json",
            Path(args.dataset_path) / "coco_annotations.json"
        ]
        
        for ann_file in possible_annotations:
            if ann_file.exists():
                args.annotations = str(ann_file)
                break
        
        if not args.annotations:
            logger.error("No annotations file found. Please specify --annotations")
            return 1
    
    logger.info(f"Using annotations: {args.annotations}")
    
    # Validate input dataset
    logger.info("Validating input dataset...")
    validation_result = preprocessor.validate_dataset(args.annotations)
    
    if not validation_result["valid"]:
        logger.error(f"Dataset validation failed: {validation_result.get('errors', [])}")
        return 1
    
    logger.info(f"Dataset is valid:")
    logger.info(f"  - Images: {validation_result['num_images']}")
    logger.info(f"  - Annotations: {validation_result['num_annotations']}")
    logger.info(f"  - Categories: {validation_result['num_categories']}")
    logger.info(f"  - Classes: {', '.join(validation_result['categories'])}")
    
    # Prepare dataset
    logger.info("Processing dataset...")
    
    try:
        result_paths = preprocessor.prepare_coco_dataset(
            images_dir=args.dataset_path,
            annotations_file=args.annotations,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio
        )
        
        logger.info("Dataset processing completed successfully!")
        logger.info(f"Training data: {result_paths['train_dir']}")
        logger.info(f"Validation data: {result_paths['val_dir']}")
        logger.info(f"Dataset YAML: {result_paths['dataset_yaml']}")
        
        # Validate processed dataset
        logger.info("Validating processed training dataset...")
        train_validation = preprocessor.validate_dataset(result_paths['train_annotations'])
        logger.info("Validating processed validation dataset...")
        val_validation = preprocessor.validate_dataset(result_paths['val_annotations'])
        
        if not (train_validation["valid"] and val_validation["valid"]):
            logger.error("Processed dataset validation failed")
            return 1
        
        # Upload to S3 if requested
        if args.upload_s3:
            if not args.s3_bucket:
                logger.error("S3 bucket required for upload")
                return 1
            
            s3_uri = preprocessor.upload_to_s3(
                local_dir=args.output_dir,
                s3_bucket=args.s3_bucket,
                s3_prefix=args.s3_prefix
            )
            
            logger.info(f"Dataset uploaded to: {s3_uri}")
            
            # Save S3 URI for training pipeline
            with open(Path(args.output_dir) / "s3_dataset_uri.txt", 'w') as f:
                f.write(s3_uri)
        
        # Generate summary
        summary = {
            "dataset_prepared": True,
            "train_images": train_validation["num_images"],
            "val_images": val_validation["num_images"],
            "train_annotations": train_validation["num_annotations"],
            "val_annotations": val_validation["num_annotations"],
            "num_classes": train_validation["num_categories"],
            "class_names": train_validation["categories"],
            "output_directory": args.output_dir,
            "dataset_yaml": result_paths['dataset_yaml']
        }
        
        if args.upload_s3:
            summary["s3_uri"] = s3_uri
        
        # Save summary
        summary_file = Path(args.output_dir) / "dataset_summary.yaml"
        with open(summary_file, 'w') as f:
            yaml.dump(summary, f, default_flow_style=False)
        
        logger.info(f"Dataset summary saved to: {summary_file}")
        logger.info("Data preparation completed successfully!")
        
        return 0
        
    except Exception as e:
        logger.error(f"Dataset processing failed: {str(e)}")
        return 1


if __name__ == "__main__":
    exit(main())