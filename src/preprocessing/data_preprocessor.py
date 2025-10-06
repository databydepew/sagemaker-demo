"""
Data preprocessing utilities for object detection pipeline.
Converts various dataset formats to COCO format and validates annotations.
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
from PIL import Image
import boto3
from pycocotools.coco import COCO
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles data preprocessing for object detection training."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.s3_client = boto3.client('s3')
        
    def prepare_coco_dataset(self, 
                           images_dir: str, 
                           annotations_file: str,
                           output_dir: str,
                           train_ratio: float = 0.8) -> Dict[str, str]:
        """
        Prepare COCO format dataset for training.
        
        Args:
            images_dir: Directory containing images
            annotations_file: COCO annotations JSON file
            output_dir: Output directory for processed data
            train_ratio: Ratio for train/validation split
            
        Returns:
            Dictionary with paths to train/val datasets
        """
        logger.info("Starting COCO dataset preparation...")
        
        # Load COCO annotations
        coco = COCO(annotations_file)
        
        # Create output directories
        train_dir = Path(output_dir) / "train"
        val_dir = Path(output_dir) / "val"
        
        for split_dir in [train_dir, val_dir]:
            (split_dir / "images").mkdir(parents=True, exist_ok=True)
            (split_dir / "labels").mkdir(parents=True, exist_ok=True)
        
        # Get all image IDs and split
        image_ids = list(coco.imgs.keys())
        split_idx = int(len(image_ids) * train_ratio)
        
        train_ids = image_ids[:split_idx]
        val_ids = image_ids[split_idx:]
        
        # Process training set
        train_annotations = self._process_split(
            coco, train_ids, images_dir, train_dir
        )
        
        # Process validation set
        val_annotations = self._process_split(
            coco, val_ids, images_dir, val_dir
        )
        
        # Save annotations
        self._save_coco_annotations(train_annotations, train_dir / "annotations.json")
        self._save_coco_annotations(val_annotations, val_dir / "annotations.json")
        
        # Generate class names file
        self._generate_class_names(coco, output_dir)
        
        # Generate dataset YAML for YOLOv8
        self._generate_yolo_yaml(coco, output_dir)
        
        logger.info("Dataset preparation completed successfully")
        
        return {
            "train_dir": str(train_dir),
            "val_dir": str(val_dir),
            "train_annotations": str(train_dir / "annotations.json"),
            "val_annotations": str(val_dir / "annotations.json"),
            "class_names": str(Path(output_dir) / "class_names.txt"),
            "dataset_yaml": str(Path(output_dir) / "dataset.yaml")
        }
    
    def _process_split(self, coco: COCO, image_ids: List[int], 
                      images_dir: str, output_dir: Path) -> Dict:
        """Process a data split (train/val)."""
        
        annotations = {
            "images": [],
            "annotations": [],
            "categories": coco.dataset["categories"]
        }
        
        ann_id = 0
        
        for img_id in image_ids:
            img_info = coco.imgs[img_id]
            
            # Copy image file
            src_path = Path(images_dir) / img_info["file_name"]
            dst_path = output_dir / "images" / img_info["file_name"]
            
            if src_path.exists():
                shutil.copy2(src_path, dst_path)
                
                # Add image info
                annotations["images"].append(img_info)
                
                # Get annotations for this image
                ann_ids = coco.getAnnIds(imgIds=img_id)
                img_anns = coco.loadAnns(ann_ids)
                
                # Convert to YOLOv8 format and add to annotations
                yolo_labels = []
                for ann in img_anns:
                    # Add to COCO format
                    ann["id"] = ann_id
                    annotations["annotations"].append(ann)
                    ann_id += 1
                    
                    # Convert to YOLO format
                    yolo_label = self._coco_to_yolo(ann, img_info)
                    if yolo_label:
                        yolo_labels.append(yolo_label)
                
                # Save YOLO format labels
                label_file = output_dir / "labels" / f"{Path(img_info['file_name']).stem}.txt"
                with open(label_file, 'w') as f:
                    for label in yolo_labels:
                        f.write(f"{label[0]} {' '.join(map(str, label[1:]))}\n")
        
        return annotations
    
    def _coco_to_yolo(self, annotation: Dict, image_info: Dict) -> Optional[Tuple]:
        """Convert COCO annotation to YOLO format."""
        
        bbox = annotation["bbox"]  # [x, y, width, height]
        img_width = image_info["width"]
        img_height = image_info["height"]
        
        # Convert to YOLO format (normalized center coordinates + width/height)
        center_x = (bbox[0] + bbox[2] / 2) / img_width
        center_y = (bbox[1] + bbox[3] / 2) / img_height
        width = bbox[2] / img_width
        height = bbox[3] / img_height
        
        # Category ID (0-based for YOLO)
        category_id = annotation["category_id"] - 1  # COCO is 1-based, YOLO is 0-based
        
        return (category_id, center_x, center_y, width, height)
    
    def _save_coco_annotations(self, annotations: Dict, file_path: Path):
        """Save annotations in COCO format."""
        with open(file_path, 'w') as f:
            json.dump(annotations, f, indent=2)
    
    def _generate_class_names(self, coco: COCO, output_dir: str):
        """Generate class names file."""
        categories = coco.dataset["categories"]
        class_names = [cat["name"] for cat in sorted(categories, key=lambda x: x["id"])]
        
        with open(Path(output_dir) / "class_names.txt", 'w') as f:
            for name in class_names:
                f.write(f"{name}\n")
    
    def _generate_yolo_yaml(self, coco: COCO, output_dir: str):
        """Generate dataset YAML for YOLOv8."""
        categories = coco.dataset["categories"]
        class_names = [cat["name"] for cat in sorted(categories, key=lambda x: x["id"])]
        
        yaml_content = f"""# Dataset configuration for YOLOv8 Object Detection
path: {output_dir}
train: train/images
val: val/images

# Number of classes
nc: {len(class_names)}

# Class names
names:
"""
        for i, name in enumerate(class_names):
            yaml_content += f"  {i}: {name}\n"
        
        with open(Path(output_dir) / "dataset.yaml", 'w') as f:
            f.write(yaml_content)
    
    def validate_dataset(self, annotations_file: str) -> Dict:
        """Validate COCO format dataset."""
        
        logger.info("Validating dataset...")
        
        try:
            coco = COCO(annotations_file)
            
            validation_results = {
                "valid": True,
                "num_images": len(coco.imgs),
                "num_annotations": len(coco.anns),
                "num_categories": len(coco.cats),
                "categories": [cat["name"] for cat in coco.cats.values()],
                "errors": []
            }
            
            # Check for empty annotations
            if validation_results["num_annotations"] == 0:
                validation_results["errors"].append("No annotations found")
                validation_results["valid"] = False
            
            # Check for missing images
            missing_images = []
            for img_info in coco.imgs.values():
                if not Path(img_info.get("file_name", "")).exists():
                    missing_images.append(img_info["file_name"])
            
            if missing_images:
                validation_results["errors"].append(f"Missing images: {missing_images[:5]}...")
                validation_results["valid"] = False
            
            # Check annotation validity
            for ann_id, ann in coco.anns.items():
                if "bbox" not in ann or len(ann["bbox"]) != 4:
                    validation_results["errors"].append(f"Invalid bbox in annotation {ann_id}")
                    validation_results["valid"] = False
                    break
            
            logger.info(f"Validation completed. Valid: {validation_results['valid']}")
            return validation_results
            
        except Exception as e:
            logger.error(f"Validation failed: {str(e)}")
            return {
                "valid": False,
                "error": str(e)
            }
    
    def upload_to_s3(self, local_dir: str, s3_bucket: str, s3_prefix: str) -> str:
        """Upload processed dataset to S3."""
        
        logger.info(f"Uploading dataset to s3://{s3_bucket}/{s3_prefix}")
        
        local_path = Path(local_dir)
        uploaded_files = 0
        
        for file_path in local_path.rglob("*"):
            if file_path.is_file():
                relative_path = file_path.relative_to(local_path)
                s3_key = f"{s3_prefix}/{relative_path}".replace("\\", "/")
                
                self.s3_client.upload_file(
                    str(file_path), s3_bucket, s3_key
                )
                uploaded_files += 1
        
        s3_uri = f"s3://{s3_bucket}/{s3_prefix}"
        logger.info(f"Upload completed. {uploaded_files} files uploaded to {s3_uri}")
        
        return s3_uri


def create_sample_dataset(output_dir: str):
    """Create a sample COCO dataset for testing."""
    
    logger.info("Creating sample dataset...")
    
    # Create sample annotations
    sample_annotations = {
        "images": [
            {
                "id": 1,
                "file_name": "sample1.jpg",
                "width": 640,
                "height": 480
            },
            {
                "id": 2,
                "file_name": "sample2.jpg",
                "width": 640,
                "height": 480
            }
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100, 100, 200, 150],
                "area": 30000,
                "iscrowd": 0
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 2,
                "bbox": [50, 75, 180, 120],
                "area": 21600,
                "iscrowd": 0
            }
        ],
        "categories": [
            {"id": 1, "name": "person", "supercategory": "human"},
            {"id": 2, "name": "car", "supercategory": "vehicle"}
        ]
    }
    
    # Save sample annotations
    os.makedirs(output_dir, exist_ok=True)
    with open(Path(output_dir) / "sample_annotations.json", 'w') as f:
        json.dump(sample_annotations, f, indent=2)
    
    logger.info(f"Sample dataset created at {output_dir}")


if __name__ == "__main__":
    # Create sample dataset for testing
    create_sample_dataset("./data/sample")