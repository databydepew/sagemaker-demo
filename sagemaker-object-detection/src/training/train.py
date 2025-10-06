#!/usr/bin/env python3
"""
SageMaker training script for object detection using YOLOv8.
Supports distributed training and hyperparameter tuning.
"""

import os
import json
import yaml
import argparse
import logging
import torch
import boto3
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG
import numpy as np
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SageMakerYOLOTrainer:
    """YOLOv8 trainer optimized for SageMaker environment."""
    
    def __init__(self, hyperparameters: dict):
        self.hyperparameters = hyperparameters
        self.model_dir = os.environ.get('SM_MODEL_DIR', '/opt/ml/model')
        self.data_dir = os.environ.get('SM_CHANNEL_TRAINING', '/opt/ml/input/data/training')
        self.output_dir = os.environ.get('SM_OUTPUT_DATA_DIR', '/opt/ml/output')
        
        # SageMaker distributed training
        self.num_gpus = int(os.environ.get('SM_NUM_GPUS', 0))
        self.current_host = os.environ.get('SM_CURRENT_HOST', 'algo-1')
        self.hosts = json.loads(os.environ.get('SM_HOSTS', '["algo-1"]'))
        self.is_master = self.current_host == self.hosts[0]
        
        # Setup device
        self.device = 'cuda' if torch.cuda.is_available() and self.num_gpus > 0 else 'cpu'
        
        logger.info(f"Initializing trainer on {self.current_host}")
        logger.info(f"Available GPUs: {self.num_gpus}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Hyperparameters: {self.hyperparameters}")
        
    def load_dataset_config(self) -> str:
        """Load and configure dataset YAML file."""
        
        # Look for dataset YAML file
        dataset_yaml_candidates = [
            Path(self.data_dir) / "dataset.yaml",
            Path(self.data_dir) / "data.yaml",
            Path(self.data_dir) / "config.yaml"
        ]
        
        dataset_yaml = None
        for candidate in dataset_yaml_candidates:
            if candidate.exists():
                dataset_yaml = str(candidate)
                break
        
        if not dataset_yaml:
            # Create dataset YAML from directory structure
            dataset_yaml = self._create_dataset_yaml()
        
        logger.info(f"Using dataset config: {dataset_yaml}")
        return dataset_yaml
    
    def _create_dataset_yaml(self) -> str:
        """Create dataset YAML from directory structure."""
        
        # Find train and val directories
        train_dir = None
        val_dir = None
        
        for subdir in Path(self.data_dir).iterdir():
            if subdir.is_dir():
                if 'train' in subdir.name.lower():
                    train_dir = subdir / "images" if (subdir / "images").exists() else subdir
                elif 'val' in subdir.name.lower():
                    val_dir = subdir / "images" if (subdir / "images").exists() else subdir
        
        if not train_dir:
            train_dir = Path(self.data_dir) / "train" / "images"
        if not val_dir:
            val_dir = Path(self.data_dir) / "val" / "images"
        
        # Detect classes from class_names.txt or labels
        class_names = self._detect_classes()
        
        # Create dataset YAML
        dataset_config = {
            'path': self.data_dir,
            'train': str(train_dir.relative_to(self.data_dir)),
            'val': str(val_dir.relative_to(self.data_dir)),
            'nc': len(class_names),
            'names': {i: name for i, name in enumerate(class_names)}
        }
        
        dataset_yaml_path = Path(self.data_dir) / "dataset.yaml"
        with open(dataset_yaml_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
        
        logger.info(f"Created dataset YAML: {dataset_yaml_path}")
        return str(dataset_yaml_path)
    
    def _detect_classes(self) -> list:
        """Detect class names from dataset."""
        
        # Try to load from class_names.txt
        class_names_file = Path(self.data_dir) / "class_names.txt"
        if class_names_file.exists():
            with open(class_names_file, 'r') as f:
                return [line.strip() for line in f.readlines() if line.strip()]
        
        # Try to detect from COCO annotations
        for ann_file in Path(self.data_dir).rglob("*.json"):
            try:
                with open(ann_file, 'r') as f:
                    data = json.load(f)
                    if 'categories' in data:
                        categories = sorted(data['categories'], key=lambda x: x['id'])
                        return [cat['name'] for cat in categories]
            except:
                continue
        
        # Default classes for demo
        logger.warning("Could not detect classes, using default classes")
        return ["person", "car", "bike", "truck"]
    
    def setup_model(self) -> YOLO:
        """Initialize YOLOv8 model."""
        
        model_size = self.hyperparameters.get('model_size', 'yolov8n.pt')
        pretrained = self.hyperparameters.get('pretrained', True)
        
        logger.info(f"Loading model: {model_size}")
        
        # Load pretrained model or create new one
        if pretrained and model_size in ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt']:
            model = YOLO(model_size)
        else:
            # Load custom model or create from scratch
            model = YOLO(model_size)
        
        return model
    
    def configure_training(self) -> dict:
        """Configure training parameters."""
        
        # Base configuration
        train_config = {
            'epochs': self.hyperparameters.get('epochs', 100),
            'imgsz': self.hyperparameters.get('imgsz', 640),
            'batch': self.hyperparameters.get('batch_size', 16),
            'device': self.device,
            'workers': self.hyperparameters.get('workers', 8),
            'project': self.output_dir,
            'name': 'yolov8_training',
            'exist_ok': True,
            'save': True,
            'save_period': self.hyperparameters.get('save_period', 10),
            'cache': False,  # Disable cache for SageMaker
            'rect': False,   # Disable rectangular training for distributed
            'resume': False,
            'nosave': False,
            'noval': False,
            'noautoanchor': False,
            'evolve': False,
            'bucket': '',
            'cfg': None,
            'weights': None,
            'single_cls': self.hyperparameters.get('single_cls', False),
            'optimizer': self.hyperparameters.get('optimizer', 'SGD'),
            'verbose': True,
            'seed': self.hyperparameters.get('seed', 0),
            'deterministic': self.hyperparameters.get('deterministic', True),
            'plots': True,
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': self.hyperparameters.get('dropout', 0.0),
        }
        
        # Optimizer parameters
        if 'lr0' in self.hyperparameters:
            train_config['lr0'] = self.hyperparameters['lr0']
        if 'lrf' in self.hyperparameters:
            train_config['lrf'] = self.hyperparameters['lrf']
        if 'momentum' in self.hyperparameters:
            train_config['momentum'] = self.hyperparameters['momentum']
        if 'weight_decay' in self.hyperparameters:
            train_config['weight_decay'] = self.hyperparameters['weight_decay']
        
        # Augmentation parameters
        if 'hsv_h' in self.hyperparameters:
            train_config['hsv_h'] = self.hyperparameters['hsv_h']
        if 'hsv_s' in self.hyperparameters:
            train_config['hsv_s'] = self.hyperparameters['hsv_s']
        if 'hsv_v' in self.hyperparameters:
            train_config['hsv_v'] = self.hyperparameters['hsv_v']
        if 'degrees' in self.hyperparameters:
            train_config['degrees'] = self.hyperparameters['degrees']
        if 'translate' in self.hyperparameters:
            train_config['translate'] = self.hyperparameters['translate']
        if 'scale' in self.hyperparameters:
            train_config['scale'] = self.hyperparameters['scale']
        if 'shear' in self.hyperparameters:
            train_config['shear'] = self.hyperparameters['shear']
        if 'perspective' in self.hyperparameters:
            train_config['perspective'] = self.hyperparameters['perspective']
        if 'flipud' in self.hyperparameters:
            train_config['flipud'] = self.hyperparameters['flipud']
        if 'fliplr' in self.hyperparameters:
            train_config['fliplr'] = self.hyperparameters['fliplr']
        if 'mosaic' in self.hyperparameters:
            train_config['mosaic'] = self.hyperparameters['mosaic']
        if 'mixup' in self.hyperparameters:
            train_config['mixup'] = self.hyperparameters['mixup']
        if 'copy_paste' in self.hyperparameters:
            train_config['copy_paste'] = self.hyperparameters['copy_paste']
        
        # Multi-GPU training
        if self.num_gpus > 1:
            train_config['device'] = list(range(self.num_gpus))
        
        logger.info(f"Training configuration: {train_config}")
        return train_config
    
    def train(self):
        """Execute training process."""
        
        try:
            # Load dataset configuration
            dataset_yaml = self.load_dataset_config()
            
            # Setup model
            model = self.setup_model()
            
            # Configure training
            train_config = self.configure_training()
            
            # Start training
            logger.info("Starting training...")
            results = model.train(data=dataset_yaml, **train_config)
            
            # Save training results
            self._save_results(results)
            
            # Save model artifacts
            self._save_model_artifacts(model, results)
            
            logger.info("Training completed successfully!")
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise
    
    def _save_results(self, results):
        """Save training results and metrics."""
        
        # Save training metrics
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
        else:
            metrics = {}
        
        metrics_file = Path(self.output_dir) / "metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        
        logger.info(f"Training metrics saved to: {metrics_file}")
    
    def _save_model_artifacts(self, model, results):
        """Save model artifacts for SageMaker."""
        
        # Copy best model to model directory
        if hasattr(results, 'save_dir'):
            best_model = Path(results.save_dir) / "weights" / "best.pt"
            if best_model.exists():
                import shutil
                shutil.copy2(best_model, Path(self.model_dir) / "model.pt")
                logger.info(f"Best model saved to: {self.model_dir}/model.pt")
        
        # Save model configuration
        model_config = {
            'model_type': 'YOLOv8',
            'model_size': self.hyperparameters.get('model_size', 'yolov8n.pt'),
            'num_classes': len(self._detect_classes()),
            'class_names': self._detect_classes(),
            'input_size': self.hyperparameters.get('imgsz', 640),
            'training_params': self.hyperparameters,
            'framework': 'ultralytics',
            'pytorch_version': torch.__version__,
            'creation_time': datetime.now().isoformat()
        }
        
        config_file = Path(self.model_dir) / "model_config.json"
        with open(config_file, 'w') as f:
            json.dump(model_config, f, indent=2)
        
        # Save inference code
        self._save_inference_code()
        
        logger.info(f"Model artifacts saved to: {self.model_dir}")
    
    def _save_inference_code(self):
        """Save inference code for deployment."""
        
        inference_code = '''import torch
import json
import logging
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io
import base64

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def model_fn(model_dir):
    """Load the model for SageMaker inference.
    
    Args:
        model_dir (str): Path to the model directory
        
    Returns:
        dict: Dictionary containing model and config
    """
    try:
        logger.info(f"Loading model from: {model_dir}")
        
        # Load model
        model_path = f"{model_dir}/model.pt"
        model = YOLO(model_path)
        
        # Load model config
        try:
            with open(f"{model_dir}/model_config.json", 'r') as f:
                config = json.load(f)
        except FileNotFoundError:
            logger.warning("Model config not found, using defaults")
            config = {
                "class_names": ["object"],
                "input_size": 640,
                "num_classes": 1
            }
        
        logger.info(f"Model loaded successfully with {config['num_classes']} classes")
        return {"model": model, "config": config}
        
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

def input_fn(request_body, content_type):
    """Parse input data for SageMaker inference.
    
    Args:
        request_body: Raw request body
        content_type (str): Content type of the request
        
    Returns:
        dict: Parsed input data with image and parameters
    """
    logger.info(f"Processing input with content type: {content_type}")
    
    try:
        if content_type == 'application/json':
            input_data = json.loads(request_body)
            
            # Handle different input formats
            if 'image' in input_data:
                return {
                    'image': input_data['image'],
                    'parameters': input_data.get('parameters', {})
                }
            elif 'images' in input_data:
                return {
                    'images': input_data['images'],
                    'parameters': input_data.get('parameters', {})
                }
            else:
                raise ValueError("Input must contain 'image' or 'images' field")
        
        elif content_type in ['image/jpeg', 'image/png', 'image/jpg']:
            return {'image': request_body, 'parameters': {}}
        
        else:
            raise ValueError(f"Unsupported content type: {content_type}")
            
    except Exception as e:
        logger.error(f"Input parsing failed: {str(e)}")
        raise

def predict_fn(input_data, model_dict):
    """Run inference using the loaded model.
    
    Args:
        input_data: Parsed input data
        model_dict (dict): Dictionary containing model and config
        
    Returns:
        dict: Prediction results
    """
    try:
        model = model_dict["model"]
        config = model_dict["config"]
        
        # Extract parameters
        parameters = input_data.get('parameters', {})
        confidence_threshold = parameters.get('confidence_threshold', 0.25)
        iou_threshold = parameters.get('iou_threshold', 0.45)
        max_detections = parameters.get('max_detections', 1000)
        
        def preprocess_image(image_input):
            """Preprocess image input."""
            if isinstance(image_input, str):
                # Base64 encoded image
                if image_input.startswith('data:image'):
                    image_input = image_input.split(',')[1]
                image_data = base64.b64decode(image_input)
                image = Image.open(io.BytesIO(image_data))
            elif isinstance(image_input, bytes):
                # Raw image bytes
                image = Image.open(io.BytesIO(image_input))
            else:
                raise ValueError(f"Unsupported image input type: {type(image_input)}")
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            return image
        
        def parse_results(result):
            """Parse YOLOv8 results."""
            predictions = []
            if result.boxes is not None:
                boxes = result.boxes
                for i in range(len(boxes)):
                    bbox = boxes.xyxy[i].cpu().numpy().tolist()
                    confidence = float(boxes.conf[i].cpu().numpy())
                    class_id = int(boxes.cls[i].cpu().numpy())
                    class_name = (config['class_names'][class_id] 
                                if class_id < len(config['class_names']) 
                                else f'class_{class_id}')
                    
                    # Calculate additional metrics
                    x1, y1, x2, y2 = bbox
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    
                    predictions.append({
                        'bbox': bbox,  # [x1, y1, x2, y2]
                        'bbox_center': [center_x, center_y, width, height],
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': class_name,
                        'area': area
                    })
            
            # Sort by confidence
            predictions.sort(key=lambda x: x['confidence'], reverse=True)
            return predictions
        
        # Handle single image
        if 'image' in input_data:
            image = preprocess_image(input_data['image'])
            results = model(
                image,
                conf=confidence_threshold,
                iou=iou_threshold,
                max_det=max_detections
            )
            predictions = parse_results(results[0])
            logger.info(f"Found {len(predictions)} detections")
            return {'predictions': predictions}
        
        # Handle batch images
        elif 'images' in input_data:
            images = [preprocess_image(img) for img in input_data['images']]
            results = model(
                images,
                conf=confidence_threshold,
                iou=iou_threshold,
                max_det=max_detections
            )
            batch_predictions = [parse_results(result) for result in results]
            logger.info(f"Processed {len(batch_predictions)} images")
            return {'batch_predictions': batch_predictions}
        
        else:
            raise ValueError("Input must contain 'image' or 'images'")
            
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise

def output_fn(predictions, accept):
    """Format output for SageMaker inference.
    
    Args:
        predictions: Prediction results
        accept (str): Accept content type
        
    Returns:
        tuple: (formatted_output, content_type)
    """
    try:
        if accept == 'application/json':
            return json.dumps(predictions, indent=2), accept
        else:
            raise ValueError(f"Unsupported accept type: {accept}")
            
    except Exception as e:
        logger.error(f"Output formatting failed: {str(e)}")
        raise
'''
        
        with open(Path(self.model_dir) / "inference.py", 'w') as f:
            f.write(inference_code)


def parse_hyperparameters():
    """Parse hyperparameters from SageMaker environment."""
    
    # SageMaker passes hyperparameters as environment variables
    hyperparameters = {}
    
    # Parse from SM_HPS if available
    if 'SM_HPS' in os.environ:
        hyperparameters.update(json.loads(os.environ['SM_HPS']))
    
    # Parse individual hyperparameters
    hp_mapping = {
        'epochs': ('SM_HP_EPOCHS', int, 100),
        'batch_size': ('SM_HP_BATCH_SIZE', int, 16),
        'imgsz': ('SM_HP_IMGSZ', int, 640),
        'lr0': ('SM_HP_LR0', float, 0.01),
        'lrf': ('SM_HP_LRF', float, 0.01),
        'momentum': ('SM_HP_MOMENTUM', float, 0.937),
        'weight_decay': ('SM_HP_WEIGHT_DECAY', float, 0.0005),
        'optimizer': ('SM_HP_OPTIMIZER', str, 'SGD'),
        'model_size': ('SM_HP_MODEL_SIZE', str, 'yolov8n.pt'),
        'pretrained': ('SM_HP_PRETRAINED', lambda x: x.lower() == 'true', True),
        'seed': ('SM_HP_SEED', int, 0),
        'workers': ('SM_HP_WORKERS', int, 8),
        'dropout': ('SM_HP_DROPOUT', float, 0.0),
    }
    
    for param, (env_var, dtype, default) in hp_mapping.items():
        if env_var in os.environ:
            try:
                hyperparameters[param] = dtype(os.environ[env_var])
            except:
                hyperparameters[param] = default
        elif param not in hyperparameters:
            hyperparameters[param] = default
    
    return hyperparameters


def main():
    """Main training function."""
    
    # Parse hyperparameters
    hyperparameters = parse_hyperparameters()
    
    # Initialize trainer
    trainer = SageMakerYOLOTrainer(hyperparameters)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()