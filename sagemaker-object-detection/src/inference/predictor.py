"""
Inference script for SageMaker object detection model.
Handles real-time and batch predictions.
"""

import torch
import json
import logging
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io
import base64
import boto3
from typing import Dict, List, Any, Union

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ObjectDetectionPredictor:
    """Object detection predictor for SageMaker endpoints."""
    
    def __init__(self, model_dir: str = "/opt/ml/model"):
        self.model_dir = Path(model_dir)
        self.model = None
        self.config = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        logger.info(f"Initializing predictor with device: {self.device}")
        
    def load_model(self):
        """Load the trained model and configuration."""
        
        try:
            # Load model
            model_path = self.model_dir / "model.pt"
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            logger.info(f"Loading model from: {model_path}")
            self.model = YOLO(str(model_path))
            
            # Load configuration
            config_path = self.model_dir / "model_config.json"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    self.config = json.load(f)
            else:
                logger.warning("Model config not found, using defaults")
                self.config = {
                    "class_names": ["object"],
                    "input_size": 640,
                    "num_classes": 1
                }
            
            logger.info(f"Model loaded successfully with {self.config['num_classes']} classes")
            logger.info(f"Classes: {self.config['class_names']}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def preprocess_image(self, image_input: Union[Image.Image, str, bytes]) -> Image.Image:
        """Preprocess input image."""
        
        if isinstance(image_input, str):
            # Base64 encoded image
            if image_input.startswith('data:image'):
                image_input = image_input.split(',')[1]
            image_data = base64.b64decode(image_input)
            image = Image.open(io.BytesIO(image_data))
        elif isinstance(image_input, bytes):
            # Raw image bytes
            image = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, Image.Image):
            # PIL Image
            image = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        return image
    
    def predict(self, 
                image: Union[Image.Image, str, bytes],
                confidence_threshold: float = 0.25,
                iou_threshold: float = 0.45,
                max_detections: int = 1000) -> List[Dict[str, Any]]:
        """Run inference on a single image."""
        
        if self.model is None:
            self.load_model()
        
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Run inference
            results = self.model(
                processed_image,
                conf=confidence_threshold,
                iou=iou_threshold,
                max_det=max_detections,
                device=self.device
            )
            
            # Parse results
            predictions = self._parse_results(results[0])
            
            logger.info(f"Found {len(predictions)} detections")
            return predictions
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise
    
    def predict_batch(self, 
                     images: List[Union[Image.Image, str, bytes]],
                     confidence_threshold: float = 0.25,
                     iou_threshold: float = 0.45,
                     max_detections: int = 1000) -> List[List[Dict[str, Any]]]:
        """Run inference on a batch of images."""
        
        if self.model is None:
            self.load_model()
        
        try:
            # Preprocess all images
            processed_images = [self.preprocess_image(img) for img in images]
            
            # Run batch inference
            results = self.model(
                processed_images,
                conf=confidence_threshold,
                iou=iou_threshold,
                max_det=max_detections,
                device=self.device
            )
            
            # Parse all results
            batch_predictions = []
            for result in results:
                predictions = self._parse_results(result)
                batch_predictions.append(predictions)
            
            logger.info(f"Processed {len(batch_predictions)} images")
            return batch_predictions
            
        except Exception as e:
            logger.error(f"Batch prediction failed: {str(e)}")
            raise
    
    def _parse_results(self, result) -> List[Dict[str, Any]]:
        """Parse YOLOv8 results into structured format."""
        
        predictions = []
        
        if result.boxes is not None:
            boxes = result.boxes
            
            for i in range(len(boxes)):
                # Get bounding box coordinates (x1, y1, x2, y2)
                bbox = boxes.xyxy[i].cpu().numpy().tolist()
                
                # Get confidence score
                confidence = float(boxes.conf[i].cpu().numpy())
                
                # Get class ID and name
                class_id = int(boxes.cls[i].cpu().numpy())
                class_name = (self.config['class_names'][class_id] 
                             if class_id < len(self.config['class_names']) 
                             else f'class_{class_id}')
                
                # Calculate center and dimensions
                x1, y1, x2, y2 = bbox
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                width = x2 - x1
                height = y2 - y1
                area = width * height
                
                prediction = {
                    'bbox': bbox,  # [x1, y1, x2, y2]
                    'bbox_center': [center_x, center_y, width, height],  # [cx, cy, w, h]
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': class_name,
                    'area': area
                }
                
                predictions.append(prediction)
        
        # Sort by confidence (highest first)
        predictions.sort(key=lambda x: x['confidence'], reverse=True)
        
        return predictions
    
    def visualize_predictions(self, 
                            image: Image.Image,
                            predictions: List[Dict[str, Any]],
                            save_path: str = None) -> Image.Image:
        """Visualize predictions on image."""
        
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.colors import ListedColormap
        import numpy as np
        
        # Create figure
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(image)
        
        # Color map for different classes
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.config['class_names'])))
        
        for pred in predictions:
            bbox = pred['bbox']
            class_name = pred['class_name']
            confidence = pred['confidence']
            class_id = pred['class_id']
            
            # Get color for this class
            color = colors[class_id % len(colors)]
            
            # Draw bounding box
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1
            
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add label
            label = f"{class_name}: {confidence:.2f}"
            ax.text(x1, y1 - 5, label, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7),
                   fontsize=10, color='white', weight='bold')
        
        ax.set_title(f"Detections: {len(predictions)} objects found")
        ax.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            logger.info(f"Visualization saved to: {save_path}")
        
        # Convert plot to PIL Image
        fig.canvas.draw()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        buf.seek(0)
        result_image = Image.open(buf)
        plt.close()
        
        return result_image


# SageMaker inference functions
def model_fn(model_dir):
    """Load the model for SageMaker inference."""
    predictor = ObjectDetectionPredictor(model_dir)
    predictor.load_model()
    return predictor


def input_fn(request_body, content_type):
    """Parse input data for SageMaker inference."""
    
    logger.info(f"Processing input with content type: {content_type}")
    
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


def predict_fn(input_data, predictor):
    """Run inference using the predictor."""
    
    parameters = input_data.get('parameters', {})
    
    # Extract parameters
    confidence_threshold = parameters.get('confidence_threshold', 0.25)
    iou_threshold = parameters.get('iou_threshold', 0.45)
    max_detections = parameters.get('max_detections', 1000)
    
    # Single image prediction
    if 'image' in input_data:
        predictions = predictor.predict(
            image=input_data['image'],
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections
        )
        return {'predictions': predictions}
    
    # Batch prediction
    elif 'images' in input_data:
        batch_predictions = predictor.predict_batch(
            images=input_data['images'],
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections
        )
        return {'batch_predictions': batch_predictions}
    
    else:
        raise ValueError("Input must contain 'image' or 'images'")


def output_fn(predictions, accept):
    """Format output for SageMaker inference."""
    
    if accept == 'application/json':
        return json.dumps(predictions, indent=2), accept
    else:
        raise ValueError(f"Unsupported accept type: {accept}")


# For local testing
if __name__ == "__main__":
    # Test the predictor locally
    predictor = ObjectDetectionPredictor("/path/to/model")
    predictor.load_model()
    
    # Test with a sample image
    test_image = Image.new('RGB', (640, 640), color='red')
    predictions = predictor.predict(test_image)
    print(f"Test predictions: {predictions}")