# SageMaker Inference Functions Reference

This document explains the required SageMaker inference functions and how they're implemented in this pipeline.

## 📋 Required SageMaker Functions

SageMaker requires specific function signatures for custom inference containers. Our pipeline implements all four required functions:

### 1. `model_fn(model_dir)`

**Purpose**: Load the trained model and any required artifacts.

**Parameters**:
- `model_dir` (str): Path to the model directory (`/opt/ml/model`)

**Returns**: Model object (can be any Python object)

**Implementation**:
```python
def model_fn(model_dir):
    """Load the model for SageMaker inference."""
    predictor = ObjectDetectionPredictor(model_dir)
    predictor.load_model()
    return predictor
```

**What it does**:
- Loads the YOLOv8 model from `model.pt`
- Loads model configuration from `model_config.json`
- Returns a predictor object ready for inference

### 2. `input_fn(request_body, content_type)`

**Purpose**: Parse and preprocess incoming requests.

**Parameters**:
- `request_body`: Raw request body from the client
- `content_type` (str): Content type of the request

**Returns**: Parsed input data (any Python object)

**Supported Content Types**:
- `application/json`: JSON with image data and parameters
- `image/jpeg`, `image/png`, `image/jpg`: Raw image bytes

**Implementation**:
```python
def input_fn(request_body, content_type):
    """Parse input data for SageMaker inference."""
    
    if content_type == 'application/json':
        input_data = json.loads(request_body)
        return {
            'image': input_data['image'],  # Base64 encoded image
            'parameters': input_data.get('parameters', {})
        }
    
    elif content_type in ['image/jpeg', 'image/png', 'image/jpg']:
        return {'image': request_body, 'parameters': {}}
    
    else:
        raise ValueError(f"Unsupported content type: {content_type}")
```

### 3. `predict_fn(input_data, model)`

**Purpose**: Run inference using the loaded model.

**Parameters**:
- `input_data`: Parsed input from `input_fn`
- `model`: Loaded model from `model_fn`

**Returns**: Prediction results (any Python object)

**Implementation**:
```python
def predict_fn(input_data, predictor):
    """Run inference using the predictor."""
    
    parameters = input_data.get('parameters', {})
    confidence_threshold = parameters.get('confidence_threshold', 0.25)
    iou_threshold = parameters.get('iou_threshold', 0.45)
    max_detections = parameters.get('max_detections', 1000)
    
    if 'image' in input_data:
        predictions = predictor.predict(
            image=input_data['image'],
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections
        )
        return {'predictions': predictions}
    
    # Handle batch processing...
```

### 4. `output_fn(predictions, accept)`

**Purpose**: Format predictions for the response.

**Parameters**:
- `predictions`: Output from `predict_fn`
- `accept` (str): Accept header from the client

**Returns**: Tuple of (formatted_output, content_type)

**Implementation**:
```python
def output_fn(predictions, accept):
    """Format output for SageMaker inference."""
    
    if accept == 'application/json':
        return json.dumps(predictions, indent=2), accept
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
```

## 🔄 Complete Request Flow

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│                 │    │                 │    │                 │    │                 │
│   HTTP Request  │───▶│   input_fn()    │───▶│  predict_fn()   │───▶│  output_fn()    │
│                 │    │                 │    │                 │    │                 │
│ • request_body  │    │ • Parse JSON    │    │ • Run YOLO      │    │ • Format JSON   │
│ • content_type  │    │ • Decode images │    │ • Process boxes │    │ • Return tuple  │
│                 │    │ • Extract params│    │ • Calculate metrics│   │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                                              ▲
                                ▼                                              │
                       ┌─────────────────┐                         ┌─────────────────┐
                       │                 │                         │                 │
                       │   model_fn()    │                         │  HTTP Response  │
                       │                 │                         │                 │
                       │ • Load model    │                         │ • JSON output   │
                       │ • Load config   │                         │ • Status code   │
                       │ • Return predictor│                        │ • Content type  │
                       └─────────────────┘                         └─────────────────┘
```

## 📝 Input/Output Examples

### Single Image Request

**Request**:
```json
{
    "image": "base64_encoded_image_data",
    "parameters": {
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "max_detections": 100
    }
}
```

**Response**:
```json
{
    "predictions": [
        {
            "bbox": [100, 100, 200, 200],
            "bbox_center": [150, 150, 100, 100],
            "confidence": 0.85,
            "class_id": 0,
            "class_name": "person",
            "area": 10000
        }
    ]
}
```

### Batch Images Request

**Request**:
```json
{
    "images": ["base64_image_1", "base64_image_2"],
    "parameters": {
        "confidence_threshold": 0.3
    }
}
```

**Response**:
```json
{
    "batch_predictions": [
        [
            {
                "bbox": [50, 50, 150, 150],
                "confidence": 0.92,
                "class_id": 1,
                "class_name": "car"
            }
        ],
        [
            {
                "bbox": [200, 200, 300, 300],
                "confidence": 0.78,
                "class_id": 0,
                "class_name": "person"
            }
        ]
    ]
}
```

### Raw Image Request

**Content-Type**: `image/jpeg`
**Body**: Raw JPEG bytes

**Response**:
```json
{
    "predictions": [
        {
            "bbox": [75, 75, 175, 175],
            "confidence": 0.67,
            "class_id": 2,
            "class_name": "bike"
        }
    ]
}
```

## 🧪 Testing the Functions

Use our test script to verify the functions work correctly:

```bash
cd tests
python test_sagemaker_functions.py
```

This will test:
- ✅ Function signatures match SageMaker requirements
- ✅ Input parsing for different content types
- ✅ Output formatting
- ✅ Error handling
- ✅ Complete integration workflow

## 🚀 Deployment Integration

### Training Script Integration

The training script automatically saves the inference functions:

```python
def _save_inference_code(self):
    """Save inference code for deployment."""
    # Saves complete inference.py with all four functions
    with open(Path(self.model_dir) / "inference.py", 'w') as f:
        f.write(inference_code)
```

### Docker Container Setup

The Docker container includes the inference code:

```dockerfile
# Copy training code (includes inference functions)
COPY ../src/ /opt/ml/code/

# Set SageMaker environment variables
ENV SAGEMAKER_PROGRAM=train.py
ENV SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/code
```

### Model Deployment

When deploying the model, SageMaker automatically uses these functions:

```python
model = Model(
    image_uri=image_uri,
    model_data=model_artifacts,
    role=role,
    env={
        'SAGEMAKER_PROGRAM': 'inference.py',  # Points to our functions
        'SAGEMAKER_SUBMIT_DIRECTORY': '/opt/ml/code'
    }
)

predictor = model.deploy(
    initial_instance_count=1,
    instance_type='ml.g4dn.xlarge'
)
```

## ⚠️ Common Issues and Solutions

### Issue 1: Model Loading Fails
**Problem**: `model_fn` can't find model files
**Solution**: Ensure model artifacts are properly saved and paths are correct

### Issue 2: Input Parsing Errors  
**Problem**: `input_fn` fails on certain image formats
**Solution**: Add proper error handling and format validation

### Issue 3: Inference Timeout
**Problem**: `predict_fn` takes too long
**Solution**: Optimize batch size and enable GPU acceleration

### Issue 4: Output Format Issues
**Problem**: Client can't parse response
**Solution**: Ensure JSON serialization handles numpy types correctly

## 🔧 Advanced Configuration

### Custom Parameters
Add custom inference parameters:

```python
parameters = input_data.get('parameters', {})
custom_param = parameters.get('custom_param', default_value)
```

### Multi-Model Support
Handle multiple model variants:

```python
def model_fn(model_dir):
    model_variant = os.environ.get('MODEL_VARIANT', 'default')
    model_path = f"{model_dir}/model_{model_variant}.pt"
    return YOLO(model_path)
```

### Performance Optimization
Enable GPU and optimize inference:

```python
def predict_fn(input_data, predictor):
    # Enable GPU inference
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Batch processing for efficiency
    if len(images) > 1:
        results = predictor.model(images, device=device)
    else:
        results = predictor.model(images[0], device=device)
```

This implementation ensures full compatibility with SageMaker's inference requirements while providing flexibility for different use cases.