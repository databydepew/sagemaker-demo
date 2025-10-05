# SageMaker Object Detection Pipeline - Usage Guide

This comprehensive guide walks you through using the end-to-end SageMaker object detection pipeline.

## 🚀 Quick Start

### Prerequisites

1. **AWS Account** with SageMaker access
2. **Docker** installed (for container building)
3. **AWS CLI** configured
4. **Python 3.8+** with required dependencies

### Installation

```bash
# Clone or navigate to the project directory
cd sagemaker-object-detection

# Install dependencies
pip install -r requirements.txt

# Configure AWS credentials
aws configure
```

## 📋 Step-by-Step Pipeline Execution

### Step 1: Data Preparation

#### Option A: Use Sample Data (for testing)
```bash
# Create sample dataset
python scripts/prepare_data.py --dataset-path ./data/sample --create-sample --upload-s3 --s3-bucket your-bucket-name
```

#### Option B: Use Your Own Dataset
```bash
# Prepare your COCO format dataset
python scripts/prepare_data.py \
    --dataset-path /path/to/your/images \
    --annotations /path/to/annotations.json \
    --output-dir ./processed_data \
    --upload-s3 \
    --s3-bucket your-bucket-name \
    --train-ratio 0.8
```

### Step 2: Build Docker Container

```bash
cd docker
chmod +x build.sh
./build.sh
cd ..
```

This will:
- Build the training container with YOLOv8 and PyTorch
- Push to Amazon ECR
- Save the image URI for training

### Step 3: Configure Training

Edit `config/training_config.yaml` to customize:
- Instance types and counts
- Hyperparameters
- Training duration
- Hyperparameter tuning settings

### Step 4: Run Training Pipeline

#### Option A: Complete Pipeline
```bash
# Run end-to-end pipeline
python scripts/run_pipeline.py \
    --data-path s3://your-bucket/datasets/object-detection \
    --config config/training_config.yaml
```

#### Option B: Training Only
```bash
# Run training without deployment
python scripts/run_pipeline.py \
    --data-path s3://your-bucket/datasets/object-detection \
    --no-deploy
```

### Step 5: Deploy Model

```bash
# Deploy trained model to real-time endpoint
python scripts/deploy_model.py \
    --training-job object-detection-YYYY-MM-DD-HH-MM-SS \
    --deployment-type real-time \
    --test
```

### Step 6: Setup Monitoring

```bash
# Setup comprehensive monitoring
python scripts/setup_monitoring.py \
    --endpoint-name object-detection-endpoint \
    --setup-all
```

## 📊 Using Jupyter Notebooks

Interactive notebooks are provided for detailed exploration:

### 1. Data Preparation Notebook
```bash
jupyter notebook notebooks/01_data_preparation.ipynb
```
- Load and validate datasets
- Visualize annotations
- Convert to COCO format
- Upload to S3

### 2. Model Training Notebook
```bash
jupyter notebook notebooks/02_model_training.ipynb
```
- Configure training parameters
- Monitor training progress
- Analyze training metrics
- Run hyperparameter tuning

## 🔧 Configuration Options

### Training Configuration (`config/training_config.yaml`)

Key parameters to customize:

```yaml
# Instance Configuration
compute:
  instance_type: "ml.g4dn.xlarge"  # GPU instance
  instance_count: 1
  volume_size_gb: 30

# Model Parameters
hyperparameters:
  model_size: "yolov8n.pt"  # n, s, m, l, x
  epochs: 100
  batch_size: 16
  lr0: 0.01  # Learning rate
  
# Hyperparameter Tuning
hyperparameter_tuning:
  enabled: false  # Set to true for automatic tuning
  max_jobs: 20
  strategy: "Bayesian"
```

### Deployment Configuration (`config/deployment_config.yaml`)

Key parameters:

```yaml
# Endpoint Configuration
endpoint:
  instance_type: "ml.g4dn.xlarge"
  initial_instance_count: 1
  
  # Auto Scaling
  auto_scaling:
    enabled: true
    min_capacity: 1
    max_capacity: 10

# Monitoring
model_monitor:
  enabled: true
  data_quality:
    enabled: true
    schedule_expression: "cron(0 * * * ? *)"  # Hourly
```

## 🎯 Deployment Types

### 1. Real-time Inference
```bash
python scripts/deploy_model.py \
    --training-job your-training-job-name \
    --deployment-type real-time \
    --endpoint-name my-detection-endpoint
```

### 2. Batch Transform
```bash
python scripts/deploy_model.py \
    --training-job your-training-job-name \
    --deployment-type batch \
    --batch-input s3://bucket/input/ \
    --batch-output s3://bucket/output/
```

### 3. Serverless Inference
```bash
python scripts/deploy_model.py \
    --training-job your-training-job-name \
    --deployment-type serverless
```

### 4. Asynchronous Inference
```bash
python scripts/deploy_model.py \
    --training-job your-training-job-name \
    --deployment-type async
```

## 📡 Making Predictions

### Real-time Endpoint

```python
import boto3
import json
import base64

# Initialize SageMaker runtime
runtime = boto3.client('sagemaker-runtime')

# Load and encode image
with open('test_image.jpg', 'rb') as f:
    image_data = base64.b64encode(f.read()).decode()

# Prepare payload
payload = {
    'image': image_data,
    'parameters': {
        'confidence_threshold': 0.25,
        'iou_threshold': 0.45,
        'max_detections': 100
    }
}

# Make prediction
response = runtime.invoke_endpoint(
    EndpointName='object-detection-endpoint',
    ContentType='application/json',
    Body=json.dumps(payload)
)

# Parse results
result = json.loads(response['Body'].read().decode())
predictions = result['predictions']

for pred in predictions:
    print(f"Class: {pred['class_name']}")
    print(f"Confidence: {pred['confidence']:.2f}")
    print(f"Bbox: {pred['bbox']}")
```

### Batch Transform

1. Upload images to S3:
```bash
aws s3 sync ./test_images/ s3://your-bucket/batch-input/
```

2. Run batch transform:
```bash
python scripts/deploy_model.py \
    --model-name your-model-name \
    --deployment-type batch \
    --batch-input s3://your-bucket/batch-input/ \
    --batch-output s3://your-bucket/batch-output/
```

3. Download results:
```bash
aws s3 sync s3://your-bucket/batch-output/ ./results/
```

## 📈 Monitoring and Optimization

### CloudWatch Metrics

Monitor these key metrics:
- **Invocations**: Request volume
- **ModelLatency**: Response time
- **Invocation4XXErrors**: Client errors
- **Invocation5XXErrors**: Server errors

### Model Performance Monitoring

```bash
# Generate monitoring report
python -c "
from src.monitoring.model_monitor import ObjectDetectionMonitor
import sagemaker

monitor = ObjectDetectionMonitor(sagemaker.get_execution_role())
report = monitor.generate_monitoring_report('your-endpoint-name')
print(report)
"
```

### Auto Scaling

Configure auto scaling based on:
- CPU utilization
- Request volume
- Custom metrics

### Cost Optimization

1. **Instance Selection**:
   - Use GPU instances (g4dn) for training
   - Consider CPU instances for inference if acceptable latency
   - Use Spot instances for training (cost savings)

2. **Endpoint Optimization**:
   - Enable auto scaling to scale down during low usage
   - Consider serverless inference for sporadic usage
   - Use multi-model endpoints for multiple models

## 🔍 Troubleshooting

### Common Issues

#### 1. Docker Build Fails
```bash
# Check Docker daemon is running
docker info

# Login to ECR manually
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin account-id.dkr.ecr.us-east-1.amazonaws.com
```

#### 2. Training Job Fails
- Check CloudWatch logs in SageMaker console
- Verify data format and S3 paths
- Ensure sufficient instance resources

#### 3. Endpoint Deployment Fails
- Check model artifacts in S3
- Verify IAM permissions
- Check instance limits

#### 4. Prediction Errors
- Validate input format (base64 encoded images)
- Check image size limits
- Verify endpoint is InService

### Debugging Commands

```bash
# Check SageMaker training jobs
aws sagemaker list-training-jobs --sort-by CreationTime --sort-order Descending

# Check endpoints
aws sagemaker list-endpoints

# View CloudWatch logs
aws logs describe-log-groups --log-group-name-prefix /aws/sagemaker/TrainingJobs

# Test endpoint
python scripts/deploy_model.py \
    --model-name your-model \
    --deployment-type real-time \
    --test \
    --test-image path/to/test/image.jpg
```

## 📚 Advanced Usage

### Custom Datasets

1. **Prepare COCO format annotations**:
```json
{
  "images": [{"id": 1, "file_name": "image.jpg", "width": 640, "height": 480}],
  "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [x, y, width, height]}],
  "categories": [{"id": 1, "name": "class_name"}]
}
```

2. **Custom training script modifications**:
- Edit `src/training/train.py` for custom logic
- Modify Docker requirements for additional dependencies
- Update configuration files for new parameters

### Multi-GPU Training

```yaml
# In training_config.yaml
compute:
  instance_type: "ml.p3.8xlarge"  # Multiple GPUs
  instance_count: 2  # Distributed training

hyperparameters:
  batch_size: 32  # Increase for multiple GPUs
```

### Model Registry Integration

```python
from sagemaker.model import Model
from sagemaker.model_package import ModelPackage

# Register model in registry
model_package = ModelPackage(
    role=role,
    model_data=model_artifacts_uri,
    image_uri=image_uri,
    model_package_group_name="object-detection-models"
)
```

## 🎯 Best Practices

### Data Management
1. **Use consistent naming conventions**
2. **Version your datasets**
3. **Store processed data in S3**
4. **Validate annotations before training**

### Training Optimization
1. **Start with small model sizes (yolov8n)**
2. **Use transfer learning with pretrained weights**
3. **Monitor training metrics in real-time**
4. **Use hyperparameter tuning for optimization**

### Deployment Strategy
1. **Test with sample data first**
2. **Use blue/green deployment for production**
3. **Enable monitoring and alarms**
4. **Set up auto scaling for cost efficiency**

### Security
1. **Use IAM roles with minimum permissions**
2. **Enable encryption at rest and in transit**
3. **Use VPC endpoints for private communication**
4. **Monitor access logs regularly**

## 📞 Support

### Resources
- **AWS SageMaker Documentation**: [docs.aws.amazon.com/sagemaker](https://docs.aws.amazon.com/sagemaker)
- **YOLOv8 Documentation**: [docs.ultralytics.com](https://docs.ultralytics.com)
- **PyTorch Documentation**: [pytorch.org/docs](https://pytorch.org/docs)

### Getting Help
1. Check CloudWatch logs for detailed error messages
2. Review SageMaker console for job status and details
3. Use AWS support for infrastructure issues
4. Consult ultralytics documentation for model-specific questions

---

## 🎉 Conclusion

This pipeline provides a production-ready solution for object detection training and deployment on AWS SageMaker. The modular design allows for easy customization and scaling based on your specific requirements.

Key benefits:
- **End-to-end automation** from data to deployment
- **Docker containerization** for reproducibility
- **Comprehensive monitoring** for production usage
- **Flexible deployment options** for different use cases
- **Cost optimization** through auto scaling and spot instances

Happy detecting! 🔍