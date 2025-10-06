# SageMaker Object Detection Pipeline - Usage Guide

## Quick Start

Follow these steps to get your object detection pipeline up and running:

### 1. Prerequisites

```bash
# Install dependencies
pip install -r requirements.txt

# Configure AWS credentials
aws configure

# Set up your IAM role with SageMaker permissions
export SAGEMAKER_ROLE="arn:aws:iam::YOUR_ACCOUNT:role/SageMakerExecutionRole"
```

### 2. Prepare Your Data

```bash
# Option A: Create sample dataset for testing
python scripts/prepare_data.py --create-sample --dataset-path ./data/sample

# Option B: Use your own COCO dataset
python scripts/prepare_data.py \
  --dataset-path /path/to/your/images \
  --annotations /path/to/annotations.json \
  --output-dir ./processed_data \
  --upload-s3 \
  --s3-bucket your-bucket-name
```

### 3. Build Docker Container

```bash
cd docker
./build.sh
```

### 4. Run Complete Pipeline

```bash
# Run end-to-end pipeline
python scripts/run_pipeline.py \
  --data-path ./processed_data \
  --config config/training_config.yaml
```

### 5. Deploy Model

```bash
# Deploy trained model
python scripts/deploy_model.py \
  --training-job your-training-job-name \
  --deployment-type real-time \
  --test
```

### 6. Setup Monitoring

```bash
# Setup comprehensive monitoring
python scripts/setup_monitoring.py \
  --endpoint-name object-detection-endpoint \
  --email your-email@example.com \
  --baseline-data s3://your-bucket/baseline/data.csv
```

## Detailed Workflows

### Training Workflow

1. **Data Preparation**:
   ```bash
   python scripts/prepare_data.py \
     --dataset-path ./raw_data \
     --annotations ./raw_data/annotations.json \
     --output-dir ./processed_data \
     --train-ratio 0.8 \
     --upload-s3 \
     --s3-bucket your-sagemaker-bucket
   ```

2. **Model Training**:
   ```bash
   python scripts/run_pipeline.py \
     --data-path s3://your-bucket/datasets/object-detection \
     --config config/training_config.yaml \
     --no-deploy
   ```

3. **Hyperparameter Tuning** (optional):
   - Edit `config/training_config.yaml`
   - Set `hyperparameter_tuning.enabled: true`
   - Configure tunable parameters
   - Run training pipeline

### Deployment Workflows

#### Real-time Inference
```bash
python scripts/deploy_model.py \
  --training-job object-detection-2024-01-15-10-30-45 \
  --deployment-type real-time \
  --endpoint-name my-detection-endpoint \
  --test
```

#### Batch Transform
```bash
python scripts/deploy_model.py \
  --model-data s3://bucket/model/model.tar.gz \
  --deployment-type batch \
  --batch-input s3://bucket/batch-input/ \
  --batch-output s3://bucket/batch-output/
```

#### Serverless Inference
```bash
python scripts/deploy_model.py \
  --training-job object-detection-2024-01-15-10-30-45 \
  --deployment-type serverless \
  --endpoint-name serverless-detection
```

### Monitoring Workflows

#### Setup Complete Monitoring
```bash
python scripts/setup_monitoring.py \
  --endpoint-name object-detection-endpoint \
  --email alerts@yourcompany.com \
  --baseline-data s3://bucket/monitoring/baseline.csv \
  --ground-truth s3://bucket/monitoring/ground-truth.csv
```

#### Generate Reports
```bash
python scripts/setup_monitoring.py \
  --endpoint-name object-detection-endpoint \
  --report
```

#### Cleanup Monitoring
```bash
python scripts/setup_monitoring.py \
  --endpoint-name object-detection-endpoint \
  --cleanup
```

## Configuration Guide

### Training Configuration (`config/training_config.yaml`)

Key parameters to adjust:

```yaml
# Instance Configuration
compute:
  instance_type: "ml.g4dn.xlarge"  # GPU instance
  instance_count: 1               # Number of instances

# Model Configuration
hyperparameters:
  model_size: "yolov8n.pt"       # Model size: n, s, m, l, x
  epochs: 100                     # Training epochs
  batch_size: 16                  # Batch size
  lr0: 0.01                      # Learning rate

# Hyperparameter Tuning
hyperparameter_tuning:
  enabled: true                   # Enable/disable tuning
  max_jobs: 20                   # Maximum tuning jobs
  objective_metric: "validation:mAP_0.5"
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

## API Usage Examples

### Real-time Inference

```python
import boto3
import base64
import json
from PIL import Image
import io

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

print(f"Found {len(predictions)} objects:")
for pred in predictions:
    print(f"- {pred['class_name']}: {pred['confidence']:.2f}")
```

### Batch Processing

```python
import boto3

# Initialize SageMaker
sagemaker_client = boto3.client('sagemaker')

# Start batch transform job
response = sagemaker_client.create_transform_job(
    TransformJobName='object-detection-batch-job',
    ModelName='object-detection-model',
    TransformInput={
        'DataSource': {
            'S3DataSource': {
                'S3DataType': 'S3Prefix',
                'S3Uri': 's3://your-bucket/batch-input/'
            }
        },
        'ContentType': 'application/x-image',
        'SplitType': 'None'
    },
    TransformOutput={
        'S3OutputPath': 's3://your-bucket/batch-output/'
    },
    TransformResources={
        'InstanceType': 'ml.g4dn.xlarge',
        'InstanceCount': 1
    }
)
```

## Troubleshooting

### Common Issues

1. **Docker Build Fails**:
   ```bash
   # Check ECR permissions
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin ACCOUNT.dkr.ecr.us-east-1.amazonaws.com
   
   # Verify IAM role has ECR permissions
   ```

2. **Training Job Fails**:
   ```bash
   # Check training job logs
   aws sagemaker describe-training-job --training-job-name YOUR_JOB_NAME
   
   # View CloudWatch logs
   aws logs get-log-events --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name YOUR_JOB_NAME/algo-1-1234567890
   ```

3. **Endpoint Deployment Issues**:
   ```bash
   # Check endpoint status
   aws sagemaker describe-endpoint --endpoint-name YOUR_ENDPOINT_NAME
   
   # View endpoint logs
   aws logs describe-log-streams --log-group-name /aws/sagemaker/Endpoints/YOUR_ENDPOINT_NAME
   ```

### Performance Optimization

1. **Training Speed**:
   - Use larger instance types (ml.g4dn.2xlarge, ml.g4dn.4xlarge)
   - Increase batch size if memory allows
   - Enable distributed training for large datasets

2. **Inference Latency**:
   - Use GPU instances (ml.g4dn.xlarge)
   - Optimize batch size for throughput
   - Consider model compression techniques

3. **Cost Optimization**:
   - Use Spot instances for training
   - Enable auto-scaling for endpoints
   - Use serverless inference for sporadic workloads

## Best Practices

### Data Management
- Use S3 for data storage with appropriate prefixes
- Implement data versioning
- Validate data quality before training
- Monitor data drift in production

### Model Development
- Start with pre-trained models
- Use hyperparameter tuning for optimization
- Implement proper validation strategies
- Version control your models

### Deployment
- Test models thoroughly before production
- Implement gradual rollout strategies
- Monitor model performance continuously
- Set up proper alerting

### Security
- Use IAM roles with minimal permissions
- Enable encryption in transit and at rest
- Implement VPC endpoints for private communication
- Regularly audit access logs

## Support and Resources

- **Documentation**: See `notebooks/` for detailed examples
- **Configuration**: Check `config/` directory for all settings
- **Monitoring**: Use CloudWatch dashboards and alarms
- **Logs**: Available in CloudWatch Logs for all components

For issues and feature requests, please check the project documentation or create an issue in the repository.