# SageMaker Object Detection Pipeline

<!-- Verification test: access and lint check successful -->

A comprehensive end-to-end AWS SageMaker pipeline for training object detection models using Docker containers.

## Overview

This pipeline implements a complete object detection training workflow using:
- **YOLOv8** as the object detection model
- **PyTorch** as the deep learning framework
- **Docker** containers for training environment
- **AWS SageMaker** for orchestration and scaling
- **COCO format** for dataset annotations

## Pipeline Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Prep     │───▶│   Training      │───▶│   Deployment    │
│   Pipeline      │    │   Container     │    │   Endpoint      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ COCO Format     │    │ Model Training  │    │ Real-time       │
│ Validation      │    │ & Evaluation    │    │ Inference       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## Project Structure

```
sagemaker-object-detection/
├── docker/                   # Docker container definitions
│   ├── Dockerfile           # Training container
│   └── requirements.txt     # Python dependencies
├── src/
│   ├── training/            # Training scripts
│   ├── inference/           # Inference scripts
│   └── preprocessing/       # Data preprocessing
├── config/                  # Configuration files
├── notebooks/               # Jupyter notebooks
├── data/                    # Sample data and annotations
├── scripts/                 # Utility scripts
└── tests/                   # Unit tests
```

## Pipeline Steps

### 1. Data Preparation
- Convert datasets to COCO format
- Validate annotations
- Split data into train/validation sets
- Upload to S3

### 2. Docker Container Build
- Custom training environment with PyTorch and YOLOv8
- Optimized for SageMaker training instances
- GPU support for accelerated training

### 3. Training Pipeline
- Distributed training support
- Hyperparameter tuning
- Model checkpointing
- Metrics logging to CloudWatch

### 4. Model Deployment
- Real-time inference endpoints
- Batch transform jobs
- Auto-scaling configuration

### 5. Monitoring & Evaluation
- Model performance metrics
- Data drift detection
- Model registry integration

## Quick Start

1. **Setup Environment**
   ```bash
   pip install -r requirements.txt
   aws configure  # Configure AWS credentials
   ```

2. **Prepare Data**
   ```bash
   python scripts/prepare_data.py --dataset-path ./data/sample
   ```

3. **Build Docker Container**
   ```bash
   cd docker && ./build.sh
   ```

4. **Run Training Pipeline**
   ```bash
   python scripts/run_pipeline.py --config config/training_config.yaml
   ```

5. **Deploy Model**
   ```bash
   python scripts/deploy_model.py --model-name object-detection-v1
   ```

## Configuration

All pipeline parameters are configurable through YAML files in the `config/` directory:
- `training_config.yaml`: Training parameters
- `deployment_config.yaml`: Deployment settings
- `data_config.yaml`: Data processing options

## Features

- ✅ **End-to-End Automation**: Complete pipeline from data to deployment
- ✅ **Docker Containerization**: Reproducible training environments
- ✅ **Hyperparameter Tuning**: Automated optimization
- ✅ **Multi-GPU Support**: Distributed training capabilities
- ✅ **Model Registry**: Version control for models
- ✅ **Monitoring**: CloudWatch integration
- ✅ **Batch Inference**: Large-scale prediction jobs
- ✅ **Real-time Endpoints**: Low-latency inference

## Requirements

- AWS Account with SageMaker access
- Docker (for container building)
- Python 3.8+
- CUDA-compatible GPU (recommended)

## License

MIT License - see LICENSE file for details.
