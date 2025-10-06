# SageMaker Object Detection Training Container
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

# Set working directory
WORKDIR /opt/ml

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    curl \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgthread-2.0-0 \
    libgtk-3-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt /opt/ml/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Install YOLOv8 (ultralytics)
RUN pip install --no-cache-dir ultralytics==8.0.196

# Copy training code
COPY ../src/ /opt/ml/code/

# Set environment variables for SageMaker
ENV SAGEMAKER_PROGRAM=train.py
ENV SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/code
ENV SAGEMAKER_REGION=us-east-1

# SageMaker directories
RUN mkdir -p /opt/ml/input/data/training
RUN mkdir -p /opt/ml/input/config
RUN mkdir -p /opt/ml/model
RUN mkdir -p /opt/ml/output

# Set permissions
RUN chmod +x /opt/ml/code/training/train.py

# Default command
CMD ["python", "/opt/ml/code/training/train.py"]