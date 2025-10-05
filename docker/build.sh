#!/bin/bash

# SageMaker Object Detection Docker Container Build Script

set -e

# Configuration
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGION=${AWS_DEFAULT_REGION:-us-east-1}
IMAGE_NAME="sagemaker-object-detection"
IMAGE_TAG="latest"
REPOSITORY_NAME="sagemaker-object-detection"

# Full image URI
FULL_IMAGE_URI="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${REPOSITORY_NAME}:${IMAGE_TAG}"

echo "Building SageMaker Object Detection Docker container..."
echo "Repository: ${FULL_IMAGE_URI}"

# Build the Docker image
echo "Building Docker image..."
docker build -t ${IMAGE_NAME}:${IMAGE_TAG} .

# Tag for ECR
docker tag ${IMAGE_NAME}:${IMAGE_TAG} ${FULL_IMAGE_URI}

echo "Docker image built successfully: ${FULL_IMAGE_URI}"

# Check if ECR repository exists, create if not
echo "Checking ECR repository..."
if ! aws ecr describe-repositories --repository-names ${REPOSITORY_NAME} --region ${REGION} >/dev/null 2>&1; then
    echo "Creating ECR repository: ${REPOSITORY_NAME}"
    aws ecr create-repository --repository-name ${REPOSITORY_NAME} --region ${REGION}
else
    echo "ECR repository already exists: ${REPOSITORY_NAME}"
fi

# Login to ECR
echo "Logging in to ECR..."
aws ecr get-login-password --region ${REGION} | docker login --username AWS --password-stdin ${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com

# Push to ECR
echo "Pushing image to ECR..."
docker push ${FULL_IMAGE_URI}

echo "Docker container pushed successfully to ECR!"
echo "Image URI: ${FULL_IMAGE_URI}"

# Save the image URI for later use
echo ${FULL_IMAGE_URI} > ../config/docker_image_uri.txt
echo "Image URI saved to config/docker_image_uri.txt"