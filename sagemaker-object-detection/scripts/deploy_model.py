#!/usr/bin/env python3
"""
Model deployment script for SageMaker Object Detection Pipeline.
Handles various deployment scenarios including real-time, batch, and serverless.
"""

import argparse
import boto3
import json
import yaml
from pathlib import Path
from datetime import datetime
import logging
from typing import Dict, Any

import sagemaker
from sagemaker.model import Model
from sagemaker.predictor import Predictor
from sagemaker.transformer import Transformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelDeployer:
    """Handles model deployment for object detection models."""
    
    def __init__(self, config_path: str, region: str = 'us-east-1'):
        self.region = region
        self.session = sagemaker.Session(boto3.Session(region_name=region))
        self.role = sagemaker.get_execution_role()
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize AWS clients
        self.sagemaker_client = boto3.client('sagemaker', region_name=region)
        
        # Get account ID
        sts = boto3.client('sts', region_name=region)
        self.account_id = sts.get_caller_identity()['Account']
        
        # Update config placeholders
        self._update_config_placeholders()
        
        logger.info(f"Deployer initialized for account {self.account_id} in region {region}")
    
    def _update_config_placeholders(self):
        """Update configuration placeholders with actual values."""
        config_str = yaml.dump(self.config)
        config_str = config_str.replace('{account_id}', self.account_id)
        config_str = config_str.replace('{region}', self.region)
        config_str = config_str.replace('{bucket}', self.session.default_bucket())
        self.config = yaml.safe_load(config_str)
    
    def create_model_from_training_job(self, training_job_name: str) -> Model:
        """Create SageMaker model from training job."""
        
        logger.info(f"Creating model from training job: {training_job_name}")
        
        # Get training job details
        training_job = self.sagemaker_client.describe_training_job(
            TrainingJobName=training_job_name
        )
        
        model_artifacts = training_job['ModelArtifacts']['S3ModelArtifacts']
        image_uri = training_job['AlgorithmSpecification']['TrainingImage']
        
        # Create model
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        model_name = f"object-detection-{timestamp}"
        
        model = Model(
            name=model_name,
            image_uri=image_uri,
            model_data=model_artifacts,
            role=self.role,
            env={
                'SAGEMAKER_PROGRAM': 'inference.py',
                'SAGEMAKER_SUBMIT_DIRECTORY': '/opt/ml/code',
                'SAGEMAKER_MODEL_SERVER_TIMEOUT': '3600'
            }
        )
        
        logger.info(f"Model created: {model_name}")
        return model
    
    def create_model_from_s3(self, model_data_uri: str, image_uri: str = None) -> Model:
        """Create SageMaker model from S3 artifacts."""
        
        logger.info(f"Creating model from S3: {model_data_uri}")
        
        if image_uri is None:
            image_uri = self.config['real_time_inference']['inference_image_uri']
        
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        model_name = f"object-detection-{timestamp}"
        
        model = Model(
            name=model_name,
            image_uri=image_uri,
            model_data=model_data_uri,
            role=self.role,
            env=self.config['real_time_inference']['environment']
        )
        
        logger.info(f"Model created: {model_name}")
        return model
    
    def deploy_real_time_endpoint(self, model: Model, endpoint_name: str = None) -> Predictor:
        """Deploy real-time inference endpoint."""
        
        if endpoint_name is None:
            endpoint_name = self.config['endpoint']['endpoint_name']
        
        logger.info(f"Deploying real-time endpoint: {endpoint_name}")
        
        # Configure data capture if enabled
        data_capture_config = None
        if self.config['endpoint']['data_capture']['enabled']:
            from sagemaker.model_monitor import DataCaptureConfig
            data_capture_config = DataCaptureConfig(
                enable_capture=True,
                sampling_percentage=self.config['endpoint']['data_capture']['sampling_percentage'],
                destination_s3_uri=self.config['endpoint']['data_capture']['s3_output_path']
            )
        
        # Deploy endpoint
        predictor = model.deploy(
            initial_instance_count=self.config['endpoint']['initial_instance_count'],
            instance_type=self.config['endpoint']['instance_type'],
            endpoint_name=endpoint_name,
            data_capture_config=data_capture_config,
            wait=True
        )
        
        # Setup auto-scaling if enabled
        if self.config['endpoint']['auto_scaling']['enabled']:
            self._setup_auto_scaling(endpoint_name)
        
        logger.info(f"Real-time endpoint deployed successfully: {endpoint_name}")
        return predictor
    
    def deploy_serverless_endpoint(self, model: Model, endpoint_name: str = None) -> Predictor:
        """Deploy serverless inference endpoint."""
        
        serverless_config = self.config.get('serverless_inference', {})
        
        if not serverless_config.get('enabled', False):
            logger.error("Serverless inference is not enabled in configuration")
            return None
        
        if endpoint_name is None:
            endpoint_name = serverless_config['endpoint_name']
        
        logger.info(f"Deploying serverless endpoint: {endpoint_name}")
        
        from sagemaker.serverless import ServerlessInferenceConfig
        
        serverless_config_obj = ServerlessInferenceConfig(
            memory_size_in_mb=serverless_config['memory_size'],
            max_concurrency=serverless_config['max_concurrency']
        )
        
        predictor = model.deploy(
            serverless_inference_config=serverless_config_obj,
            endpoint_name=endpoint_name,
            wait=True
        )
        
        logger.info(f"Serverless endpoint deployed successfully: {endpoint_name}")
        return predictor
    
    def deploy_async_endpoint(self, model: Model, endpoint_name: str = None) -> Predictor:
        """Deploy asynchronous inference endpoint."""
        
        async_config = self.config.get('async_inference', {})
        
        if not async_config.get('enabled', False):
            logger.error("Async inference is not enabled in configuration")
            return None
        
        if endpoint_name is None:
            endpoint_name = async_config['endpoint_name']
        
        logger.info(f"Deploying async endpoint: {endpoint_name}")
        
        from sagemaker.async_inference import AsyncInferenceConfig
        
        async_config_obj = AsyncInferenceConfig(
            output_path=async_config['output_path'],
            max_concurrent_invocations_per_instance=async_config['max_concurrent_invocations'],
            notification_config={
                'SuccessTopic': async_config.get('notification_topic_arn'),
                'ErrorTopic': async_config.get('notification_topic_arn')
            } if async_config.get('notification_topic_arn') else None
        )
        
        predictor = model.deploy(
            initial_instance_count=1,
            instance_type=self.config['endpoint']['instance_type'],
            async_inference_config=async_config_obj,
            endpoint_name=endpoint_name,
            wait=True
        )
        
        logger.info(f"Async endpoint deployed successfully: {endpoint_name}")
        return predictor
    
    def create_batch_transform_job(self, 
                                  model: Model,
                                  input_path: str,
                                  output_path: str = None,
                                  job_name: str = None) -> str:
        """Create batch transform job."""
        
        batch_config = self.config['batch_transform']
        
        if output_path is None:
            output_path = batch_config['output_path']
        
        if job_name is None:
            timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
            job_name = f"object-detection-batch-{timestamp}"
        
        logger.info(f"Creating batch transform job: {job_name}")
        
        transformer = Transformer(
            model_name=model.name,
            instance_count=batch_config['instance_count'],
            instance_type=batch_config['instance_type'],
            output_path=output_path,
            accept='application/json',
            strategy=batch_config['batch_strategy'],
            max_payload=batch_config['max_payload_mb'],
            max_concurrent_transforms=batch_config['max_concurrent_transforms']
        )
        
        transformer.transform(
            data=input_path,
            content_type=batch_config['content_type'],
            split_type=batch_config['split_type'],
            job_name=job_name,
            wait=True
        )
        
        logger.info(f"Batch transform job completed: {job_name}")
        return job_name
    
    def _setup_auto_scaling(self, endpoint_name: str):
        """Setup comprehensive auto-scaling for endpoint using the auto-scaling manager."""
        
        auto_scaling_config = self.config.get('endpoint', {})
        
        if not auto_scaling_config.get('auto_scaling', {}).get('enabled', False):
            logger.info("Auto-scaling is disabled in configuration")
            return
        
        try:
            # Import and use the comprehensive auto-scaling manager
            import sys
            from pathlib import Path
            sys.path.append(str(Path(__file__).parent.parent / "src"))
            
            from autoscaling.autoscaling_manager import SageMakerAutoScalingManager
            
            # Initialize auto-scaling manager
            autoscaling_manager = SageMakerAutoScalingManager(self.region)
            
            # Setup comprehensive auto-scaling using the configuration
            results = autoscaling_manager.setup_comprehensive_autoscaling(
                endpoint_name=endpoint_name,
                config=auto_scaling_config
            )
            
            if results.get('scalable_target'):
                logger.info(f"Auto-scaling setup completed for endpoint: {endpoint_name}")
                logger.info(f"Policies created: {len(results.get('policies', []))}")
                logger.info(f"Scheduled actions: {len(results.get('scheduled_actions', []))}")
                
                # Log policy details
                for policy in results.get('policies', []):
                    logger.info(f"  - Policy '{policy['name']}': {policy['type']} on {policy['metric']}")
                
                # Log any errors
                for error in results.get('errors', []):
                    logger.warning(f"Auto-scaling warning: {error}")
            else:
                logger.error("Failed to setup auto-scaling: Could not register scalable target")
                for error in results.get('errors', []):
                    logger.error(f"Auto-scaling error: {error}")
                    
        except ImportError as e:
            logger.warning(f"Auto-scaling manager not available, falling back to basic setup: {str(e)}")
            self._setup_basic_auto_scaling(endpoint_name)
        except Exception as e:
            logger.error(f"Failed to setup comprehensive auto-scaling: {str(e)}")
            logger.info("Attempting basic auto-scaling setup...")
            self._setup_basic_auto_scaling(endpoint_name)
    
    def _setup_basic_auto_scaling(self, endpoint_name: str):
        """Setup basic auto-scaling as fallback."""
        
        auto_scaling_config = self.config['endpoint']['auto_scaling']
        
        client = boto3.client('application-autoscaling', region_name=self.region)
        
        try:
            # Register scalable target
            client.register_scalable_target(
                ServiceNamespace='sagemaker',
                ResourceId=f'endpoint/{endpoint_name}/variant/AllTraffic',
                ScalableDimension='sagemaker:variant:DesiredInstanceCount',
                MinCapacity=auto_scaling_config.get('min_capacity', 1),
                MaxCapacity=auto_scaling_config.get('max_capacity', 10)
            )
            
            # Get primary policy config or use defaults
            primary_policy = auto_scaling_config.get('primary_policy', {})
            
            # Create scaling policy
            client.put_scaling_policy(
                PolicyName=f'{endpoint_name}-basic-scaling-policy',
                ServiceNamespace='sagemaker',
                ResourceId=f'endpoint/{endpoint_name}/variant/AllTraffic',
                ScalableDimension='sagemaker:variant:DesiredInstanceCount',
                PolicyType='TargetTrackingScaling',
                TargetTrackingScalingPolicyConfiguration={
                    'TargetValue': primary_policy.get('target_value', 100.0),
                    'PredefinedMetricSpecification': {
                        'PredefinedMetricType': 'SageMakerVariantInvocationsPerInstance'
                    },
                    'ScaleInCooldown': primary_policy.get('scale_in_cooldown', 300),
                    'ScaleOutCooldown': primary_policy.get('scale_out_cooldown', 60)
                }
            )
            
            logger.info(f"Basic auto-scaling configured for endpoint: {endpoint_name}")
            
        except Exception as e:
            logger.error(f"Failed to setup basic auto-scaling: {str(e)}")
    
    def setup_model_monitoring(self, endpoint_name: str):
        """Setup model monitoring for endpoint."""
        
        monitor_config = self.config.get('model_monitor', {})
        
        if not monitor_config.get('enabled', False):
            logger.info("Model monitoring is disabled")
            return
        
        logger.info(f"Setting up model monitoring for endpoint: {endpoint_name}")
        
        # Data Quality Monitor
        if monitor_config.get('data_quality', {}).get('enabled', False):
            self._setup_data_quality_monitor(endpoint_name, monitor_config['data_quality'])
        
        # Model Quality Monitor
        if monitor_config.get('model_quality', {}).get('enabled', False):
            self._setup_model_quality_monitor(endpoint_name, monitor_config['model_quality'])
    
    def _setup_data_quality_monitor(self, endpoint_name: str, config: Dict[str, Any]):
        """Setup data quality monitoring."""
        
        from sagemaker.model_monitor import DefaultModelMonitor
        from sagemaker.model_monitor.dataset_format import DatasetFormat
        
        monitor = DefaultModelMonitor(
            role=self.role,
            instance_count=1,
            instance_type='ml.m5.xlarge',
            volume_size_in_gb=20,
            max_runtime_in_seconds=3600
        )
        
        monitor.create_monitoring_schedule(
            monitor_schedule_name=config['monitoring_schedule_name'],
            endpoint_input=endpoint_name,
            output_s3_uri=config['s3_output_path'],
            statistics=None,  # Will be baseline statistics
            constraints=None,  # Will be baseline constraints
            schedule_cron_expression=config['schedule_expression'],
            enable_cloudwatch_metrics=True
        )
        
        logger.info(f"Data quality monitor created: {config['monitoring_schedule_name']}")
    
    def _setup_model_quality_monitor(self, endpoint_name: str, config: Dict[str, Any]):
        """Setup model quality monitoring."""
        
        from sagemaker.model_monitor import ModelQualityMonitor
        
        monitor = ModelQualityMonitor(
            role=self.role,
            instance_count=1,
            instance_type='ml.m5.xlarge',
            volume_size_in_gb=20,
            max_runtime_in_seconds=3600
        )
        
        monitor.create_monitoring_schedule(
            monitor_schedule_name=config['monitoring_schedule_name'],
            endpoint_input=endpoint_name,
            output_s3_uri=config['s3_output_path'],
            problem_type='ObjectDetection',
            ground_truth_input=None,  # Ground truth data location
            schedule_cron_expression=config['schedule_expression']
        )
        
        logger.info(f"Model quality monitor created: {config['monitoring_schedule_name']}")
    
    def test_endpoint(self, endpoint_name: str, test_image_path: str = None) -> Dict:
        """Test deployed endpoint with sample prediction."""
        
        logger.info(f"Testing endpoint: {endpoint_name}")
        
        # Create predictor
        predictor = Predictor(endpoint_name=endpoint_name)
        
        # Load test image
        if test_image_path is None:
            # Create a dummy test image
            from PIL import Image
            import numpy as np
            import base64
            import io
            
            test_image = Image.fromarray(
                np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            )
            
            buffer = io.BytesIO()
            test_image.save(buffer, format='JPEG')
            image_data = base64.b64encode(buffer.getvalue()).decode()
        else:
            with open(test_image_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode()
        
        # Make prediction
        payload = {
            'image': image_data,
            'parameters': {
                'confidence_threshold': 0.25,
                'iou_threshold': 0.45,
                'max_detections': 100
            }
        }
        
        result = predictor.predict(payload, initial_args={'ContentType': 'application/json'})
        
        logger.info(f"Test prediction completed. Found {len(result.get('predictions', []))} detections")
        return result


def main():
    parser = argparse.ArgumentParser(description="Deploy SageMaker Object Detection Model")
    parser.add_argument("--config", type=str, default="config/deployment_config.yaml",
                       help="Path to deployment configuration file")
    parser.add_argument("--model-name", type=str,
                       help="Name of existing model to deploy")
    parser.add_argument("--training-job", type=str,
                       help="Training job name to create model from")
    parser.add_argument("--model-data", type=str,
                       help="S3 URI of model artifacts")
    parser.add_argument("--deployment-type", type=str, default="real-time",
                       choices=["real-time", "batch", "serverless", "async"],
                       help="Type of deployment")
    parser.add_argument("--endpoint-name", type=str,
                       help="Custom endpoint name")
    parser.add_argument("--batch-input", type=str,
                       help="Input S3 path for batch transform")
    parser.add_argument("--batch-output", type=str,
                       help="Output S3 path for batch transform")
    parser.add_argument("--test", action="store_true",
                       help="Test endpoint after deployment")
    parser.add_argument("--test-image", type=str,
                       help="Path to test image")
    parser.add_argument("--region", type=str, default="us-east-1",
                       help="AWS region")
    
    args = parser.parse_args()
    
    # Initialize deployer
    deployer = ModelDeployer(args.config, args.region)
    
    # Create or get model
    if args.training_job:
        model = deployer.create_model_from_training_job(args.training_job)
    elif args.model_data:
        model = deployer.create_model_from_s3(args.model_data)
    elif args.model_name:
        model = Model(model_name=args.model_name, role=deployer.role)
    else:
        logger.error("Must specify --training-job, --model-data, or --model-name")
        return 1
    
    # Deploy based on type
    if args.deployment_type == "real-time":
        predictor = deployer.deploy_real_time_endpoint(model, args.endpoint_name)
        endpoint_name = predictor.endpoint_name
        
        # Setup monitoring
        deployer.setup_model_monitoring(endpoint_name)
        
        # Test endpoint if requested
        if args.test:
            result = deployer.test_endpoint(endpoint_name, args.test_image)
            print(f"Test result: {json.dumps(result, indent=2)}")
    
    elif args.deployment_type == "serverless":
        predictor = deployer.deploy_serverless_endpoint(model, args.endpoint_name)
        endpoint_name = predictor.endpoint_name
        
        if args.test:
            result = deployer.test_endpoint(endpoint_name, args.test_image)
            print(f"Test result: {json.dumps(result, indent=2)}")
    
    elif args.deployment_type == "async":
        predictor = deployer.deploy_async_endpoint(model, args.endpoint_name)
        endpoint_name = predictor.endpoint_name
        logger.info(f"Async endpoint deployed: {endpoint_name}")
    
    elif args.deployment_type == "batch":
        if not args.batch_input:
            logger.error("Batch input path required for batch deployment")
            return 1
        
        job_name = deployer.create_batch_transform_job(
            model, args.batch_input, args.batch_output
        )
        logger.info(f"Batch transform job created: {job_name}")
    
    logger.info("Deployment completed successfully!")
    return 0


if __name__ == "__main__":
    exit(main())