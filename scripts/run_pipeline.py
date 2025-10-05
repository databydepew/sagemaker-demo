#!/usr/bin/env python3
"""
End-to-end SageMaker Object Detection Pipeline.
Orchestrates training, deployment, and monitoring.
"""

import argparse
import boto3
import yaml
import json
import time
from pathlib import Path
from datetime import datetime
import logging
from typing import Dict, Any, Optional

import sagemaker
from sagemaker.estimator import Estimator
from sagemaker.tuner import HyperparameterTuner
from sagemaker.pytorch import PyTorch
from sagemaker.model import Model
from sagemaker.predictor import Predictor
from sagemaker.transformer import Transformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ObjectDetectionPipeline:
    """End-to-end SageMaker Object Detection Pipeline."""
    
    def __init__(self, config_path: str, region: str = 'us-east-1'):
        self.region = region
        self.session = sagemaker.Session(boto3.Session(region_name=region))
        self.role = sagemaker.get_execution_role()
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize AWS clients
        self.sagemaker_client = boto3.client('sagemaker', region_name=region)
        self.ecr_client = boto3.client('ecr', region_name=region)
        
        # Get account ID
        sts = boto3.client('sts', region_name=region)
        self.account_id = sts.get_caller_identity()['Account']
        
        # Update config with account/region info
        self._update_config_placeholders()
        
        logger.info(f"Pipeline initialized for account {self.account_id} in region {region}")
        
    def _update_config_placeholders(self):
        """Update configuration placeholders with actual values."""
        
        config_str = yaml.dump(self.config)
        config_str = config_str.replace('{account_id}', self.account_id)
        config_str = config_str.replace('{region}', self.region)
        
        # Use default bucket if not specified
        default_bucket = self.session.default_bucket()
        config_str = config_str.replace('{bucket}', default_bucket)
        
        self.config = yaml.safe_load(config_str)
        logger.info(f"Using S3 bucket: {default_bucket}")
        
    def prepare_training_data(self, data_path: str) -> str:
        """Prepare and upload training data to S3."""
        
        logger.info("Preparing training data...")
        
        # Upload data to S3 if local path
        if not data_path.startswith('s3://'):
            s3_data_path = f"s3://{self.session.default_bucket()}/datasets/object-detection"
            
            # Upload directory to S3
            self.session.upload_data(
                path=data_path,
                bucket=self.session.default_bucket(),
                key_prefix="datasets/object-detection"
            )
            
            logger.info(f"Data uploaded to: {s3_data_path}")
            return s3_data_path
        else:
            logger.info(f"Using existing S3 data: {data_path}")
            return data_path
    
    def create_estimator(self, 
                        image_uri: str,
                        data_path: str,
                        hyperparameters: Dict[str, Any]) -> Estimator:
        """Create SageMaker estimator for training."""
        
        training_config = self.config['training_job']
        compute_config = self.config['compute']
        
        # Create estimator
        estimator = Estimator(
            image_uri=image_uri,
            role=self.role,
            instance_count=compute_config['instance_count'],
            instance_type=compute_config['instance_type'],
            volume_size=compute_config['volume_size_gb'],
            max_runtime=compute_config['max_runtime_seconds'],
            output_path=self.config['output']['s3_output_path'],
            hyperparameters=hyperparameters,
            tags=self.config.get('tags', []),
            enable_sagemaker_metrics=True,
            metric_definitions=[
                {'Name': 'train:loss', 'Regex': 'train/box_loss: ([0-9\\.]+)'},
                {'Name': 'train:objectness_loss', 'Regex': 'train/obj_loss: ([0-9\\.]+)'},
                {'Name': 'train:classification_loss', 'Regex': 'train/cls_loss: ([0-9\\.]+)'},
                {'Name': 'validation:mAP_0.5', 'Regex': 'val/mAP_0.5: ([0-9\\.]+)'},
                {'Name': 'validation:mAP_0.5:0.95', 'Regex': 'val/mAP_0.5:0.95: ([0-9\\.]+)'},
                {'Name': 'validation:precision', 'Regex': 'val/precision: ([0-9\\.]+)'},
                {'Name': 'validation:recall', 'Regex': 'val/recall: ([0-9\\.]+)'},
            ]
        )
        
        logger.info("Estimator created successfully")
        return estimator
    
    def run_training(self, 
                    estimator: Estimator, 
                    data_path: str,
                    job_name_prefix: str = None) -> str:
        """Run training job."""
        
        if job_name_prefix is None:
            job_name_prefix = self.config['training_job']['job_name_prefix']
        
        # Generate unique job name
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        job_name = f"{job_name_prefix}-{timestamp}"
        
        logger.info(f"Starting training job: {job_name}")
        
        # Start training
        estimator.fit(
            inputs={'training': data_path},
            job_name=job_name,
            wait=True
        )
        
        logger.info(f"Training job completed: {job_name}")
        return job_name
    
    def run_hyperparameter_tuning(self, 
                                 estimator: Estimator, 
                                 data_path: str) -> str:
        """Run hyperparameter tuning job."""
        
        tuning_config = self.config['hyperparameter_tuning']
        
        if not tuning_config['enabled']:
            logger.info("Hyperparameter tuning is disabled")
            return self.run_training(estimator, data_path)
        
        logger.info("Starting hyperparameter tuning...")
        
        # Configure hyperparameter ranges
        hyperparameter_ranges = {}
        
        for param, config in tuning_config['tunable_hyperparameters'].items():
            if config['type'] == 'Continuous':
                from sagemaker.tuner import ContinuousParameter
                hyperparameter_ranges[param] = ContinuousParameter(
                    config['min_value'], config['max_value']
                )
            elif config['type'] == 'Integer':
                from sagemaker.tuner import IntegerParameter
                hyperparameter_ranges[param] = IntegerParameter(
                    config['min_value'], config['max_value']
                )
            elif config['type'] == 'Categorical':
                from sagemaker.tuner import CategoricalParameter
                hyperparameter_ranges[param] = CategoricalParameter(
                    config['values']
                )
        
        # Create tuner
        tuner = HyperparameterTuner(
            estimator=estimator,
            objective_metric_name=tuning_config['objective_metric'],
            objective_type=tuning_config['objective_type'],
            hyperparameter_ranges=hyperparameter_ranges,
            strategy=tuning_config['strategy'],
            max_jobs=tuning_config['max_jobs'],
            max_parallel_jobs=tuning_config['max_parallel_jobs'],
            tags=self.config.get('tags', [])
        )
        
        # Start tuning
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        tuning_job_name = f"object-detection-tuning-{timestamp}"
        
        tuner.fit(
            inputs={'training': data_path},
            job_name=tuning_job_name
        )
        
        logger.info(f"Hyperparameter tuning completed: {tuning_job_name}")
        return tuning_job_name
    
    def create_model(self, training_job_name: str) -> Model:
        """Create SageMaker model from training job."""
        
        logger.info("Creating SageMaker model...")
        
        # Get model artifacts from training job
        training_job_desc = self.sagemaker_client.describe_training_job(
            TrainingJobName=training_job_name
        )
        
        model_artifacts = training_job_desc['ModelArtifacts']['S3ModelArtifacts']
        
        # Create model
        model = Model(
            image_uri=self.config['docker']['image_uri'],
            model_data=model_artifacts,
            role=self.role,
            predictor_cls=Predictor,
            env={
                'SAGEMAKER_PROGRAM': 'inference.py',
                'SAGEMAKER_SUBMIT_DIRECTORY': '/opt/ml/code'
            },
            name=f"object-detection-model-{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"
        )
        
        logger.info(f"Model created: {model.name}")
        return model
    
    def deploy_real_time_endpoint(self, model: Model) -> Predictor:
        """Deploy model to real-time endpoint."""
        
        endpoint_config = self.config['endpoint']
        
        logger.info("Deploying real-time endpoint...")
        
        # Deploy endpoint
        predictor = model.deploy(
            initial_instance_count=endpoint_config['initial_instance_count'],
            instance_type=endpoint_config['instance_type'],
            endpoint_name=endpoint_config['endpoint_name'],
            data_capture_config=self._get_data_capture_config(),
            wait=True
        )
        
        # Configure auto-scaling if enabled
        if endpoint_config['auto_scaling']['enabled']:
            self._setup_auto_scaling(endpoint_config['endpoint_name'])
        
        logger.info(f"Real-time endpoint deployed: {endpoint_config['endpoint_name']}")
        return predictor
    
    def create_batch_transform_job(self, 
                                  model: Model,
                                  input_path: str,
                                  output_path: str = None) -> str:
        """Create batch transform job."""
        
        batch_config = self.config['batch_transform']
        
        if output_path is None:
            output_path = batch_config['output_path']
        
        logger.info("Creating batch transform job...")
        
        # Create transformer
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
        
        # Start transform job
        timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        job_name = f"object-detection-batch-{timestamp}"
        
        transformer.transform(
            data=input_path,
            content_type=batch_config['content_type'],
            split_type=batch_config['split_type'],
            job_name=job_name,
            wait=True
        )
        
        logger.info(f"Batch transform job completed: {job_name}")
        return job_name
    
    def _get_data_capture_config(self) -> Optional[Dict]:
        """Get data capture configuration."""
        
        data_capture_config = self.config['endpoint']['data_capture']
        
        if not data_capture_config['enabled']:
            return None
        
        from sagemaker.model_monitor import DataCaptureConfig
        
        return DataCaptureConfig(
            enable_capture=True,
            sampling_percentage=data_capture_config['sampling_percentage'],
            destination_s3_uri=data_capture_config['s3_output_path']
        )
    
    def _setup_auto_scaling(self, endpoint_name: str):
        """Setup auto-scaling for endpoint."""
        
        auto_scaling_config = self.config['endpoint']['auto_scaling']
        
        client = boto3.client('application-autoscaling', region_name=self.region)
        
        # Register scalable target
        client.register_scalable_target(
            ServiceNamespace='sagemaker',
            ResourceId=f'endpoint/{endpoint_name}/variant/AllTraffic',
            ScalableDimension='sagemaker:variant:DesiredInstanceCount',
            MinCapacity=auto_scaling_config['min_capacity'],
            MaxCapacity=auto_scaling_config['max_capacity']
        )
        
        # Create scaling policy
        client.put_scaling_policy(
            PolicyName=f'{endpoint_name}-scaling-policy',
            ServiceNamespace='sagemaker',
            ResourceId=f'endpoint/{endpoint_name}/variant/AllTraffic',
            ScalableDimension='sagemaker:variant:DesiredInstanceCount',
            PolicyType='TargetTrackingScaling',
            TargetTrackingScalingPolicyConfiguration={
                'TargetValue': auto_scaling_config['target_value'],
                'PredefinedMetricSpecification': {
                    'PredefinedMetricType': 'SageMakerVariantInvocationsPerInstance'
                },
                'ScaleInCooldown': auto_scaling_config['scale_in_cooldown'],
                'ScaleOutCooldown': auto_scaling_config['scale_out_cooldown']
            }
        )
        
        logger.info(f"Auto-scaling configured for endpoint: {endpoint_name}")
    
    def run_full_pipeline(self, 
                         data_path: str,
                         deploy_endpoint: bool = True,
                         run_batch_transform: bool = False,
                         batch_input_path: str = None) -> Dict[str, str]:
        """Run the complete pipeline."""
        
        results = {}
        
        try:
            # Step 1: Prepare data
            logger.info("=== Step 1: Preparing Data ===")
            s3_data_path = self.prepare_training_data(data_path)
            results['data_path'] = s3_data_path
            
            # Step 2: Create estimator
            logger.info("=== Step 2: Creating Estimator ===")
            estimator = self.create_estimator(
                image_uri=self.config['docker']['image_uri'],
                data_path=s3_data_path,
                hyperparameters=self.config['hyperparameters']
            )
            
            # Step 3: Run training or hyperparameter tuning
            logger.info("=== Step 3: Training Model ===")
            if self.config['hyperparameter_tuning']['enabled']:
                training_job_name = self.run_hyperparameter_tuning(estimator, s3_data_path)
            else:
                training_job_name = self.run_training(estimator, s3_data_path)
            
            results['training_job'] = training_job_name
            
            # Step 4: Create model
            logger.info("=== Step 4: Creating Model ===")
            model = self.create_model(training_job_name)
            results['model_name'] = model.name
            
            # Step 5: Deploy endpoint (optional)
            if deploy_endpoint:
                logger.info("=== Step 5: Deploying Endpoint ===")
                predictor = self.deploy_real_time_endpoint(model)
                results['endpoint_name'] = self.config['endpoint']['endpoint_name']
            
            # Step 6: Run batch transform (optional)
            if run_batch_transform and batch_input_path:
                logger.info("=== Step 6: Running Batch Transform ===")
                batch_job_name = self.create_batch_transform_job(model, batch_input_path)
                results['batch_job'] = batch_job_name
            
            logger.info("=== Pipeline completed successfully! ===")
            logger.info(f"Results: {json.dumps(results, indent=2)}")
            
            return results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            raise


def main():
    parser = argparse.ArgumentParser(description="Run SageMaker Object Detection Pipeline")
    parser.add_argument("--config", type=str, default="config/training_config.yaml",
                       help="Path to training configuration file")
    parser.add_argument("--data-path", type=str, required=True,
                       help="Path to training data (local or S3)")
    parser.add_argument("--region", type=str, default="us-east-1",
                       help="AWS region")
    parser.add_argument("--no-deploy", action="store_true",
                       help="Skip endpoint deployment")
    parser.add_argument("--batch-transform", action="store_true",
                       help="Run batch transform job")
    parser.add_argument("--batch-input", type=str,
                       help="Input path for batch transform")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = ObjectDetectionPipeline(args.config, args.region)
    
    # Run pipeline
    results = pipeline.run_full_pipeline(
        data_path=args.data_path,
        deploy_endpoint=not args.no_deploy,
        run_batch_transform=args.batch_transform,
        batch_input_path=args.batch_input
    )
    
    print("\n" + "="*50)
    print("PIPELINE RESULTS")
    print("="*50)
    for key, value in results.items():
        print(f"{key}: {value}")
    print("="*50)


if __name__ == "__main__":
    main()