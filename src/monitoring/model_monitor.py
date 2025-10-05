"""
Model monitoring utilities for SageMaker object detection pipeline.
Handles data quality, model quality, and bias monitoring.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import boto3
import numpy as np
import pandas as pd
from sagemaker.model_monitor import DefaultModelMonitor, ModelQualityMonitor
from sagemaker.model_monitor.dataset_format import DatasetFormat
import sagemaker

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ObjectDetectionModelMonitor:
    """Model monitoring for object detection endpoints."""
    
    def __init__(self, 
                 role: str,
                 region: str = 'us-east-1',
                 instance_type: str = 'ml.m5.xlarge'):
        self.role = role
        self.region = region
        self.instance_type = instance_type
        
        # Initialize SageMaker session
        self.session = sagemaker.Session(boto3.Session(region_name=region))
        self.sagemaker_client = boto3.client('sagemaker', region_name=region)
        self.cloudwatch_client = boto3.client('cloudwatch', region_name=region)
        
        logger.info(f"Model monitor initialized for region {region}")
    
    def create_data_quality_monitor(self,
                                   endpoint_name: str,
                                   schedule_name: str,
                                   output_s3_uri: str,
                                   baseline_dataset_uri: Optional[str] = None,
                                   schedule_expression: str = "cron(0 * * * ? *)",
                                   instance_count: int = 1) -> DefaultModelMonitor:
        """Create data quality monitoring schedule."""
        
        logger.info(f"Creating data quality monitor for endpoint: {endpoint_name}")
        
        monitor = DefaultModelMonitor(
            role=self.role,
            instance_count=instance_count,
            instance_type=self.instance_type,
            volume_size_in_gb=20,
            max_runtime_in_seconds=3600,
            sagemaker_session=self.session
        )
        
        # Create baseline if provided
        baseline_job_name = None
        if baseline_dataset_uri:
            baseline_job_name = f"{schedule_name}-baseline-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            
            logger.info("Creating data quality baseline...")
            monitor.suggest_baseline(
                baseline_dataset=baseline_dataset_uri,
                dataset_format=DatasetFormat.csv(header=True),
                output_s3_uri=f"{output_s3_uri}/baseline",
                job_name=baseline_job_name
            )
        
        # Create monitoring schedule
        logger.info("Creating data quality monitoring schedule...")
        monitor.create_monitoring_schedule(
            monitor_schedule_name=schedule_name,
            endpoint_input=endpoint_name,
            output_s3_uri=f"{output_s3_uri}/reports",
            statistics=None,  # Will use baseline statistics if available
            constraints=None,  # Will use baseline constraints if available
            schedule_cron_expression=schedule_expression,
            enable_cloudwatch_metrics=True
        )
        
        logger.info(f"Data quality monitor created: {schedule_name}")
        return monitor
    
    def create_model_quality_monitor(self,
                                   endpoint_name: str,
                                   schedule_name: str,
                                   output_s3_uri: str,
                                   ground_truth_s3_uri: str,
                                   schedule_expression: str = "cron(0 0 * * ? *)",
                                   instance_count: int = 1) -> ModelQualityMonitor:
        """Create model quality monitoring schedule."""
        
        logger.info(f"Creating model quality monitor for endpoint: {endpoint_name}")
        
        monitor = ModelQualityMonitor(
            role=self.role,
            instance_count=instance_count,
            instance_type=self.instance_type,
            volume_size_in_gb=20,
            max_runtime_in_seconds=3600,
            sagemaker_session=self.session
        )
        
        # Create monitoring schedule
        logger.info("Creating model quality monitoring schedule...")
        monitor.create_monitoring_schedule(
            monitor_schedule_name=schedule_name,
            endpoint_input=endpoint_name,
            output_s3_uri=f"{output_s3_uri}/reports",
            problem_type='ObjectDetection',
            ground_truth_input=ground_truth_s3_uri,
            schedule_cron_expression=schedule_expression
        )
        
        logger.info(f"Model quality monitor created: {schedule_name}")
        return monitor
    
    def create_custom_metrics(self, endpoint_name: str) -> List[Dict]:
        """Create custom CloudWatch metrics for object detection."""
        
        logger.info("Creating custom CloudWatch metrics...")
        
        # Define custom metrics
        custom_metrics = [
            {
                'MetricName': 'DetectionCount',
                'Namespace': f'SageMaker/Endpoints/{endpoint_name}',
                'Dimensions': [
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ]
            },
            {
                'MetricName': 'AverageConfidence',
                'Namespace': f'SageMaker/Endpoints/{endpoint_name}',
                'Dimensions': [
                    {
                        'Name': 'EndpointName', 
                        'Value': endpoint_name
                    }
                ]
            },
            {
                'MetricName': 'ClassDistribution',
                'Namespace': f'SageMaker/Endpoints/{endpoint_name}',
                'Dimensions': [
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    },
                    {
                        'Name': 'ClassName',
                        'Value': 'PLACEHOLDER'  # Will be replaced per class
                    }
                ]
            }
        ]
        
        logger.info(f"Defined {len(custom_metrics)} custom metrics")
        return custom_metrics
    
    def publish_detection_metrics(self, 
                                 endpoint_name: str,
                                 predictions: List[Dict],
                                 timestamp: Optional[datetime] = None):
        """Publish detection metrics to CloudWatch."""
        
        if timestamp is None:
            timestamp = datetime.utcnow()
        
        if not predictions:
            logger.warning("No predictions to publish metrics for")
            return
        
        # Calculate metrics
        detection_count = len(predictions)
        confidences = [pred['confidence'] for pred in predictions]
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        # Count by class
        class_counts = {}
        for pred in predictions:
            class_name = pred.get('class_name', 'unknown')
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Publish metrics
        try:
            # Detection count
            self.cloudwatch_client.put_metric_data(
                Namespace=f'SageMaker/Endpoints/{endpoint_name}',
                MetricData=[
                    {
                        'MetricName': 'DetectionCount',
                        'Value': detection_count,
                        'Timestamp': timestamp,
                        'Dimensions': [
                            {
                                'Name': 'EndpointName',
                                'Value': endpoint_name
                            }
                        ]
                    }
                ]
            )
            
            # Average confidence
            self.cloudwatch_client.put_metric_data(
                Namespace=f'SageMaker/Endpoints/{endpoint_name}',
                MetricData=[
                    {
                        'MetricName': 'AverageConfidence',
                        'Value': avg_confidence,
                        'Timestamp': timestamp,
                        'Dimensions': [
                            {
                                'Name': 'EndpointName',
                                'Value': endpoint_name
                            }
                        ]
                    }
                ]
            )
            
            # Class distribution
            for class_name, count in class_counts.items():
                self.cloudwatch_client.put_metric_data(
                    Namespace=f'SageMaker/Endpoints/{endpoint_name}',
                    MetricData=[
                        {
                            'MetricName': 'ClassDistribution',
                            'Value': count,
                            'Timestamp': timestamp,
                            'Dimensions': [
                                {
                                    'Name': 'EndpointName',
                                    'Value': endpoint_name
                                },
                                {
                                    'Name': 'ClassName',
                                    'Value': class_name
                                }
                            ]
                        }
                    ]
                )
            
            logger.info(f"Published metrics for {detection_count} detections")
            
        except Exception as e:
            logger.error(f"Failed to publish metrics: {str(e)}")
    
    def create_cloudwatch_alarms(self, 
                                endpoint_name: str,
                                sns_topic_arn: Optional[str] = None) -> List[str]:
        """Create CloudWatch alarms for model monitoring."""
        
        logger.info(f"Creating CloudWatch alarms for endpoint: {endpoint_name}")
        
        alarm_names = []
        
        # High error rate alarm
        error_alarm_name = f"{endpoint_name}-high-error-rate"
        try:
            self.cloudwatch_client.put_metric_alarm(
                AlarmName=error_alarm_name,
                ComparisonOperator='GreaterThanThreshold',
                EvaluationPeriods=2,
                MetricName='ModelLatency',
                Namespace='AWS/SageMaker/Endpoints',
                Period=300,
                Statistic='Average',
                Threshold=5000.0,  # 5 second threshold
                ActionsEnabled=True,
                AlarmActions=[sns_topic_arn] if sns_topic_arn else [],
                AlarmDescription=f'High latency alarm for {endpoint_name}',
                Dimensions=[
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ],
                Unit='Milliseconds'
            )
            alarm_names.append(error_alarm_name)
            
        except Exception as e:
            logger.error(f"Failed to create error rate alarm: {str(e)}")
        
        # High latency alarm
        latency_alarm_name = f"{endpoint_name}-high-latency"
        try:
            self.cloudwatch_client.put_metric_alarm(
                AlarmName=latency_alarm_name,
                ComparisonOperator='GreaterThanThreshold',
                EvaluationPeriods=2,
                MetricName='ModelLatency',
                Namespace='AWS/SageMaker/Endpoints',
                Period=300,
                Statistic='Average',
                Threshold=5000.0,  # 5 second threshold
                ActionsEnabled=True,
                AlarmActions=[sns_topic_arn] if sns_topic_arn else [],
                AlarmDescription=f'High latency alarm for {endpoint_name}',
                Dimensions=[
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ],
                Unit='Milliseconds'
            )
            alarm_names.append(latency_alarm_name)
            
        except Exception as e:
            logger.error(f"Failed to create latency alarm: {str(e)}")
        
        # Low detection count alarm
        detection_alarm_name = f"{endpoint_name}-low-detection-count"
        try:
            self.cloudwatch_client.put_metric_alarm(
                AlarmName=detection_alarm_name,
                ComparisonOperator='LessThanThreshold',
                EvaluationPeriods=3,
                MetricName='DetectionCount',
                Namespace=f'SageMaker/Endpoints/{endpoint_name}',
                Period=3600,  # 1 hour
                Statistic='Average',
                Threshold=1.0,
                ActionsEnabled=True,
                AlarmActions=[sns_topic_arn] if sns_topic_arn else [],
                AlarmDescription=f'Low detection count alarm for {endpoint_name}',
                Dimensions=[
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ],
                Unit='Count'
            )
            alarm_names.append(detection_alarm_name)
            
        except Exception as e:
            logger.error(f"Failed to create detection count alarm: {str(e)}")
        
        logger.info(f"Created {len(alarm_names)} CloudWatch alarms")
        return alarm_names
    
    def generate_monitoring_report(self, 
                                  endpoint_name: str,
                                  start_time: datetime,
                                  end_time: datetime) -> Dict[str, Any]:
        """Generate comprehensive monitoring report."""
        
        logger.info(f"Generating monitoring report for {endpoint_name}")
        
        try:
            # Get CloudWatch metrics
            metrics = self.cloudwatch_client.get_metric_statistics(
                Namespace='AWS/SageMaker/Endpoints',
                MetricName='Invocations',
                Dimensions=[
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ],
                StartTime=start_time,
                EndTime=end_time,
                Period=3600,  # 1 hour intervals
                Statistics=['Sum', 'Average']
            )
            
            # Calculate summary statistics
            total_invocations = sum([point['Sum'] for point in metrics['Datapoints']])
            avg_invocations_per_hour = np.mean([point['Sum'] for point in metrics['Datapoints']]) if metrics['Datapoints'] else 0
            
            # Get latency metrics
            latency_metrics = self.cloudwatch_client.get_metric_statistics(
                Namespace='AWS/SageMaker/Endpoints',
                MetricName='ModelLatency',
                Dimensions=[
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ],
                StartTime=start_time,
                EndTime=end_time,
                Period=3600,
                Statistics=['Average', 'Maximum', 'Minimum']
            )
            
            avg_latency = np.mean([point['Average'] for point in latency_metrics['Datapoints']]) if latency_metrics['Datapoints'] else 0
            max_latency = max([point['Maximum'] for point in latency_metrics['Datapoints']]) if latency_metrics['Datapoints'] else 0
            min_latency = min([point['Minimum'] for point in latency_metrics['Datapoints']]) if latency_metrics['Datapoints'] else 0
            
            # Compile report
            report = {
                'endpoint_name': endpoint_name,
                'report_period': {
                    'start_time': start_time.isoformat(),
                    'end_time': end_time.isoformat()
                },
                'invocation_metrics': {
                    'total_invocations': total_invocations,
                    'average_invocations_per_hour': avg_invocations_per_hour
                },
                'latency_metrics': {
                    'average_latency_ms': avg_latency,
                    'maximum_latency_ms': max_latency,
                    'minimum_latency_ms': min_latency
                },
                'generated_at': datetime.utcnow().isoformat()
            }
            
            logger.info("Monitoring report generated successfully")
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate monitoring report: {str(e)}")
            return {'error': str(e)}
    
    def cleanup_monitoring_schedules(self, schedule_names: List[str]):
        """Clean up monitoring schedules."""
        
        logger.info(f"Cleaning up {len(schedule_names)} monitoring schedules")
        
        for schedule_name in schedule_names:
            try:
                self.sagemaker_client.delete_monitoring_schedule(
                    MonitoringScheduleName=schedule_name
                )
                logger.info(f"Deleted monitoring schedule: {schedule_name}")
                
            except Exception as e:
                logger.error(f"Failed to delete monitoring schedule {schedule_name}: {str(e)}")
    
    def list_monitoring_schedules(self, endpoint_name: str = None) -> List[Dict]:
        """List monitoring schedules, optionally filtered by endpoint."""
        
        try:
            response = self.sagemaker_client.list_monitoring_schedules()
            schedules = response['MonitoringScheduleSummaries']
            
            if endpoint_name:
                # Filter by endpoint name
                filtered_schedules = []
                for schedule in schedules:
                    try:
                        schedule_details = self.sagemaker_client.describe_monitoring_schedule(
                            MonitoringScheduleName=schedule['MonitoringScheduleName']
                        )
                        
                        endpoint_input = schedule_details.get('MonitoringScheduleConfig', {}).get('MonitoringJobDefinition', {}).get('MonitoringInputs', [{}])[0].get('EndpointInput', {}).get('EndpointName')
                        
                        if endpoint_input == endpoint_name:
                            filtered_schedules.append(schedule)
                            
                    except Exception as e:
                        logger.warning(f"Failed to get details for schedule {schedule['MonitoringScheduleName']}: {str(e)}")
                
                schedules = filtered_schedules
            
            logger.info(f"Found {len(schedules)} monitoring schedules")
            return schedules
            
        except Exception as e:
            logger.error(f"Failed to list monitoring schedules: {str(e)}")
            return []


if __name__ == "__main__":
    # Example usage
    import sagemaker
    
    role = sagemaker.get_execution_role()
    monitor = ObjectDetectionModelMonitor(role)
    
    # Example: Create data quality monitor
    # monitor.create_data_quality_monitor(
    #     endpoint_name="object-detection-endpoint",
    #     schedule_name="object-detection-data-quality",
    #     output_s3_uri="s3://my-bucket/monitoring/data-quality"
    # )