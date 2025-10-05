"""
Model monitoring utilities for SageMaker Object Detection Pipeline.
Provides data quality and model performance monitoring capabilities.
"""

import boto3
import json
import yaml
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import logging
import numpy as np
from pathlib import Path

from sagemaker.model_monitor import (
    DefaultModelMonitor,
    ModelQualityMonitor,
    DataCaptureConfig,
    CronExpressionGenerator
)
from sagemaker.model_monitor.dataset_format import DatasetFormat

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ObjectDetectionMonitor:
    """Comprehensive monitoring for object detection models."""
    
    def __init__(self, 
                 role: str,
                 region: str = 'us-east-1',
                 bucket: str = None):
        self.role = role
        self.region = region
        self.session = boto3.Session(region_name=region)
        self.sagemaker_client = boto3.client('sagemaker', region_name=region)
        self.cloudwatch_client = boto3.client('cloudwatch', region_name=region)
        
        # Default bucket
        if bucket is None:
            import sagemaker
            sm_session = sagemaker.Session()
            self.bucket = sm_session.default_bucket()
        else:
            self.bucket = bucket
        
        logger.info(f"Monitor initialized for region {region}, bucket {self.bucket}")
    
    def setup_data_capture(self, 
                          endpoint_name: str,
                          sampling_percentage: int = 100,
                          s3_output_path: str = None) -> DataCaptureConfig:
        """Setup data capture for endpoint."""
        
        if s3_output_path is None:
            s3_output_path = f"s3://{self.bucket}/model-monitor/data-capture/{endpoint_name}"
        
        logger.info(f"Setting up data capture for {endpoint_name}")
        logger.info(f"Output path: {s3_output_path}")
        logger.info(f"Sampling: {sampling_percentage}%")
        
        data_capture_config = DataCaptureConfig(
            enable_capture=True,
            sampling_percentage=sampling_percentage,
            destination_s3_uri=s3_output_path,
            capture_options=["REQUEST", "RESPONSE"],
            csv_content_types=["text/csv"],
            json_content_types=["application/json"]
        )
        
        return data_capture_config
    
    def create_data_quality_monitor(self,
                                  endpoint_name: str,
                                  baseline_dataset_uri: str = None,
                                  schedule_expression: str = "cron(0 * * * ? *)",  # Hourly
                                  monitor_name: str = None) -> DefaultModelMonitor:
        """Create data quality monitoring schedule."""
        
        if monitor_name is None:
            monitor_name = f"{endpoint_name}-data-quality"
        
        logger.info(f"Creating data quality monitor: {monitor_name}")
        
        # Create monitor
        data_quality_monitor = DefaultModelMonitor(
            role=self.role,
            instance_count=1,
            instance_type='ml.m5.xlarge',
            volume_size_in_gb=20,
            max_runtime_in_seconds=3600,
            sagemaker_session=self.session
        )
        
        # Output path for monitoring results
        output_s3_uri = f"s3://{self.bucket}/model-monitor/data-quality/{endpoint_name}"
        
        # Create baseline if dataset provided
        if baseline_dataset_uri:
            logger.info("Creating baseline...")
            baseline_results = data_quality_monitor.suggest_baseline(
                baseline_dataset=baseline_dataset_uri,
                dataset_format=DatasetFormat.csv(header=True),
                output_s3_uri=f"{output_s3_uri}/baseline"
            )
            
            # Wait for baseline job to complete
            baseline_results.wait()
            logger.info("Baseline creation completed")
        
        # Create monitoring schedule
        data_quality_monitor.create_monitoring_schedule(
            monitor_schedule_name=monitor_name,
            endpoint_input=endpoint_name,
            output_s3_uri=output_s3_uri,
            statistics=baseline_results.baseline_statistics if baseline_dataset_uri else None,
            constraints=baseline_results.suggested_constraints if baseline_dataset_uri else None,
            schedule_cron_expression=schedule_expression,
            enable_cloudwatch_metrics=True
        )
        
        logger.info(f"Data quality monitoring schedule created: {monitor_name}")
        return data_quality_monitor
    
    def create_model_quality_monitor(self,
                                   endpoint_name: str,
                                   ground_truth_s3_uri: str,
                                   problem_type: str = "ObjectDetection",
                                   schedule_expression: str = "cron(0 0 * * ? *)",  # Daily
                                   monitor_name: str = None) -> ModelQualityMonitor:
        """Create model quality monitoring schedule."""
        
        if monitor_name is None:
            monitor_name = f"{endpoint_name}-model-quality"
        
        logger.info(f"Creating model quality monitor: {monitor_name}")
        
        # Create monitor
        model_quality_monitor = ModelQualityMonitor(
            role=self.role,
            instance_count=1,
            instance_type='ml.m5.xlarge',
            volume_size_in_gb=20,
            max_runtime_in_seconds=3600,
            sagemaker_session=self.session
        )
        
        # Output path for monitoring results
        output_s3_uri = f"s3://{self.bucket}/model-monitor/model-quality/{endpoint_name}"
        
        # Create monitoring schedule
        model_quality_monitor.create_monitoring_schedule(
            monitor_schedule_name=monitor_name,
            endpoint_input=endpoint_name,
            output_s3_uri=output_s3_uri,
            problem_type=problem_type,
            ground_truth_input=ground_truth_s3_uri,
            schedule_cron_expression=schedule_expression,
            enable_cloudwatch_metrics=True
        )
        
        logger.info(f"Model quality monitoring schedule created: {monitor_name}")
        return model_quality_monitor
    
    def setup_cloudwatch_alarms(self, endpoint_name: str, config: Dict[str, Any]):
        """Setup CloudWatch alarms for endpoint monitoring."""
        
        logger.info(f"Setting up CloudWatch alarms for {endpoint_name}")
        
        alarms = [
            {
                'name': f"{endpoint_name}-ModelLatency",
                'description': "High model latency alarm",
                'metric_name': 'ModelLatency',
                'threshold': config.get('latency_threshold', 5000),  # 5 seconds
                'comparison_operator': 'GreaterThanThreshold'
            },
            {
                'name': f"{endpoint_name}-Invocations",
                'description': "Low invocation count alarm",
                'metric_name': 'Invocations',
                'threshold': config.get('min_invocations', 1),
                'comparison_operator': 'LessThanThreshold'
            },
            {
                'name': f"{endpoint_name}-Invocation4XXErrors",
                'description': "High 4XX error rate alarm",
                'metric_name': 'Invocation4XXErrors',
                'threshold': config.get('error_4xx_threshold', 5),
                'comparison_operator': 'GreaterThanThreshold'
            },
            {
                'name': f"{endpoint_name}-Invocation5XXErrors",
                'description': "High 5XX error rate alarm",
                'metric_name': 'Invocation5XXErrors',
                'threshold': config.get('error_5xx_threshold', 1),
                'comparison_operator': 'GreaterThanThreshold'
            }
        ]
        
        created_alarms = []
        
        for alarm_config in alarms:
            try:
                self.cloudwatch_client.put_metric_alarm(
                    AlarmName=alarm_config['name'],
                    ComparisonOperator=alarm_config['comparison_operator'],
                    EvaluationPeriods=2,
                    MetricName=alarm_config['metric_name'],
                    Namespace='AWS/SageMaker',
                    Period=300,  # 5 minutes
                    Statistic='Average',
                    Threshold=alarm_config['threshold'],
                    ActionsEnabled=True,
                    AlarmActions=[
                        # Add SNS topic ARN here if you want notifications
                    ],
                    AlarmDescription=alarm_config['description'],
                    Dimensions=[
                        {
                            'Name': 'EndpointName',
                            'Value': endpoint_name
                        },
                        {
                            'Name': 'VariantName',
                            'Value': 'AllTraffic'
                        }
                    ],
                    Unit='Count' if 'Error' in alarm_config['metric_name'] or 'Invocations' in alarm_config['metric_name'] else 'Milliseconds'
                )
                
                created_alarms.append(alarm_config['name'])
                logger.info(f"Created alarm: {alarm_config['name']}")
                
            except Exception as e:
                logger.error(f"Failed to create alarm {alarm_config['name']}: {str(e)}")
        
        logger.info(f"Created {len(created_alarms)} CloudWatch alarms")
        return created_alarms
    
    def get_endpoint_metrics(self, 
                           endpoint_name: str,
                           start_time: datetime = None,
                           end_time: datetime = None,
                           period: int = 300) -> Dict[str, List]:
        """Retrieve endpoint metrics from CloudWatch."""
        
        if end_time is None:
            end_time = datetime.utcnow()
        if start_time is None:
            start_time = end_time - timedelta(hours=24)
        
        logger.info(f"Retrieving metrics for {endpoint_name} from {start_time} to {end_time}")
        
        metrics = [
            'Invocations',
            'ModelLatency',
            'Invocation4XXErrors',
            'Invocation5XXErrors'
        ]
        
        results = {}
        
        for metric_name in metrics:
            try:
                response = self.cloudwatch_client.get_metric_statistics(
                    Namespace='AWS/SageMaker',
                    MetricName=metric_name,
                    Dimensions=[
                        {
                            'Name': 'EndpointName',
                            'Value': endpoint_name
                        },
                        {
                            'Name': 'VariantName',
                            'Value': 'AllTraffic'
                        }
                    ],
                    StartTime=start_time,
                    EndTime=end_time,
                    Period=period,
                    Statistics=['Sum', 'Average', 'Maximum']
                )
                
                # Sort datapoints by timestamp
                datapoints = sorted(response['Datapoints'], key=lambda x: x['Timestamp'])
                results[metric_name] = datapoints
                
            except Exception as e:
                logger.error(f"Failed to get metric {metric_name}: {str(e)}")
                results[metric_name] = []
        
        return results
    
    def analyze_model_drift(self, 
                          endpoint_name: str,
                          baseline_period_hours: int = 168,  # 7 days
                          comparison_period_hours: int = 24) -> Dict[str, Any]:
        """Analyze model performance drift."""
        
        logger.info(f"Analyzing model drift for {endpoint_name}")
        
        end_time = datetime.utcnow()
        comparison_start = end_time - timedelta(hours=comparison_period_hours)
        baseline_start = end_time - timedelta(hours=baseline_period_hours)
        baseline_end = end_time - timedelta(hours=comparison_period_hours)
        
        # Get metrics for both periods
        baseline_metrics = self.get_endpoint_metrics(
            endpoint_name, baseline_start, baseline_end
        )
        current_metrics = self.get_endpoint_metrics(
            endpoint_name, comparison_start, end_time
        )
        
        drift_analysis = {
            'endpoint_name': endpoint_name,
            'analysis_time': end_time.isoformat(),
            'baseline_period': f"{baseline_start.isoformat()} to {baseline_end.isoformat()}",
            'current_period': f"{comparison_start.isoformat()} to {end_time.isoformat()}",
            'metrics': {}
        }
        
        # Analyze each metric
        for metric_name in ['Invocations', 'ModelLatency']:
            baseline_values = [dp['Average'] for dp in baseline_metrics.get(metric_name, [])]
            current_values = [dp['Average'] for dp in current_metrics.get(metric_name, [])]
            
            if baseline_values and current_values:
                baseline_mean = np.mean(baseline_values)
                current_mean = np.mean(current_values)
                
                # Calculate percentage change
                if baseline_mean > 0:
                    percentage_change = ((current_mean - baseline_mean) / baseline_mean) * 100
                else:
                    percentage_change = 0
                
                drift_analysis['metrics'][metric_name] = {
                    'baseline_mean': baseline_mean,
                    'current_mean': current_mean,
                    'percentage_change': percentage_change,
                    'drift_detected': abs(percentage_change) > 20  # 20% threshold
                }
        
        logger.info(f"Drift analysis completed for {endpoint_name}")
        return drift_analysis
    
    def generate_monitoring_report(self, 
                                 endpoint_name: str,
                                 report_period_hours: int = 24,
                                 save_path: str = None) -> Dict[str, Any]:
        """Generate comprehensive monitoring report."""
        
        logger.info(f"Generating monitoring report for {endpoint_name}")
        
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=report_period_hours)
        
        # Get endpoint metrics
        metrics = self.get_endpoint_metrics(endpoint_name, start_time, end_time)
        
        # Calculate summary statistics
        report = {
            'endpoint_name': endpoint_name,
            'report_period': f"{start_time.isoformat()} to {end_time.isoformat()}",
            'generated_at': end_time.isoformat(),
            'summary': {}
        }
        
        # Calculate metrics summary
        for metric_name, datapoints in metrics.items():
            if datapoints:
                values = [dp.get('Sum', dp.get('Average', 0)) for dp in datapoints]
                report['summary'][metric_name] = {
                    'total_datapoints': len(values),
                    'average': np.mean(values),
                    'maximum': np.max(values),
                    'minimum': np.min(values),
                    'latest_value': values[-1] if values else 0
                }
            else:
                report['summary'][metric_name] = {
                    'total_datapoints': 0,
                    'average': 0,
                    'maximum': 0,
                    'minimum': 0,
                    'latest_value': 0
                }
        
        # Add drift analysis
        report['drift_analysis'] = self.analyze_model_drift(endpoint_name)
        
        # Add health status
        error_rate = report['summary'].get('Invocation4XXErrors', {}).get('average', 0) + \
                    report['summary'].get('Invocation5XXErrors', {}).get('average', 0)
        
        latency = report['summary'].get('ModelLatency', {}).get('average', 0)
        
        report['health_status'] = {
            'overall': 'healthy' if error_rate < 5 and latency < 5000 else 'warning',
            'error_rate': error_rate,
            'average_latency_ms': latency,
            'recommendations': []
        }
        
        # Add recommendations
        if error_rate > 5:
            report['health_status']['recommendations'].append("High error rate detected - investigate logs")
        if latency > 5000:
            report['health_status']['recommendations'].append("High latency detected - consider scaling or optimization")
        
        # Save report if path provided
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2)
            logger.info(f"Report saved to: {save_path}")
        
        logger.info("Monitoring report generated successfully")
        return report


def create_monitoring_dashboard(endpoint_name: str, 
                              cloudwatch_client,
                              dashboard_name: str = None) -> str:
    """Create CloudWatch dashboard for endpoint monitoring."""
    
    if dashboard_name is None:
        dashboard_name = f"ObjectDetection-{endpoint_name}"
    
    dashboard_body = {
        "widgets": [
            {
                "type": "metric",
                "x": 0, "y": 0,
                "width": 12, "height": 6,
                "properties": {
                    "metrics": [
                        ["AWS/SageMaker", "Invocations", "EndpointName", endpoint_name, "VariantName", "AllTraffic"],
                        [".", "ModelLatency", ".", ".", ".", "."]
                    ],
                    "period": 300,
                    "stat": "Average",
                    "region": "us-east-1",
                    "title": "Invocations and Latency"
                }
            },
            {
                "type": "metric",
                "x": 12, "y": 0,
                "width": 12, "height": 6,
                "properties": {
                    "metrics": [
                        ["AWS/SageMaker", "Invocation4XXErrors", "EndpointName", endpoint_name, "VariantName", "AllTraffic"],
                        [".", "Invocation5XXErrors", ".", ".", ".", "."]
                    ],
                    "period": 300,
                    "stat": "Sum",
                    "region": "us-east-1",
                    "title": "Errors"
                }
            }
        ]
    }
    
    try:
        cloudwatch_client.put_dashboard(
            DashboardName=dashboard_name,
            DashboardBody=json.dumps(dashboard_body)
        )
        logger.info(f"Dashboard created: {dashboard_name}")
        return dashboard_name
    except Exception as e:
        logger.error(f"Failed to create dashboard: {str(e)}")
        return None


if __name__ == "__main__":
    # Example usage
    import sagemaker
    
    # Initialize
    role = sagemaker.get_execution_role()
    monitor = ObjectDetectionMonitor(role)
    
    # Setup monitoring for an endpoint
    endpoint_name = "object-detection-endpoint"
    
    # Create data capture
    data_capture_config = monitor.setup_data_capture(endpoint_name)
    
    # Setup CloudWatch alarms
    alarm_config = {
        'latency_threshold': 3000,
        'error_4xx_threshold': 10,
        'error_5xx_threshold': 1
    }
    
    monitor.setup_cloudwatch_alarms(endpoint_name, alarm_config)
    
    # Generate monitoring report
    report = monitor.generate_monitoring_report(endpoint_name)
    print(json.dumps(report, indent=2))