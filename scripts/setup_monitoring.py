#!/usr/bin/env python3
"""
Setup monitoring for SageMaker Object Detection Pipeline.
Creates monitoring schedules, alarms, and dashboards.
"""

import argparse
import yaml
import json
import boto3
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import sagemaker
from monitoring.model_monitor import ObjectDetectionModelMonitor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MonitoringSetup:
    """Setup comprehensive monitoring for object detection models."""
    
    def __init__(self, config_path: str, region: str = 'us-east-1'):
        self.region = region
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize AWS services
        self.session = sagemaker.Session(boto3.Session(region_name=region))
        self.role = sagemaker.get_execution_role()
        self.cloudwatch_client = boto3.client('cloudwatch', region_name=region)
        self.sns_client = boto3.client('sns', region_name=region)
        
        # Initialize model monitor
        self.model_monitor = ObjectDetectionModelMonitor(self.role, region)
        
        # Get account info
        sts = boto3.client('sts', region_name=region)
        self.account_id = sts.get_caller_identity()['Account']
        
        # Update config placeholders
        self._update_config_placeholders()
        
        logger.info(f"Monitoring setup initialized for region {region}")
    
    def _update_config_placeholders(self):
        """Update configuration placeholders."""
        config_str = yaml.dump(self.config)
        config_str = config_str.replace('{account_id}', self.account_id)
        config_str = config_str.replace('{region}', self.region)
        config_str = config_str.replace('{bucket}', self.session.default_bucket())
        self.config = yaml.safe_load(config_str)
    
    def create_sns_topic(self, topic_name: str) -> str:
        """Create SNS topic for notifications."""
        
        logger.info(f"Creating SNS topic: {topic_name}")
        
        try:
            response = self.sns_client.create_topic(Name=topic_name)
            topic_arn = response['TopicArn']
            
            # Set topic attributes for better delivery
            self.sns_client.set_topic_attributes(
                TopicArn=topic_arn,
                AttributeName='DisplayName',
                AttributeValue=f'Object Detection Monitoring - {topic_name}'
            )
            
            logger.info(f"SNS topic created: {topic_arn}")
            return topic_arn
            
        except Exception as e:
            logger.error(f"Failed to create SNS topic: {str(e)}")
            raise
    
    def subscribe_email_to_topic(self, topic_arn: str, email: str):
        """Subscribe email to SNS topic."""
        
        logger.info(f"Subscribing {email} to topic {topic_arn}")
        
        try:
            self.sns_client.subscribe(
                TopicArn=topic_arn,
                Protocol='email',
                Endpoint=email
            )
            
            logger.info(f"Email subscription created (confirmation required): {email}")
            
        except Exception as e:
            logger.error(f"Failed to subscribe email: {str(e)}")
    
    def setup_data_quality_monitoring(self, 
                                    endpoint_name: str,
                                    baseline_data_uri: str = None) -> str:
        """Setup data quality monitoring."""
        
        monitor_config = self.config.get('model_monitor', {}).get('data_quality', {})
        
        if not monitor_config.get('enabled', False):
            logger.info("Data quality monitoring is disabled")
            return None
        
        logger.info("Setting up data quality monitoring...")
        
        schedule_name = monitor_config['monitoring_schedule_name']
        output_s3_uri = monitor_config['s3_output_path']
        schedule_expression = monitor_config['schedule_expression']
        
        # Create data quality monitor
        monitor = self.model_monitor.create_data_quality_monitor(
            endpoint_name=endpoint_name,
            schedule_name=schedule_name,
            output_s3_uri=output_s3_uri,
            baseline_dataset_uri=baseline_data_uri,
            schedule_expression=schedule_expression
        )
        
        logger.info(f"Data quality monitoring setup completed: {schedule_name}")
        return schedule_name
    
    def setup_model_quality_monitoring(self, 
                                     endpoint_name: str,
                                     ground_truth_uri: str) -> str:
        """Setup model quality monitoring."""
        
        monitor_config = self.config.get('model_monitor', {}).get('model_quality', {})
        
        if not monitor_config.get('enabled', False):
            logger.info("Model quality monitoring is disabled")
            return None
        
        logger.info("Setting up model quality monitoring...")
        
        schedule_name = monitor_config['monitoring_schedule_name']
        output_s3_uri = monitor_config['s3_output_path']
        schedule_expression = monitor_config['schedule_expression']
        
        # Create model quality monitor
        monitor = self.model_monitor.create_model_quality_monitor(
            endpoint_name=endpoint_name,
            schedule_name=schedule_name,
            output_s3_uri=output_s3_uri,
            ground_truth_s3_uri=ground_truth_uri,
            schedule_expression=schedule_expression
        )
        
        logger.info(f"Model quality monitoring setup completed: {schedule_name}")
        return schedule_name
    
    def setup_cloudwatch_alarms(self, 
                               endpoint_name: str,
                               notification_topic_arn: str = None) -> List[str]:
        """Setup CloudWatch alarms."""
        
        logger.info("Setting up CloudWatch alarms...")
        
        # Create alarms
        alarm_names = self.model_monitor.create_cloudwatch_alarms(
            endpoint_name=endpoint_name,
            sns_topic_arn=notification_topic_arn
        )
        
        # Add custom alarms based on configuration
        custom_alarms = self.config.get('cloudwatch_alarms', [])
        
        for alarm_config in custom_alarms:
            try:
                alarm_name = f"{endpoint_name}-{alarm_config['name']}"
                
                self.cloudwatch_client.put_metric_alarm(
                    AlarmName=alarm_name,
                    ComparisonOperator=alarm_config['comparison_operator'],
                    EvaluationPeriods=alarm_config['evaluation_periods'],
                    MetricName=alarm_config['metric_name'],
                    Namespace=alarm_config['namespace'].replace('{endpoint_name}', endpoint_name),
                    Period=alarm_config['period'],
                    Statistic=alarm_config['statistic'],
                    Threshold=alarm_config['threshold'],
                    ActionsEnabled=True,
                    AlarmActions=[notification_topic_arn] if notification_topic_arn else [],
                    AlarmDescription=alarm_config['description'],
                    Dimensions=[\n                        {\n                            'Name': dim['name'],\n                            'Value': dim['value'].replace('{endpoint_name}', endpoint_name)\n                        } for dim in alarm_config.get('dimensions', [])\n                    ],\n                    Unit=alarm_config.get('unit', 'None')\n                )\n                \n                alarm_names.append(alarm_name)\n                logger.info(f\"Created custom alarm: {alarm_name}\")\n                \n            except Exception as e:\n                logger.error(f\"Failed to create custom alarm {alarm_config['name']}: {str(e)}\")\n        \n        logger.info(f\"CloudWatch alarms setup completed: {len(alarm_names)} alarms created\")\n        return alarm_names\n    \n    def create_cloudwatch_dashboard(self, \n                                   endpoint_name: str,\n                                   dashboard_name: str = None) -> str:\n        \"\"\"Create CloudWatch dashboard for monitoring.\"\"\"\n        \n        if dashboard_name is None:\n            dashboard_name = f\"ObjectDetection-{endpoint_name}\"\n        \n        logger.info(f\"Creating CloudWatch dashboard: {dashboard_name}\")\n        \n        # Define dashboard body\n        dashboard_body = {\n            \"widgets\": [\n                {\n                    \"type\": \"metric\",\n                    \"x\": 0,\n                    \"y\": 0,\n                    \"width\": 12,\n                    \"height\": 6,\n                    \"properties\": {\n                        \"metrics\": [\n                            [\"AWS/SageMaker/Endpoints\", \"Invocations\", \"EndpointName\", endpoint_name],\n                            [\".\", \"InvocationsPerInstance\", \".\", \".\"]\n                        ],\n                        \"view\": \"timeSeries\",\n                        \"stacked\": False,\n                        \"region\": self.region,\n                        \"title\": \"Endpoint Invocations\",\n                        \"period\": 300\n                    }\n                },\n                {\n                    \"type\": \"metric\",\n                    \"x\": 12,\n                    \"y\": 0,\n                    \"width\": 12,\n                    \"height\": 6,\n                    \"properties\": {\n                        \"metrics\": [\n                            [\"AWS/SageMaker/Endpoints\", \"ModelLatency\", \"EndpointName\", endpoint_name],\n                            [\".\", \"OverheadLatency\", \".\", \".\"]\n                        ],\n                        \"view\": \"timeSeries\",\n                        \"stacked\": False,\n                        \"region\": self.region,\n                        \"title\": \"Endpoint Latency\",\n                        \"period\": 300,\n                        \"yAxis\": {\n                            \"left\": {\n                                \"min\": 0\n                            }\n                        }\n                    }\n                },\n                {\n                    \"type\": \"metric\",\n                    \"x\": 0,\n                    \"y\": 6,\n                    \"width\": 12,\n                    \"height\": 6,\n                    \"properties\": {\n                        \"metrics\": [\n                            [f\"SageMaker/Endpoints/{endpoint_name}\", \"DetectionCount\", \"EndpointName\", endpoint_name],\n                            [\".\", \"AverageConfidence\", \".\", \".\"]\n                        ],\n                        \"view\": \"timeSeries\",\n                        \"stacked\": False,\n                        \"region\": self.region,\n                        \"title\": \"Detection Metrics\",\n                        \"period\": 300\n                    }\n                },\n                {\n                    \"type\": \"metric\",\n                    \"x\": 12,\n                    \"y\": 6,\n                    \"width\": 12,\n                    \"height\": 6,\n                    \"properties\": {\n                        \"metrics\": [\n                            [\"AWS/SageMaker/Endpoints\", \"ModelSetupTime\", \"EndpointName\", endpoint_name],\n                            [\".\", \"InvocationResponseCode\", \".\", \".\"]\n                        ],\n                        \"view\": \"timeSeries\",\n                        \"stacked\": False,\n                        \"region\": self.region,\n                        \"title\": \"Model Performance\",\n                        \"period\": 300\n                    }\n                }\n            ]\n        }\n        \n        try:\n            self.cloudwatch_client.put_dashboard(\n                DashboardName=dashboard_name,\n                DashboardBody=json.dumps(dashboard_body)\n            )\n            \n            logger.info(f\"CloudWatch dashboard created: {dashboard_name}\")\n            return dashboard_name\n            \n        except Exception as e:\n            logger.error(f\"Failed to create dashboard: {str(e)}\")\n            raise\n    \n    def setup_complete_monitoring(self, \n                                 endpoint_name: str,\n                                 notification_email: str = None,\n                                 baseline_data_uri: str = None,\n                                 ground_truth_uri: str = None) -> Dict[str, str]:\n        \"\"\"Setup complete monitoring stack.\"\"\"\n        \n        logger.info(f\"Setting up complete monitoring for endpoint: {endpoint_name}\")\n        \n        results = {\n            'endpoint_name': endpoint_name\n        }\n        \n        try:\n            # Create SNS topic for notifications\n            topic_name = f\"object-detection-{endpoint_name}-alerts\"\n            topic_arn = self.create_sns_topic(topic_name)\n            results['sns_topic_arn'] = topic_arn\n            \n            # Subscribe email if provided\n            if notification_email:\n                self.subscribe_email_to_topic(topic_arn, notification_email)\n                results['notification_email'] = notification_email\n            \n            # Setup data quality monitoring\n            if baseline_data_uri:\n                data_quality_schedule = self.setup_data_quality_monitoring(\n                    endpoint_name, baseline_data_uri\n                )\n                if data_quality_schedule:\n                    results['data_quality_schedule'] = data_quality_schedule\n            \n            # Setup model quality monitoring\n            if ground_truth_uri:\n                model_quality_schedule = self.setup_model_quality_monitoring(\n                    endpoint_name, ground_truth_uri\n                )\n                if model_quality_schedule:\n                    results['model_quality_schedule'] = model_quality_schedule\n            \n            # Setup CloudWatch alarms\n            alarm_names = self.setup_cloudwatch_alarms(endpoint_name, topic_arn)\n            results['cloudwatch_alarms'] = alarm_names\n            \n            # Create CloudWatch dashboard\n            dashboard_name = self.create_cloudwatch_dashboard(endpoint_name)\n            results['cloudwatch_dashboard'] = dashboard_name\n            \n            logger.info(\"Complete monitoring setup completed successfully\")\n            return results\n            \n        except Exception as e:\n            logger.error(f\"Failed to setup complete monitoring: {str(e)}\")\n            raise\n    \n    def cleanup_monitoring(self, endpoint_name: str):\n        \"\"\"Cleanup all monitoring resources for an endpoint.\"\"\"\n        \n        logger.info(f\"Cleaning up monitoring resources for endpoint: {endpoint_name}\")\n        \n        try:\n            # List and delete monitoring schedules\n            schedules = self.model_monitor.list_monitoring_schedules(endpoint_name)\n            schedule_names = [s['MonitoringScheduleName'] for s in schedules]\n            \n            if schedule_names:\n                self.model_monitor.cleanup_monitoring_schedules(schedule_names)\n            \n            # Delete CloudWatch alarms\n            try:\n                alarms_response = self.cloudwatch_client.describe_alarms(\n                    AlarmNamePrefix=endpoint_name\n                )\n                \n                alarm_names = [alarm['AlarmName'] for alarm in alarms_response['MetricAlarms']]\n                \n                if alarm_names:\n                    self.cloudwatch_client.delete_alarms(AlarmNames=alarm_names)\n                    logger.info(f\"Deleted {len(alarm_names)} CloudWatch alarms\")\n                    \n            except Exception as e:\n                logger.error(f\"Failed to delete CloudWatch alarms: {str(e)}\")\n            \n            # Delete dashboard\n            try:\n                dashboard_name = f\"ObjectDetection-{endpoint_name}\"\n                self.cloudwatch_client.delete_dashboards(\n                    DashboardNames=[dashboard_name]\n                )\n                logger.info(f\"Deleted CloudWatch dashboard: {dashboard_name}\")\n                \n            except Exception as e:\n                logger.error(f\"Failed to delete dashboard: {str(e)}\")\n            \n            logger.info(\"Monitoring cleanup completed\")\n            \n        except Exception as e:\n            logger.error(f\"Failed to cleanup monitoring: {str(e)}\")\n    \n    def generate_monitoring_report(self, \n                                  endpoint_name: str,\n                                  days_back: int = 7) -> Dict:\n        \"\"\"Generate monitoring report.\"\"\"\n        \n        end_time = datetime.utcnow()\n        start_time = end_time - timedelta(days=days_back)\n        \n        return self.model_monitor.generate_monitoring_report(\n            endpoint_name, start_time, end_time\n        )\n\n\ndef main():\n    parser = argparse.ArgumentParser(description=\"Setup SageMaker Object Detection Monitoring\")\n    parser.add_argument(\"--config\", type=str, default=\"config/deployment_config.yaml\",\n                       help=\"Path to deployment configuration file\")\n    parser.add_argument(\"--endpoint-name\", type=str, required=True,\n                       help=\"Name of SageMaker endpoint to monitor\")\n    parser.add_argument(\"--email\", type=str,\n                       help=\"Email address for notifications\")\n    parser.add_argument(\"--baseline-data\", type=str,\n                       help=\"S3 URI for baseline data (data quality monitoring)\")\n    parser.add_argument(\"--ground-truth\", type=str,\n                       help=\"S3 URI for ground truth data (model quality monitoring)\")\n    parser.add_argument(\"--cleanup\", action=\"store_true\",\n                       help=\"Cleanup monitoring resources instead of creating them\")\n    parser.add_argument(\"--report\", action=\"store_true\",\n                       help=\"Generate monitoring report\")\n    parser.add_argument(\"--region\", type=str, default=\"us-east-1\",\n                       help=\"AWS region\")\n    \n    args = parser.parse_args()\n    \n    # Initialize monitoring setup\n    monitoring = MonitoringSetup(args.config, args.region)\n    \n    if args.cleanup:\n        # Cleanup monitoring resources\n        monitoring.cleanup_monitoring(args.endpoint_name)\n        \n    elif args.report:\n        # Generate monitoring report\n        report = monitoring.generate_monitoring_report(args.endpoint_name)\n        print(json.dumps(report, indent=2))\n        \n    else:\n        # Setup monitoring\n        results = monitoring.setup_complete_monitoring(\n            endpoint_name=args.endpoint_name,\n            notification_email=args.email,\n            baseline_data_uri=args.baseline_data,\n            ground_truth_uri=args.ground_truth\n        )\n        \n        print(\"\\n\" + \"=\"*50)\n        print(\"MONITORING SETUP RESULTS\")\n        print(\"=\"*50)\n        for key, value in results.items():\n            if isinstance(value, list):\n                print(f\"{key}: {len(value)} items\")\n                for item in value[:5]:  # Show first 5 items\n                    print(f\"  - {item}\")\n                if len(value) > 5:\n                    print(f\"  ... and {len(value) - 5} more\")\n            else:\n                print(f\"{key}: {value}\")\n        print(\"=\"*50)\n        \n        if args.email:\n            print(f\"\\nIMPORTANT: Please check your email ({args.email}) and confirm the SNS subscription.\")\n\n\nif __name__ == \"__main__\":\n    main()"