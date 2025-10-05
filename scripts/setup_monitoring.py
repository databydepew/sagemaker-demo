#!/usr/bin/env python3
"""
Setup comprehensive monitoring for SageMaker Object Detection endpoints.
Creates data quality monitors, model quality monitors, and CloudWatch alarms.
"""

import argparse
import boto3
import yaml
import json
import sys
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from monitoring.model_monitor import ObjectDetectionMonitor, create_monitoring_dashboard

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Setup monitoring for SageMaker Object Detection endpoint")
    parser.add_argument("--endpoint-name", type=str, required=True,
                       help="Name of the SageMaker endpoint to monitor")
    parser.add_argument("--config", type=str, default="config/deployment_config.yaml",
                       help="Path to deployment configuration file")
    parser.add_argument("--region", type=str, default="us-east-1",
                       help="AWS region")
    parser.add_argument("--bucket", type=str,
                       help="S3 bucket for monitoring data (default: SageMaker default bucket)")
    parser.add_argument("--baseline-data", type=str,
                       help="S3 URI to baseline dataset for data quality monitoring")
    parser.add_argument("--ground-truth-data", type=str,
                       help="S3 URI to ground truth data for model quality monitoring")
    parser.add_argument("--setup-data-capture", action="store_true",
                       help="Setup data capture for the endpoint")
    parser.add_argument("--setup-data-quality", action="store_true",
                       help="Setup data quality monitoring")
    parser.add_argument("--setup-model-quality", action="store_true",
                       help="Setup model quality monitoring")
    parser.add_argument("--setup-alarms", action="store_true",
                       help="Setup CloudWatch alarms")
    parser.add_argument("--setup-dashboard", action="store_true",
                       help="Setup CloudWatch dashboard")
    parser.add_argument("--setup-all", action="store_true",
                       help="Setup all monitoring components")
    parser.add_argument("--sampling-percentage", type=int, default=100,
                       help="Data capture sampling percentage (default: 100)")
    
    args = parser.parse_args()
    
    # Load configuration if provided
    config = {}
    if Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    # Initialize monitor
    try:
        import sagemaker
        role = sagemaker.get_execution_role()
    except Exception:
        logger.error("Unable to get SageMaker execution role. Make sure you're running in a SageMaker environment.")
        return 1
    
    monitor = ObjectDetectionMonitor(
        role=role,
        region=args.region,
        bucket=args.bucket
    )
    
    # Check if endpoint exists
    sagemaker_client = boto3.client('sagemaker', region_name=args.region)
    try:
        endpoint_desc = sagemaker_client.describe_endpoint(EndpointName=args.endpoint_name)
        logger.info(f"Found endpoint: {args.endpoint_name}")
        logger.info(f"Status: {endpoint_desc['EndpointStatus']}")
    except Exception as e:
        logger.error(f"Endpoint not found: {args.endpoint_name}")
        logger.error(f"Error: {str(e)}")
        return 1
    
    # Setup monitoring components
    results = {
        'endpoint_name': args.endpoint_name,
        'monitoring_setup': {}
    }
    
    # Data Capture
    if args.setup_data_capture or args.setup_all:
        logger.info("=== Setting up Data Capture ===")
        try:
            # Note: Data capture needs to be configured during endpoint deployment
            # This is just for demonstration of the configuration
            data_capture_config = monitor.setup_data_capture(
                endpoint_name=args.endpoint_name,
                sampling_percentage=args.sampling_percentage
            )
            
            results['monitoring_setup']['data_capture'] = {
                'status': 'configured',
                'sampling_percentage': args.sampling_percentage,
                'note': 'Data capture must be enabled during endpoint deployment'
            }
            
            logger.info("Data capture configuration created (needs to be applied during deployment)")
            
        except Exception as e:
            logger.error(f"Failed to setup data capture: {str(e)}")
            results['monitoring_setup']['data_capture'] = {'status': 'failed', 'error': str(e)}
    
    # Data Quality Monitoring
    if args.setup_data_quality or args.setup_all:
        logger.info("=== Setting up Data Quality Monitoring ===")
        try:
            data_quality_monitor = monitor.create_data_quality_monitor(
                endpoint_name=args.endpoint_name,
                baseline_dataset_uri=args.baseline_data,
                schedule_expression="cron(0 * * * ? *)",  # Hourly
                monitor_name=f"{args.endpoint_name}-data-quality"
            )
            
            results['monitoring_setup']['data_quality'] = {
                'status': 'created',
                'monitor_name': f"{args.endpoint_name}-data-quality",
                'schedule': 'hourly'
            }
            
            logger.info("Data quality monitoring setup completed")
            
        except Exception as e:
            logger.error(f"Failed to setup data quality monitoring: {str(e)}")
            results['monitoring_setup']['data_quality'] = {'status': 'failed', 'error': str(e)}
    
    # Model Quality Monitoring
    if args.setup_model_quality or args.setup_all:
        if args.ground_truth_data:
            logger.info("=== Setting up Model Quality Monitoring ===")
            try:
                model_quality_monitor = monitor.create_model_quality_monitor(
                    endpoint_name=args.endpoint_name,
                    ground_truth_s3_uri=args.ground_truth_data,
                    problem_type="ObjectDetection",
                    schedule_expression="cron(0 0 * * ? *)",  # Daily
                    monitor_name=f"{args.endpoint_name}-model-quality"
                )
                
                results['monitoring_setup']['model_quality'] = {
                    'status': 'created',
                    'monitor_name': f"{args.endpoint_name}-model-quality",
                    'schedule': 'daily'
                }
                
                logger.info("Model quality monitoring setup completed")
                
            except Exception as e:
                logger.error(f"Failed to setup model quality monitoring: {str(e)}")
                results['monitoring_setup']['model_quality'] = {'status': 'failed', 'error': str(e)}
        else:
            logger.warning("Ground truth data required for model quality monitoring. Skipping.")
            results['monitoring_setup']['model_quality'] = {
                'status': 'skipped', 
                'reason': 'no_ground_truth_data'
            }
    
    # CloudWatch Alarms
    if args.setup_alarms or args.setup_all:
        logger.info("=== Setting up CloudWatch Alarms ===")
        try:
            # Get alarm configuration from config file or use defaults
            alarm_config = config.get('model_monitor', {}).get('alarm_config', {
                'latency_threshold': 5000,
                'error_4xx_threshold': 10,
                'error_5xx_threshold': 1,
                'min_invocations': 1
            })
            
            created_alarms = monitor.setup_cloudwatch_alarms(args.endpoint_name, alarm_config)
            
            results['monitoring_setup']['cloudwatch_alarms'] = {
                'status': 'created',
                'alarms': created_alarms,
                'count': len(created_alarms)
            }
            
            logger.info(f"Created {len(created_alarms)} CloudWatch alarms")
            
        except Exception as e:
            logger.error(f"Failed to setup CloudWatch alarms: {str(e)}")
            results['monitoring_setup']['cloudwatch_alarms'] = {'status': 'failed', 'error': str(e)}
    
    # CloudWatch Dashboard
    if args.setup_dashboard or args.setup_all:
        logger.info("=== Setting up CloudWatch Dashboard ===")
        try:
            cloudwatch_client = boto3.client('cloudwatch', region_name=args.region)
            dashboard_name = create_monitoring_dashboard(
                endpoint_name=args.endpoint_name,
                cloudwatch_client=cloudwatch_client,
                dashboard_name=f"ObjectDetection-{args.endpoint_name}"
            )
            
            if dashboard_name:
                results['monitoring_setup']['dashboard'] = {
                    'status': 'created',
                    'dashboard_name': dashboard_name,
                    'url': f"https://{args.region}.console.aws.amazon.com/cloudwatch/home?region={args.region}#dashboards:name={dashboard_name}"
                }
                logger.info(f"Dashboard created: {dashboard_name}")
            else:
                results['monitoring_setup']['dashboard'] = {'status': 'failed', 'error': 'unknown'}
                
        except Exception as e:
            logger.error(f"Failed to setup CloudWatch dashboard: {str(e)}")
            results['monitoring_setup']['dashboard'] = {'status': 'failed', 'error': str(e)}
    
    # Generate monitoring report
    logger.info("=== Generating Initial Monitoring Report ===")
    try:
        report = monitor.generate_monitoring_report(
            endpoint_name=args.endpoint_name,
            report_period_hours=1,  # Short period for initial report
            save_path=f"monitoring_report_{args.endpoint_name}.json"
        )
        
        results['initial_report'] = {
            'status': 'generated',
            'file': f"monitoring_report_{args.endpoint_name}.json",
            'health_status': report.get('health_status', {})
        }
        
        logger.info("Initial monitoring report generated")
        
    except Exception as e:
        logger.error(f"Failed to generate monitoring report: {str(e)}")
        results['initial_report'] = {'status': 'failed', 'error': str(e)}
    
    # Save setup results
    results_file = f"monitoring_setup_results_{args.endpoint_name}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Monitoring setup results saved to: {results_file}")
    
    # Print summary
    print("\n" + "="*60)
    print("MONITORING SETUP SUMMARY")
    print("="*60)
    print(f"Endpoint: {args.endpoint_name}")
    print(f"Region: {args.region}")
    
    for component, status in results['monitoring_setup'].items():
        status_text = status['status'].upper()
        if status['status'] == 'created':
            status_text += " ✓"
        elif status['status'] == 'failed':
            status_text += " ✗"
        elif status['status'] == 'skipped':
            status_text += " -"
        
        print(f"{component.replace('_', ' ').title()}: {status_text}")
    
    print("\nNext Steps:")
    print("1. Monitor endpoint performance in CloudWatch console")
    print("2. Review monitoring schedules in SageMaker console")
    print("3. Check data capture configuration")
    print("4. Set up SNS notifications for alarms (optional)")
    
    if results.get('monitoring_setup', {}).get('dashboard', {}).get('url'):
        print(f"5. View dashboard: {results['monitoring_setup']['dashboard']['url']}")
    
    print("="*60)
    
    return 0


if __name__ == "__main__":
    exit(main())