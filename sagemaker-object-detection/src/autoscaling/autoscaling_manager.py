"""
Auto-scaling management for SageMaker object detection endpoints.
Provides comprehensive auto-scaling policy creation and management.
"""

import boto3
import json
import yaml
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SageMakerAutoScalingManager:
    """Manages auto-scaling policies for SageMaker endpoints."""
    
    def __init__(self, region: str = 'us-east-1'):
        self.region = region
        
        # Initialize AWS clients
        self.autoscaling_client = boto3.client('application-autoscaling', region_name=region)
        self.cloudwatch_client = boto3.client('cloudwatch', region_name=region)
        self.sagemaker_client = boto3.client('sagemaker', region_name=region)
        
        # Resource namespace for SageMaker
        self.service_namespace = 'sagemaker'
        self.scalable_dimension = 'sagemaker:variant:DesiredInstanceCount'
        
        logger.info(f"Auto-scaling manager initialized for region {region}")
    
    def register_scalable_target(self,
                               endpoint_name: str,
                               variant_name: str = 'AllTraffic',
                               min_capacity: int = 1,
                               max_capacity: int = 10,
                               role_arn: Optional[str] = None) -> bool:
        """Register SageMaker endpoint as scalable target."""
        
        resource_id = f'endpoint/{endpoint_name}/variant/{variant_name}'
        
        logger.info(f"Registering scalable target: {resource_id}")
        
        try:
            response = self.autoscaling_client.register_scalable_target(
                ServiceNamespace=self.service_namespace,
                ResourceId=resource_id,
                ScalableDimension=self.scalable_dimension,
                MinCapacity=min_capacity,
                MaxCapacity=max_capacity,
                RoleArn=role_arn
            )
            
            logger.info(f"Scalable target registered successfully: {resource_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to register scalable target: {str(e)}")
            return False
    
    def create_target_tracking_policy(self,
                                    endpoint_name: str,
                                    policy_name: str,
                                    metric_type: str,
                                    target_value: float,
                                    variant_name: str = 'AllTraffic',
                                    scale_out_cooldown: int = 60,
                                    scale_in_cooldown: int = 300,
                                    disable_scale_in: bool = False) -> bool:
        """Create target tracking scaling policy."""
        
        resource_id = f'endpoint/{endpoint_name}/variant/{variant_name}'
        
        logger.info(f"Creating target tracking policy: {policy_name}")
        
        # Define metric specifications
        metric_specifications = {
            'SageMakerVariantInvocationsPerInstance': {
                'PredefinedMetricType': 'SageMakerVariantInvocationsPerInstance'
            },
            'CPUUtilization': {
                'PredefinedMetricType': 'SageMakerVariantCPUUtilization'
            },
            'ModelLatency': {
                'PredefinedMetricType': 'SageMakerVariantModelLatency'
            }
        }
        
        if metric_type not in metric_specifications:
            logger.error(f"Unsupported metric type: {metric_type}")
            return False
        
        policy_config = {
            'TargetValue': target_value,
            'PredefinedMetricSpecification': metric_specifications[metric_type],
            'ScaleOutCooldown': scale_out_cooldown,
            'ScaleInCooldown': scale_in_cooldown,
            'DisableScaleIn': disable_scale_in
        }
        
        try:
            response = self.autoscaling_client.put_scaling_policy(
                PolicyName=policy_name,
                ServiceNamespace=self.service_namespace,
                ResourceId=resource_id,
                ScalableDimension=self.scalable_dimension,
                PolicyType='TargetTrackingScaling',
                TargetTrackingScalingPolicyConfiguration=policy_config
            )
            
            logger.info(f"Target tracking policy created: {policy_name}")
            logger.info(f"Policy ARN: {response['PolicyARN']}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create target tracking policy: {str(e)}")
            return False
    
    def create_step_scaling_policy(self,
                                 endpoint_name: str,
                                 policy_name: str,
                                 scale_out_steps: List[Dict],
                                 scale_in_steps: List[Dict],
                                 adjustment_type: str = 'ChangeInCapacity',
                                 metric_name: str = 'SageMakerVariantInvocationsPerInstance',
                                 variant_name: str = 'AllTraffic',
                                 cooldown: int = 300) -> bool:
        """Create step scaling policy with custom scaling steps."""
        
        resource_id = f'endpoint/{endpoint_name}/variant/{variant_name}'
        
        logger.info(f"Creating step scaling policy: {policy_name}")
        
        # Combine scale out and scale in steps
        scaling_steps = []
        
        # Add scale out steps
        for step in scale_out_steps:
            scaling_steps.append({
                'MetricIntervalLowerBound': step.get('metric_interval_lower_bound'),
                'MetricIntervalUpperBound': step.get('metric_interval_upper_bound'),
                'ScalingAdjustment': step['scaling_adjustment']
            })
        
        # Add scale in steps
        for step in scale_in_steps:
            scaling_steps.append({
                'MetricIntervalLowerBound': step.get('metric_interval_lower_bound'),
                'MetricIntervalUpperBound': step.get('metric_interval_upper_bound'),
                'ScalingAdjustment': step['scaling_adjustment']
            })
        
        policy_config = {
            'AdjustmentType': adjustment_type,
            'StepAdjustments': scaling_steps,
            'Cooldown': cooldown,
            'MetricAggregationType': 'Average'
        }
        
        try:
            response = self.autoscaling_client.put_scaling_policy(
                PolicyName=policy_name,
                ServiceNamespace=self.service_namespace,
                ResourceId=resource_id,
                ScalableDimension=self.scalable_dimension,
                PolicyType='StepScaling',
                StepScalingPolicyConfiguration=policy_config
            )
            
            logger.info(f"Step scaling policy created: {policy_name}")
            logger.info(f"Policy ARN: {response['PolicyARN']}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create step scaling policy: {str(e)}")
            return False
    
    def create_scheduled_scaling(self,
                               endpoint_name: str,
                               schedule_name: str,
                               min_capacity: int,
                               max_capacity: int,
                               desired_capacity: int,
                               start_time: str,
                               end_time: Optional[str] = None,
                               recurrence: Optional[str] = None,
                               variant_name: str = 'AllTraffic') -> bool:
        """Create scheduled scaling action."""
        
        resource_id = f'endpoint/{endpoint_name}/variant/{variant_name}'
        
        logger.info(f"Creating scheduled scaling: {schedule_name}")
        
        scalable_target_action = {
            'MinCapacity': min_capacity,
            'MaxCapacity': max_capacity
        }
        
        # Add desired capacity if specified
        if desired_capacity:
            scalable_target_action['DesiredCapacity'] = desired_capacity
        
        scheduled_action_config = {
            'ScheduledActionName': schedule_name,
            'Schedule': recurrence if recurrence else f'at({start_time})',
            'ScalableTargetAction': scalable_target_action,
            'StartTime': datetime.fromisoformat(start_time.replace('Z', '+00:00'))
        }
        
        if end_time:
            scheduled_action_config['EndTime'] = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
        
        try:
            response = self.autoscaling_client.put_scheduled_action(
                ServiceNamespace=self.service_namespace,
                ResourceId=resource_id,
                ScalableDimension=self.scalable_dimension,
                **scheduled_action_config
            )
            
            logger.info(f"Scheduled scaling action created: {schedule_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create scheduled scaling: {str(e)}")
            return False
    
    def create_cloudwatch_alarms_for_scaling(self,
                                           endpoint_name: str,
                                           policies: List[Dict],
                                           sns_topic_arn: Optional[str] = None) -> List[str]:
        """Create CloudWatch alarms that trigger scaling policies."""
        
        alarm_names = []
        
        for policy in policies:
            alarm_name = f"{endpoint_name}-{policy['name']}-alarm"
            
            logger.info(f"Creating CloudWatch alarm: {alarm_name}")
            
            alarm_config = {
                'AlarmName': alarm_name,
                'ComparisonOperator': policy['comparison_operator'],
                'EvaluationPeriods': policy['evaluation_periods'],
                'MetricName': policy['metric_name'],
                'Namespace': policy['namespace'],
                'Period': policy['period'],
                'Statistic': policy['statistic'],
                'Threshold': policy['threshold'],
                'ActionsEnabled': True,
                'AlarmDescription': policy.get('description', f'Scaling alarm for {endpoint_name}'),
                'Dimensions': [
                    {
                        'Name': 'EndpointName',
                        'Value': endpoint_name
                    }
                ],
                'Unit': policy.get('unit', 'None')
            }
            
            # Add alarm actions
            alarm_actions = []
            if 'policy_arn' in policy:
                alarm_actions.append(policy['policy_arn'])
            if sns_topic_arn:
                alarm_actions.append(sns_topic_arn)
            
            if alarm_actions:
                alarm_config['AlarmActions'] = alarm_actions
            
            try:
                self.cloudwatch_client.put_metric_alarm(**alarm_config)
                alarm_names.append(alarm_name)
                logger.info(f"CloudWatch alarm created: {alarm_name}")
                
            except Exception as e:
                logger.error(f"Failed to create alarm {alarm_name}: {str(e)}")
        
        return alarm_names
    
    def setup_comprehensive_autoscaling(self,
                                      endpoint_name: str,
                                      config: Dict[str, Any],
                                      variant_name: str = 'AllTraffic') -> Dict[str, Any]:
        """Setup comprehensive auto-scaling based on configuration."""
        
        logger.info(f"Setting up comprehensive auto-scaling for endpoint: {endpoint_name}")
        
        results = {
            'endpoint_name': endpoint_name,
            'scalable_target': False,
            'policies': [],
            'scheduled_actions': [],
            'alarms': [],
            'errors': []
        }
        
        auto_scaling_config = config.get('auto_scaling', {})
        
        if not auto_scaling_config.get('enabled', False):
            logger.info("Auto-scaling is disabled in configuration")
            return results
        
        try:
            # Step 1: Register scalable target
            target_registered = self.register_scalable_target(
                endpoint_name=endpoint_name,
                variant_name=variant_name,
                min_capacity=auto_scaling_config.get('min_capacity', 1),
                max_capacity=auto_scaling_config.get('max_capacity', 10)
            )
            
            results['scalable_target'] = target_registered
            
            if not target_registered:
                results['errors'].append("Failed to register scalable target")
                return results
            
            # Step 2: Create primary scaling policy
            primary_policy = auto_scaling_config.get('primary_policy', {})
            if primary_policy:
                policy_created = self.create_target_tracking_policy(
                    endpoint_name=endpoint_name,
                    policy_name=f"{endpoint_name}-primary-scaling",
                    metric_type=primary_policy.get('metric_type', 'SageMakerVariantInvocationsPerInstance'),
                    target_value=primary_policy.get('target_value', 100.0),
                    variant_name=variant_name,
                    scale_out_cooldown=primary_policy.get('scale_out_cooldown', 60),
                    scale_in_cooldown=primary_policy.get('scale_in_cooldown', 300),
                    disable_scale_in=primary_policy.get('disable_scale_in', False)
                )\n                \n                if policy_created:\n                    results['policies'].append({\n                        'name': 'primary-scaling',\n                        'type': 'TargetTracking',\n                        'metric': primary_policy.get('metric_type'),\n                        'target': primary_policy.get('target_value')\n                    })\n            \n            # Step 3: Create secondary scaling policy\n            secondary_policy = auto_scaling_config.get('secondary_policy', {})\n            if secondary_policy.get('enabled', False):\n                policy_created = self.create_target_tracking_policy(\n                    endpoint_name=endpoint_name,\n                    policy_name=f\"{endpoint_name}-secondary-scaling\",\n                    metric_type=secondary_policy.get('metric_type', 'CPUUtilization'),\n                    target_value=secondary_policy.get('target_value', 70.0),\n                    variant_name=variant_name,\n                    scale_out_cooldown=secondary_policy.get('scale_out_cooldown', 180),\n                    scale_in_cooldown=secondary_policy.get('scale_in_cooldown', 300),\n                    disable_scale_in=secondary_policy.get('disable_scale_in', False)\n                )\n                \n                if policy_created:\n                    results['policies'].append({\n                        'name': 'secondary-scaling',\n                        'type': 'TargetTracking',\n                        'metric': secondary_policy.get('metric_type'),\n                        'target': secondary_policy.get('target_value')\n                    })\n            \n            # Step 4: Create custom latency policy\n            latency_policy = auto_scaling_config.get('custom_latency_policy', {})\n            if latency_policy.get('enabled', False):\n                policy_created = self.create_target_tracking_policy(\n                    endpoint_name=endpoint_name,\n                    policy_name=f\"{endpoint_name}-latency-scaling\",\n                    metric_type=latency_policy.get('metric_type', 'ModelLatency'),\n                    target_value=latency_policy.get('target_value', 2000.0),\n                    variant_name=variant_name,\n                    scale_out_cooldown=latency_policy.get('scale_out_cooldown', 60),\n                    scale_in_cooldown=latency_policy.get('scale_in_cooldown', 600),\n                    disable_scale_in=latency_policy.get('disable_scale_in', False)\n                )\n                \n                if policy_created:\n                    results['policies'].append({\n                        'name': 'latency-scaling',\n                        'type': 'TargetTracking',\n                        'metric': latency_policy.get('metric_type'),\n                        'target': latency_policy.get('target_value')\n                    })\n            \n            # Step 5: Create step scaling policy\n            step_policy = auto_scaling_config.get('step_scaling_policy', {})\n            if step_policy.get('enabled', False):\n                policy_created = self.create_step_scaling_policy(\n                    endpoint_name=endpoint_name,\n                    policy_name=f\"{endpoint_name}-step-scaling\",\n                    scale_out_steps=step_policy.get('scale_out_steps', []),\n                    scale_in_steps=step_policy.get('scale_in_steps', []),\n                    adjustment_type=step_policy.get('adjustment_type', 'ChangeInCapacity'),\n                    metric_name=step_policy.get('metric_name', 'SageMakerVariantInvocationsPerInstance'),\n                    variant_name=variant_name,\n                    cooldown=step_policy.get('cooldown', 300)\n                )\n                \n                if policy_created:\n                    results['policies'].append({\n                        'name': 'step-scaling',\n                        'type': 'StepScaling',\n                        'metric': step_policy.get('metric_name'),\n                        'steps': len(step_policy.get('scale_out_steps', [])) + len(step_policy.get('scale_in_steps', []))\n                    })\n            \n            # Step 6: Create scheduled scaling actions\n            scheduled_config = auto_scaling_config.get('advanced', {}).get('scheduled_scaling', {})\n            if scheduled_config.get('enabled', False):\n                schedules = scheduled_config.get('schedules', [])\n                \n                for schedule in schedules:\n                    action_created = self.create_scheduled_scaling(\n                        endpoint_name=endpoint_name,\n                        schedule_name=f\"{endpoint_name}-{schedule['name']}\",\n                        min_capacity=schedule.get('min_capacity', 1),\n                        max_capacity=schedule.get('max_capacity', 10),\n                        desired_capacity=schedule.get('desired_capacity'),\n                        start_time=schedule.get('start_time'),\n                        end_time=schedule.get('end_time'),\n                        recurrence=schedule.get('recurrence'),\n                        variant_name=variant_name\n                    )\n                    \n                    if action_created:\n                        results['scheduled_actions'].append({\n                            'name': schedule['name'],\n                            'min_capacity': schedule.get('min_capacity'),\n                            'max_capacity': schedule.get('max_capacity'),\n                            'desired_capacity': schedule.get('desired_capacity'),\n                            'recurrence': schedule.get('recurrence')\n                        })\n            \n            logger.info(\"Comprehensive auto-scaling setup completed successfully\")\n            \n        except Exception as e:\n            error_msg = f\"Failed to setup comprehensive auto-scaling: {str(e)}\"\n            logger.error(error_msg)\n            results['errors'].append(error_msg)\n        \n        return results\n    \n    def get_scaling_activities(self, endpoint_name: str, variant_name: str = 'AllTraffic') -> List[Dict]:\n        \"\"\"Get recent scaling activities for an endpoint.\"\"\"\n        \n        resource_id = f'endpoint/{endpoint_name}/variant/{variant_name}'\n        \n        try:\n            response = self.autoscaling_client.describe_scaling_activities(\n                ServiceNamespace=self.service_namespace,\n                ResourceId=resource_id,\n                ScalableDimension=self.scalable_dimension,\n                MaxResults=50\n            )\n            \n            activities = response.get('ScalingActivities', [])\n            \n            # Format activities for better readability\n            formatted_activities = []\n            for activity in activities:\n                formatted_activities.append({\n                    'activity_id': activity['ActivityId'],\n                    'description': activity['Description'],\n                    'cause': activity['Cause'],\n                    'start_time': activity['StartTime'],\n                    'end_time': activity.get('EndTime'),\n                    'status_code': activity['StatusCode'],\n                    'status_message': activity.get('StatusMessage', '')\n                })\n            \n            return formatted_activities\n            \n        except Exception as e:\n            logger.error(f\"Failed to get scaling activities: {str(e)}\")\n            return []\n    \n    def get_current_capacity(self, endpoint_name: str, variant_name: str = 'AllTraffic') -> Dict:\n        \"\"\"Get current capacity information for an endpoint.\"\"\"\n        \n        resource_id = f'endpoint/{endpoint_name}/variant/{variant_name}'\n        \n        try:\n            # Get scalable target info\n            response = self.autoscaling_client.describe_scalable_targets(\n                ServiceNamespace=self.service_namespace,\n                ResourceIds=[resource_id],\n                ScalableDimension=self.scalable_dimension\n            )\n            \n            if response['ScalableTargets']:\n                target = response['ScalableTargets'][0]\n                \n                # Get endpoint description for current instance count\n                endpoint_response = self.sagemaker_client.describe_endpoint(\n                    EndpointName=endpoint_name\n                )\n                \n                current_instances = 0\n                for config in endpoint_response.get('ProductionVariants', []):\n                    if config['VariantName'] == variant_name:\n                        current_instances = config.get('CurrentInstanceCount', 0)\n                        break\n                \n                return {\n                    'endpoint_name': endpoint_name,\n                    'variant_name': variant_name,\n                    'current_capacity': current_instances,\n                    'desired_capacity': current_instances,\n                    'min_capacity': target['MinCapacity'],\n                    'max_capacity': target['MaxCapacity'],\n                    'creation_time': target['CreationTime'],\n                    'last_modified': target.get('LastModifiedDate')\n                }\n            else:\n                return {'error': 'No scalable target found'}\n                \n        except Exception as e:\n            logger.error(f\"Failed to get current capacity: {str(e)}\")\n            return {'error': str(e)}\n    \n    def delete_scaling_policies(self, endpoint_name: str, variant_name: str = 'AllTraffic') -> bool:\n        \"\"\"Delete all scaling policies for an endpoint.\"\"\"\n        \n        resource_id = f'endpoint/{endpoint_name}/variant/{variant_name}'\n        \n        logger.info(f\"Deleting scaling policies for: {resource_id}\")\n        \n        try:\n            # Get all policies\n            response = self.autoscaling_client.describe_scaling_policies(\n                ServiceNamespace=self.service_namespace,\n                ResourceId=resource_id,\n                ScalableDimension=self.scalable_dimension\n            )\n            \n            policies = response.get('ScalingPolicies', [])\n            \n            for policy in policies:\n                policy_name = policy['PolicyName']\n                \n                try:\n                    self.autoscaling_client.delete_scaling_policy(\n                        PolicyName=policy_name,\n                        ServiceNamespace=self.service_namespace,\n                        ResourceId=resource_id,\n                        ScalableDimension=self.scalable_dimension\n                    )\n                    logger.info(f\"Deleted scaling policy: {policy_name}\")\n                    \n                except Exception as e:\n                    logger.error(f\"Failed to delete policy {policy_name}: {str(e)}\")\n            \n            # Deregister scalable target\n            self.autoscaling_client.deregister_scalable_target(\n                ServiceNamespace=self.service_namespace,\n                ResourceId=resource_id,\n                ScalableDimension=self.scalable_dimension\n            )\n            \n            logger.info(f\"Scaling configuration deleted for: {endpoint_name}\")\n            return True\n            \n        except Exception as e:\n            logger.error(f\"Failed to delete scaling policies: {str(e)}\")\n            return False\n\n\nif __name__ == \"__main__\":\n    # Example usage\n    manager = SageMakerAutoScalingManager()\n    \n    # Setup basic auto-scaling\n    config = {\n        'auto_scaling': {\n            'enabled': True,\n            'min_capacity': 1,\n            'max_capacity': 5,\n            'primary_policy': {\n                'metric_type': 'SageMakerVariantInvocationsPerInstance',\n                'target_value': 100.0\n            }\n        }\n    }\n    \n    results = manager.setup_comprehensive_autoscaling(\n        endpoint_name='test-endpoint',\n        config=config\n    )\n    \n    print(f\"Auto-scaling setup results: {results}\")"