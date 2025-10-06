# SageMaker Auto-Scaling Guide

This guide explains how to configure and manage auto-scaling for your SageMaker object detection endpoints.

## 📋 Overview

Auto-scaling automatically adjusts the number of instances running your endpoint based on real-time metrics, ensuring optimal performance and cost efficiency.

### 🎯 Benefits
- **Cost Optimization**: Scale down during low traffic periods
- **Performance**: Scale up during high demand to maintain low latency
- **Availability**: Automatically handle traffic spikes
- **Hands-free Operation**: No manual intervention required

## 🏗️ Auto-Scaling Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│                 │    │                 │    │                 │
│  📊 METRICS     │───▶│  🎛️ POLICIES    │───▶│  🚀 ACTIONS     │
│                 │    │                 │    │                 │
│ • Invocations   │    │ • Target Track  │    │ • Scale Out     │
│ • CPU Usage     │    │ • Step Scaling  │    │ • Scale In      │
│ • Latency       │    │ • Scheduled     │    │ • Maintain      │
│ • Custom        │    │ • Predictive    │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│                 │    │                 │    │                 │
│  📈 CLOUDWATCH  │    │  ⚡ COOLDOWNS   │    │  📊 MONITORING  │
│                 │    │                 │    │                 │
│ • Data Points   │    │ • Scale Out: 60s│    │ • Activity Logs │
│ • Alarms        │    │ • Scale In: 300s│    │ • Capacity Info │
│ • Thresholds    │    │ • Protection    │    │ • Recommendations│
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Quick Start

### 1. Simple Auto-Scaling Setup

```bash
# Create basic auto-scaling policy
python scripts/manage_autoscaling.py \
  --endpoint-name object-detection-endpoint \
  simple \
  --min-capacity 1 \
  --max-capacity 10 \
  --target-invocations 100
```

### 2. Comprehensive Auto-Scaling Setup

```bash
# Setup all configured policies from deployment_config.yaml
python scripts/manage_autoscaling.py \
  --endpoint-name object-detection-endpoint \
  setup
```

### 3. Check Auto-Scaling Status

```bash
# View current scaling status
python scripts/manage_autoscaling.py \
  --endpoint-name object-detection-endpoint \
  status
```

## ⚙️ Configuration Options

### Basic Configuration (`config/deployment_config.yaml`)

```yaml
endpoint:
  auto_scaling:
    enabled: true
    min_capacity: 1
    max_capacity: 10
    
    # Primary scaling policy
    primary_policy:
      metric_type: "SageMakerVariantInvocationsPerInstance"
      target_value: 100.0  # invocations per minute
      scale_out_cooldown: 60   # seconds
      scale_in_cooldown: 300   # seconds
```

### Advanced Multi-Policy Configuration

```yaml
endpoint:
  auto_scaling:
    enabled: true
    min_capacity: 1
    max_capacity: 20
    
    # Primary: Invocation-based scaling
    primary_policy:
      policy_type: "TargetTrackingScaling"
      metric_type: "SageMakerVariantInvocationsPerInstance"
      target_value: 100.0
      scale_out_cooldown: 60
      scale_in_cooldown: 300
    
    # Secondary: CPU-based scaling
    secondary_policy:
      enabled: true
      metric_type: "CPUUtilization"
      target_value: 70.0
      scale_out_cooldown: 180
      scale_in_cooldown: 300
    
    # Latency protection
    custom_latency_policy:
      enabled: true
      metric_type: "ModelLatency"
      target_value: 2000.0  # 2 second maximum
      scale_out_cooldown: 60
      scale_in_cooldown: 600
```

### Step Scaling for Burst Traffic

```yaml
endpoint:
  auto_scaling:
    step_scaling_policy:
      enabled: true
      policy_type: "StepScaling"
      metric_name: "SageMakerVariantInvocationsPerInstance"
      
      # Aggressive scale-out for traffic bursts
      scale_out_steps:
        - metric_interval_lower_bound: 0
          metric_interval_upper_bound: 50
          scaling_adjustment: 1      # +1 instance
        - metric_interval_lower_bound: 50
          metric_interval_upper_bound: 100
          scaling_adjustment: 2      # +2 instances
        - metric_interval_lower_bound: 100
          scaling_adjustment: 3      # +3 instances
      
      # Conservative scale-in
      scale_in_steps:
        - metric_interval_upper_bound: 0
          metric_interval_lower_bound: -25
          scaling_adjustment: -1     # -1 instance
```

### Scheduled Scaling

```yaml
endpoint:
  auto_scaling:
    advanced:
      scheduled_scaling:
        enabled: true
        schedules:
          - name: "business_hours_scale_out"
            min_capacity: 3
            max_capacity: 15
            desired_capacity: 5
            start_time: "2024-01-01T08:00:00Z"
            recurrence: "0 8 * * MON-FRI"  # 8 AM weekdays
          
          - name: "night_scale_in"
            min_capacity: 1
            max_capacity: 3
            desired_capacity: 1
            start_time: "2024-01-01T22:00:00Z"
            recurrence: "0 22 * * *"       # 10 PM daily
```

## 📊 Scaling Metrics

### 1. Invocations Per Instance
- **Best for**: Traffic-based scaling
- **Target Range**: 50-200 invocations/minute
- **Use Case**: General-purpose scaling

```bash
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint \
  advanced \
  --metric-type SageMakerVariantInvocationsPerInstance \
  --target-value 150
```

### 2. CPU Utilization  
- **Best for**: Compute-intensive workloads
- **Target Range**: 60-80%
- **Use Case**: CPU-bound inference

```bash
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint \
  advanced \
  --metric-type CPUUtilization \
  --target-value 75
```

### 3. Model Latency
- **Best for**: Latency-sensitive applications
- **Target Range**: 500-3000ms
- **Use Case**: Real-time applications

```bash
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint \
  advanced \
  --metric-type ModelLatency \
  --target-value 1500
```

## 🕒 Scaling Policies Types

### 1. Target Tracking Scaling
**Best for**: Most use cases, maintains target metric value

```python
# Automatically maintains 100 invocations per instance
{
    'policy_type': 'TargetTrackingScaling',
    'metric_type': 'SageMakerVariantInvocationsPerInstance',
    'target_value': 100.0,
    'scale_out_cooldown': 60,
    'scale_in_cooldown': 300
}
```

### 2. Step Scaling  
**Best for**: Predictable traffic patterns with specific thresholds

```python
# Scale by different amounts based on metric breach size
{
    'policy_type': 'StepScaling',
    'scale_out_steps': [
        {'metric_interval_lower_bound': 0, 'scaling_adjustment': 1},
        {'metric_interval_lower_bound': 50, 'scaling_adjustment': 3}
    ]
}
```

### 3. Scheduled Scaling
**Best for**: Predictable time-based patterns

```python
# Scale up during business hours
{
    'schedule_name': 'business-hours',
    'min_capacity': 5,
    'max_capacity': 20,
    'recurrence': '0 8 * * MON-FRI'
}
```

## 🎛️ Advanced Configuration

### Multiple Policy Strategy

```yaml
# Use multiple policies for robust scaling
endpoint:
  auto_scaling:
    # Fast response to traffic
    primary_policy:
      metric_type: "SageMakerVariantInvocationsPerInstance"
      target_value: 80.0
      scale_out_cooldown: 30  # Fast scale out
      scale_in_cooldown: 300  # Conservative scale in
    
    # CPU protection
    secondary_policy:
      enabled: true
      metric_type: "CPUUtilization"
      target_value: 70.0
      scale_out_cooldown: 120
    
    # Latency protection
    custom_latency_policy:
      enabled: true
      metric_type: "ModelLatency"
      target_value: 2000.0
      scale_out_cooldown: 60
      disable_scale_in: true  # Only scale out on latency
```

### Cooldown Optimization

```yaml
# Optimize cooldowns for your traffic patterns
advanced:
  # Fast traffic spikes
  fast_response:
    scale_out_cooldown: 30   # Quick response
    scale_in_cooldown: 600   # Avoid thrashing
  
  # Gradual traffic changes  
  stable_traffic:
    scale_out_cooldown: 180  # Confirm trend
    scale_in_cooldown: 300   # Standard
  
  # Cost-optimized
  cost_optimized:
    scale_out_cooldown: 300  # Conservative scale out
    scale_in_cooldown: 120   # Aggressive scale in
```

## 📈 Monitoring & Observability

### 1. View Scaling Activities

```bash
# Get detailed scaling status
python scripts/manage_autoscaling.py \
  --endpoint-name object-detection-endpoint \
  status
```

**Output:**
```
Current Capacity: 3
Min Capacity: 1
Max Capacity: 10

Recent Scaling Activities (5):
• 2024-01-15T10:30:00Z: Successfully set desired capacity to 3
  Status: Successful
• 2024-01-15T09:15:00Z: Successfully set desired capacity to 2  
  Status: Successful
```

### 2. Generate Comprehensive Report

```bash
# Generate detailed scaling report
python scripts/manage_autoscaling.py \
  --endpoint-name object-detection-endpoint \
  report \
  --output-file scaling_report.json
```

**Report includes:**
- Current capacity and utilization
- Recent scaling activities
- Policy effectiveness analysis  
- Cost and performance recommendations

### 3. CloudWatch Dashboards

Auto-scaling creates CloudWatch dashboards showing:
- Instance count over time
- Scaling trigger metrics
- Scaling activities timeline
- Cost impact analysis

## 🛠️ Management Commands

### Setup Commands

```bash
# Comprehensive setup from config
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint setup

# Simple policy (quick start)
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint simple \
  --min-capacity 2 --max-capacity 15 --target-invocations 120

# Advanced policy with custom settings
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint advanced \
  --policy-type target_tracking \
  --metric-type ModelLatency \
  --target-value 1800 \
  --scale-out-cooldown 45 \
  --scale-in-cooldown 400
```

### Scheduled Scaling Commands

```bash
# Business hours scaling
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint schedule \
  --schedule-name business-hours \
  --min-capacity 5 --max-capacity 20 \
  --desired-capacity 8 \
  --start-time "2024-01-01T08:00:00Z" \
  --recurrence "0 8 * * MON-FRI"

# Weekend scaling
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint schedule \
  --schedule-name weekend-scale-down \
  --min-capacity 1 --max-capacity 5 \
  --desired-capacity 2 \
  --start-time "2024-01-01T18:00:00Z" \
  --recurrence "0 18 * * FRI"
```

### Monitoring Commands

```bash
# Check status
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint status

# Generate report
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint report

# Delete all policies
python scripts/manage_autoscaling.py \
  --endpoint-name my-endpoint delete
```

## 💡 Best Practices

### 1. Scaling Strategy Selection

| Use Case | Recommended Strategy |
|----------|---------------------|
| **Web Applications** | Target Tracking (Invocations) + CPU backup |
| **Batch Processing** | Scheduled + Step Scaling |
| **Real-time APIs** | Target Tracking (Latency) + Invocations |
| **Cost-Sensitive** | Conservative targets + Longer cooldowns |
| **High Availability** | Multiple policies + Aggressive scale-out |

### 2. Metric Target Guidelines

| Metric | Conservative | Balanced | Aggressive |
|--------|-------------|----------|------------|
| **Invocations/Instance** | 60 | 100 | 150 |
| **CPU Utilization** | 60% | 70% | 80% |
| **Model Latency** | 1000ms | 2000ms | 3000ms |

### 3. Cooldown Optimization

```yaml
# Production-ready cooldown settings
cooldown_strategies:
  # High-traffic, predictable patterns
  high_traffic:
    scale_out_cooldown: 60
    scale_in_cooldown: 300
  
  # Variable traffic, cost-sensitive
  variable_traffic:
    scale_out_cooldown: 120
    scale_in_cooldown: 180
  
  # Latency-critical applications
  latency_critical:
    scale_out_cooldown: 30
    scale_in_cooldown: 600
```

### 4. Multi-Region Considerations

```yaml
# Configure for multi-region deployments
multi_region:
  availability_zones:
    enabled: true
    preferred_zones: ["us-east-1a", "us-east-1b", "us-east-1c"]
    balance_across_zones: true
  
  # Region-specific scaling
  region_specific:
    us_east_1:
      max_capacity: 20
      business_hours_capacity: 10
    us_west_2:
      max_capacity: 10
      business_hours_capacity: 5
```

## 🚨 Troubleshooting

### Common Issues

1. **Scaling Not Triggered**
   ```bash
   # Check if endpoint exists and policies are registered
   python scripts/manage_autoscaling.py --endpoint-name my-endpoint status
   
   # Verify CloudWatch metrics are being published
   aws cloudwatch get-metric-statistics \
     --namespace AWS/SageMaker/Endpoints \
     --metric-name Invocations \
     --dimensions Name=EndpointName,Value=my-endpoint
   ```

2. **Excessive Scaling**
   ```yaml
   # Increase cooldowns to reduce thrashing
   primary_policy:
     scale_out_cooldown: 300  # Increase from 60
     scale_in_cooldown: 600   # Increase from 300
   ```

3. **Slow Scale Response**
   ```yaml
   # Reduce cooldowns for faster response
   primary_policy:
     scale_out_cooldown: 30   # Decrease from 60
     target_value: 80         # Lower threshold
   ```

4. **Cost Control**
   ```yaml
   # Aggressive scale-in for cost optimization
   primary_policy:
     scale_in_cooldown: 120   # Faster scale-down
     disable_scale_in: false  # Allow scale-in
   
   # Set reasonable maximum capacity
   max_capacity: 5            # Limit maximum instances
   ```

### Monitoring and Alerts

```bash
# Set up CloudWatch alarms for scaling issues
aws cloudwatch put-metric-alarm \
  --alarm-name "AutoScaling-High-Capacity" \
  --alarm-description "Alert when capacity is near maximum" \
  --metric-name DesiredCount \
  --namespace AWS/ApplicationAutoScaling \
  --statistic Average \
  --period 300 \
  --threshold 8 \
  --comparison-operator GreaterThanThreshold
```

## 📊 Performance Optimization

### Cost vs Performance Matrix

| Configuration | Cost | Performance | Use Case |
|---------------|------|-------------|----------|
| **Min: 1, Max: 3, Target: 60** | 💚 Low | 🟡 Medium | Development |
| **Min: 2, Max: 10, Target: 100** | 🟡 Medium | 💚 High | Production |
| **Min: 5, Max: 20, Target: 80** | 🔴 High | 🟢 Excellent | Critical Apps |

### Scaling Effectiveness Metrics

Monitor these metrics to optimize your configuration:
- **Scale-out latency**: Time to provision new instances
- **Scale-in accuracy**: Avoiding premature scale-down
- **Cost efficiency**: Cost per successful inference
- **Availability**: Percentage of time meeting SLA

This comprehensive auto-scaling setup ensures your object detection endpoint automatically adapts to changing traffic patterns while optimizing both performance and cost.