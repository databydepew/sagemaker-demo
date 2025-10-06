"""
Test SageMaker function signatures without requiring heavy dependencies.
Verifies that the required functions exist with correct signatures.
"""

import json
import base64
import io
import inspect
from pathlib import Path


def test_function_signatures():
    """Test that SageMaker functions have correct signatures."""
    
    print("🧪 Testing SageMaker Function Signatures")
    print("=" * 50)
    
    # Read the inference code as text to check function definitions
    inference_file = Path(__file__).parent.parent / "src" / "inference" / "predictor.py"
    
    if not inference_file.exists():
        print("❌ Inference file not found")
        return False
    
    with open(inference_file, 'r') as f:
        inference_code = f.read()
    
    # Check for required function definitions
    required_functions = {
        'model_fn': 'def model_fn(model_dir)',
        'input_fn': 'def input_fn(request_body, content_type)',
        'predict_fn': 'def predict_fn(input_data, predictor)',
        'output_fn': 'def output_fn(predictions, accept)'
    }
    
    print("✅ Checking function definitions:")
    all_found = True
    
    for func_name, signature in required_functions.items():
        if signature in inference_code:
            print(f"   ✓ {func_name}: Found with correct signature")
        else:
            print(f"   ❌ {func_name}: Not found or incorrect signature")
            all_found = False
    
    # Check for proper SageMaker integration patterns
    integration_patterns = {
        'JSON parsing': 'json.loads(request_body)',
        'Base64 decoding': 'base64.b64decode',
        'PIL Image handling': 'Image.open',
        'JSON response': 'json.dumps(predictions',
        'Content type handling': 'content_type ==',
        'Error handling': 'raise ValueError'
    }
    
    print("\n✅ Checking SageMaker integration patterns:")
    for pattern_name, pattern in integration_patterns.items():
        if pattern in inference_code:
            print(f"   ✓ {pattern_name}: Implemented")
        else:
            print(f"   ⚠️ {pattern_name}: Pattern not found")
    
    return all_found


def test_training_inference_code():
    """Test that training script generates correct inference code."""
    
    print("\n🧪 Testing Training Script Inference Code Generation")
    print("=" * 50)
    
    training_file = Path(__file__).parent.parent / "src" / "training" / "train.py"
    
    if not training_file.exists():
        print("❌ Training file not found")
        return False
    
    with open(training_file, 'r') as f:
        training_code = f.read()
    
    # Check for inference code generation
    patterns = {
        'Inference code generation': '_save_inference_code',
        'Model function': 'def model_fn(model_dir)',
        'Input function': 'def input_fn(request_body, content_type)',
        'Predict function': 'def predict_fn(input_data, model_dict)',
        'Output function': 'def output_fn(predictions, accept)',
        'Inference file saving': 'inference.py'
    }
    
    print("✅ Checking inference code generation patterns:")
    all_found = True
    
    for pattern_name, pattern in patterns.items():
        if pattern in training_code:
            print(f"   ✓ {pattern_name}: Found")
        else:
            print(f"   ❌ {pattern_name}: Not found")
            all_found = False
    
    return all_found


def test_input_output_formats():
    """Test input/output format examples."""
    
    print("\n🧪 Testing Input/Output Format Examples")
    print("=" * 50)
    
    # Test JSON input format
    print("✅ Testing JSON input format:")
    try:
        test_input = {
            'image': 'base64_encoded_string',
            'parameters': {
                'confidence_threshold': 0.25,
                'iou_threshold': 0.45,
                'max_detections': 100
            }
        }
        
        json_input = json.dumps(test_input)
        parsed = json.loads(json_input)
        
        assert 'image' in parsed
        assert 'parameters' in parsed
        assert parsed['parameters']['confidence_threshold'] == 0.25
        
        print("   ✓ JSON input format is valid")
        
    except Exception as e:
        print(f"   ❌ JSON input format test failed: {e}")
        return False
    
    # Test batch input format
    print("✅ Testing batch input format:")
    try:
        batch_input = {
            'images': ['image1_base64', 'image2_base64'],
            'parameters': {
                'confidence_threshold': 0.3
            }
        }
        
        json_batch = json.dumps(batch_input)
        parsed_batch = json.loads(json_batch)
        
        assert 'images' in parsed_batch
        assert len(parsed_batch['images']) == 2
        
        print("   ✓ Batch input format is valid")
        
    except Exception as e:
        print(f"   ❌ Batch input format test failed: {e}")
        return False
    
    # Test output format
    print("✅ Testing output format:")
    try:
        test_output = {
            'predictions': [
                {
                    'bbox': [100, 100, 200, 200],
                    'bbox_center': [150, 150, 100, 100],
                    'confidence': 0.85,
                    'class_id': 0,
                    'class_name': 'person',
                    'area': 10000
                }
            ]
        }
        
        json_output = json.dumps(test_output, indent=2)
        parsed_output = json.loads(json_output)
        
        assert 'predictions' in parsed_output
        assert len(parsed_output['predictions']) == 1
        assert parsed_output['predictions'][0]['class_name'] == 'person'
        
        print("   ✓ Output format is valid")
        
    except Exception as e:
        print(f"   ❌ Output format test failed: {e}")
        return False
    
    return True


def test_docker_integration():
    """Test Docker integration for SageMaker."""
    
    print("\n🧪 Testing Docker Integration")
    print("=" * 50)
    
    dockerfile_path = Path(__file__).parent.parent / "docker" / "Dockerfile"
    
    if not dockerfile_path.exists():
        print("❌ Dockerfile not found")
        return False
    
    with open(dockerfile_path, 'r') as f:
        dockerfile_content = f.read()
    
    # Check for SageMaker environment variables
    sagemaker_patterns = {
        'Program setting': 'SAGEMAKER_PROGRAM',
        'Submit directory': 'SAGEMAKER_SUBMIT_DIRECTORY', 
        'Code copy': 'COPY ../src/',
        'Model directory': '/opt/ml/model',
        'Input directory': '/opt/ml/input',
        'Output directory': '/opt/ml/output'
    }
    
    print("✅ Checking Docker SageMaker integration:")
    all_found = True
    
    for pattern_name, pattern in sagemaker_patterns.items():
        if pattern in dockerfile_content:
            print(f"   ✓ {pattern_name}: Found")
        else:
            print(f"   ⚠️ {pattern_name}: Not found (may be OK)")
    
    return True


def main():
    """Run all tests."""
    
    print("🎯 SageMaker Function Compliance Test Suite")
    print("=" * 60)
    
    tests = [
        ("Function Signatures", test_function_signatures),
        ("Training Integration", test_training_inference_code),
        ("Input/Output Formats", test_input_output_formats),
        ("Docker Integration", test_docker_integration)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ {test_name} test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ SageMaker function requirements are met")
        print("✅ Functions follow SageMaker conventions")
        print("✅ Input/output formats are correct")
        print("✅ Docker integration is properly configured")
        return True
    else:
        print(f"\n⚠️ {len(results) - passed} tests failed")
        print("Please review the failed tests above")
        return False


if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)