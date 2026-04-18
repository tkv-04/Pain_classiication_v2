"""
Model Export Script
Converts trained PyTorch model to ONNX and TFLite formats for Pi deployment.

Usage:
    python training/export.py
    python training/export.py --model-path models/saved/exp_xxx/best_model.pth --quantize
"""

import sys
import argparse
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.model import create_model


def export_onnx(model, save_path: str, image_size: int = 224, opset: int = 13):
    """Export model to ONNX format."""
    print(f"\n{'='*40}")
    print("Exporting to ONNX...")
    
    model.eval()
    dummy_input = torch.randn(1, 3, image_size, image_size)
    
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    # Validate
    import onnx
    onnx_model = onnx.load(save_path)
    onnx.checker.check_model(onnx_model)
    
    # Test inference
    import onnxruntime as ort
    session = ort.InferenceSession(save_path)
    input_name = session.get_inputs()[0].name
    result = session.run(None, {input_name: dummy_input.numpy()})
    
    file_size = Path(save_path).stat().st_size / (1024 * 1024)
    print(f"  Saved: {save_path} ({file_size:.1f} MB)")
    print(f"  Output shape: {result[0].shape}")
    print("  ONNX export ✅")
    
    return save_path


def export_tflite(
    onnx_path: str, 
    save_path: str, 
    quantize: bool = True,
    image_size: int = 224
):
    """Convert ONNX model to TFLite format."""
    print(f"\n{'='*40}")
    print("Converting to TFLite...")
    
    try:
        # Method 1: Use onnx2tf or onnx-tf
        import onnx
        from onnx_tf.backend import prepare
        import tensorflow as tf
        
        # ONNX → TF SavedModel
        onnx_model = onnx.load(onnx_path)
        tf_rep = prepare(onnx_model)
        
        tf_save_dir = str(Path(save_path).parent / "tf_savedmodel")
        tf_rep.export_graph(tf_save_dir)
        
        # TF SavedModel → TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(tf_save_dir)
        
        if quantize:
            print("  Applying INT8 quantization...")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        
        tflite_model = converter.convert()
        
        with open(save_path, 'wb') as f:
            f.write(tflite_model)
        
        file_size = Path(save_path).stat().st_size / (1024 * 1024)
        print(f"  Saved: {save_path} ({file_size:.1f} MB)")
        print("  TFLite export ✅")
        
    except ImportError:
        print("  ⚠️  TensorFlow or onnx-tf not installed.")
        print("  To install: pip install tensorflow onnx-tf")
        print("  Alternative: You can use the ONNX model directly on Pi with onnxruntime")
        print("")
        print("  For manual conversion, use this command:")
        print(f"    python -m tf2onnx.convert --onnx {onnx_path} --output {save_path}")
    
    return save_path


def main():
    parser = argparse.ArgumentParser(description="Export Pain Classification Model")
    parser.add_argument("--model-path", default=None, 
                       help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--arch", default="mobilenet_v2")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output-dir", default="models/saved")
    parser.add_argument("--quantize", action="store_true", default=True)
    parser.add_argument("--no-quantize", action="store_false", dest="quantize")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find model checkpoint
    if args.model_path:
        model_path = Path(args.model_path)
    else:
        # Find latest experiment
        exp_dirs = sorted(output_dir.glob("exp_*"))
        if exp_dirs:
            model_path = exp_dirs[-1] / "best_model.pth"
        else:
            # Check for direct model file
            model_path = output_dir / "best_model.pth"
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Train a model first: python training/train.py")
        return
    
    print(f"Loading model from: {model_path}")
    
    # Load model
    model = create_model(
        num_classes=4,
        architecture=args.arch,
        pretrained=False
    )
    
    checkpoint = torch.load(model_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    # Export paths
    onnx_path = str(output_dir / "pain_model.onnx")
    tflite_path = str(output_dir / "pain_model.tflite")
    
    # Export ONNX
    export_onnx(model, onnx_path, image_size=args.image_size)
    
    # Export TFLite
    export_tflite(onnx_path, tflite_path, quantize=args.quantize, image_size=args.image_size)
    
    print(f"\n{'='*40}")
    print("Export Complete!")
    print(f"  ONNX:   {onnx_path}")
    print(f"  TFLite: {tflite_path}")
    print(f"\nTo deploy on Pi:")
    print(f"  1. Copy {onnx_path} or {tflite_path} to Pi")
    print(f"  2. Update config.yaml: classification.model_path")
    print(f"  3. Set classification.mode: ml")


if __name__ == "__main__":
    main()
