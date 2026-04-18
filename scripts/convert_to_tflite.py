"""
PyTorch -> TFLite Conversion
Converts trained MobileNetV2 pain classifier to TFLite for Raspberry Pi.

Creates a TF Keras MobileNetV2 with matching architecture and transfers
the trained classifier head weights from PyTorch.

Usage:
    python scripts/convert_to_tflite.py
"""

import os
import sys
import numpy as np

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch

# TF installed to short path to avoid Windows long path issues
sys.path.insert(0, r"C:\pylibs")
import tensorflow as tf

sys.path.insert(0, os.getcwd())
from src.model import create_model


def convert_to_tflite(
    pytorch_checkpoint: str = "models/saved/exp_20260412_003330/best_model.pth",
    output_path: str = "models/saved/pain_model.tflite",
    quantize: bool = True,
    num_classes: int = 4,
    image_size: int = 224,
):
    """Convert PyTorch MobileNetV2 -> TFLite with weight transfer."""
    
    print("=" * 50)
    print("PyTorch -> TFLite Conversion")
    print("=" * 50)
    
    # === Step 1: Load PyTorch model ===
    print("\n[1/4] Loading PyTorch model...")
    pt_model = create_model(num_classes=num_classes, architecture="mobilenet_v2", pretrained=False)
    
    checkpoint = torch.load(pytorch_checkpoint, map_location="cpu", weights_only=False)
    if "model_state_dict" in checkpoint:
        pt_model.load_state_dict(checkpoint["model_state_dict"])
    else:
        pt_model.load_state_dict(checkpoint)
    pt_model.eval()
    
    # Print classifier structure
    pt_state = pt_model.state_dict()
    print("  Classifier layers:")
    for k, v in pt_state.items():
        if 'classifier' in k:
            print(f"    {k}: {v.shape}")
    
    # === Step 2: Build matching TF Keras model ===
    print("\n[2/4] Building TF Keras model...")
    
    # PyTorch classifier structure (from model.py):
    #   classifier.0: Dropout(0.3)
    #   classifier.1: Linear(1280, 512)  -> weight (512, 1280), bias (512)
    #   classifier.2: ReLU
    #   classifier.3: BatchNorm1d(512)   -> weight/bias/running_mean/running_var (512)
    #   classifier.4: Dropout(0.15)
    #   classifier.5: Linear(512, 4)     -> weight (4, 512), bias (4)
    
    tf_base = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf_base(inputs, training=False)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(512, activation='relu', name='fc1')(x)
    x = tf.keras.layers.BatchNormalization(name='bn1')(x)
    x = tf.keras.layers.Dropout(0.15)(x)
    outputs = tf.keras.layers.Dense(num_classes, name='fc2')(x)
    
    tf_model = tf.keras.Model(inputs, outputs)
    print(f"  TF model params: {tf_model.count_params():,}")
    
    # === Step 3: Transfer classifier weights ===
    print("\n[3/4] Transferring classifier weights...")
    
    fc1 = tf_model.get_layer('fc1')
    bn1 = tf_model.get_layer('bn1')
    fc2 = tf_model.get_layer('fc2')
    
    # FC1: Linear(1280 -> 512)
    fc1_w = pt_state['classifier.1.weight']  # (512, 1280)
    fc1_b = pt_state['classifier.1.bias']    # (512,)
    fc1.set_weights([fc1_w.numpy().T, fc1_b.numpy()])  # TF wants (in, out)
    print(f"  [OK] FC1: {fc1_w.shape} transferred")
    
    # BatchNorm(512)
    bn_gamma = pt_state['classifier.3.weight']       # (512,)
    bn_beta = pt_state['classifier.3.bias']          # (512,)
    bn_mean = pt_state['classifier.3.running_mean']  # (512,)
    bn_var = pt_state['classifier.3.running_var']    # (512,)
    bn1.set_weights([
        bn_gamma.numpy(),
        bn_beta.numpy(),
        bn_mean.numpy(),
        bn_var.numpy()
    ])
    print(f"  [OK] BN:  gamma/beta/mean/var ({bn_gamma.shape[0]}) transferred")
    
    # FC2: Linear(512 -> 4)
    fc2_w = pt_state['classifier.5.weight']  # (4, 512)
    fc2_b = pt_state['classifier.5.bias']    # (4,)
    fc2.set_weights([fc2_w.numpy().T, fc2_b.numpy()])
    print(f"  [OK] FC2: {fc2_w.shape} transferred")
    
    # Quick sanity check on the classifier head
    test_features = np.random.randn(1, 1280).astype(np.float32)
    
    # TF classifier head forward
    tf_fc1_out = fc1(test_features)
    print(f"\n  Sanity check - FC1 out range: [{float(tf.reduce_min(tf_fc1_out)):.3f}, {float(tf.reduce_max(tf_fc1_out)):.3f}]")
    
    # === Step 4: Convert to TFLite ===
    print("\n[4/4] Converting to TFLite...")
    
    converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
    
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        print("  Applied float16 quantization")
    
    tflite_model = converter.convert()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / (1024 * 1024)
    
    # Verify TFLite model
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Test inference
    test_input = np.random.randn(*input_details[0]['shape']).astype(np.float32)
    interpreter.set_tensor(input_details[0]['index'], test_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    
    print(f"\n{'='*50}")
    print(f"[OK] TFLite model saved!")
    print(f"  Path:   {output_path}")
    print(f"  Size:   {size_mb:.2f} MB")
    print(f"  Input:  {input_details[0]['shape']} ({input_details[0]['dtype']})")
    print(f"  Output: {output_details[0]['shape']} ({output_details[0]['dtype']})")
    print(f"  Test prediction: class {np.argmax(output)}")
    print(f"  Probabilities:   {output[0]}")
    print(f"{'='*50}")
    
    return output_path


if __name__ == "__main__":
    convert_to_tflite()
