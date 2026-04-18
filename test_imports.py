"""Quick test to verify all dependencies are properly installed."""

import sys
print(f"Python: {sys.version}")

try:
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
except ImportError as e:
    print(f"PyTorch: MISSING - {e}")

try:
    import mediapipe
    print(f"MediaPipe: {mediapipe.__version__}")
except ImportError as e:
    print(f"MediaPipe: MISSING - {e}")

try:
    import cv2
    print(f"OpenCV: {cv2.__version__}")
except ImportError as e:
    print(f"OpenCV: MISSING - {e}")

try:
    import flask
    print(f"Flask: {flask.__version__}")
except ImportError as e:
    print(f"Flask: MISSING - {e}")

try:
    import sklearn
    print(f"scikit-learn: {sklearn.__version__}")
except ImportError as e:
    print(f"scikit-learn: MISSING - {e}")

try:
    import onnxruntime
    print(f"ONNX Runtime: {onnxruntime.__version__}")
except ImportError as e:
    print(f"ONNX Runtime: MISSING - {e}")

try:
    import torchvision
    print(f"torchvision: {torchvision.__version__}")
except ImportError as e:
    print(f"torchvision: MISSING - {e}")

print("\n--- Model Test ---")
try:
    from src.model import create_model
    model = create_model(num_classes=4, architecture="mobilenet_v2", pretrained=True)
    dummy = torch.randn(1, 3, 224, 224)
    output = model(dummy)
    print(f"Model test: PASS (output shape: {output.shape})")
except Exception as e:
    print(f"Model test: FAIL - {e}")

print("\nAll checks complete!")
