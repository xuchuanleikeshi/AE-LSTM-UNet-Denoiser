import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm

from train_AMP import TinyUNet


# [Keep all your existing class definitions: TinyUNet, DenoisingDataset, etc.]

def convert_to_onnx():
    """Convert the trained PyTorch model to ONNX format"""
    # Configuration (match your training setup)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = (256, 256)  # Must match your training size
    model_path = "Resdual_Unet/weights/tiny_unet_epoch50.pth"  # Your trained model
    onnx_path = "Resdual_Unet/weights/tiny_unet.onnx"

    # Load the trained model
    model = TinyUNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Create dummy input (batch_size=1, channels=3, H, W)
    dummy_input = torch.randn(1, 3, *input_size).to(device)

    # Export with dynamic batch size support
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=13,  # Recommended for modern models
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    print(f"✅ ONNX model saved to {onnx_path}")
    print("💡 You can now use this ONNX model with:")
    print("- ONNX Runtime")
    print("- TensorRT")
    print("- OpenVINO")
    print("- Other ONNX-compatible inference engines")


def verify_onnx_model():
    """Verify the exported ONNX model"""
    import onnx
    model = onnx.load("Resdual_Unet/weights/tiny_unet.onnx")
    onnx.checker.check_model(model)
    print("✅ ONNX model verification passed!")


if __name__ == "__main__":
    # First convert the model
    convert_to_onnx()

    # Then verify it
    verify_onnx_model()

    # Optional: You could add inference code here to test the ONNX model