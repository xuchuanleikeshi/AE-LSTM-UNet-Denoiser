import torch

# from Resdual_Unet.CGD_net_train_light import CGNet
from Resdual_Unet.CGD_net_train_loss import CGNet
# from Resdual_Unet.CascadedGaze_Net_train_plus import CGNet
# from Resdual_Unet.CGD_net_train import CGNet
from Resdual_Unet.train_Unet_small import TinyUNet
from PIL import Image
import os

from Resdual_Unet.train_attention_without_data_process import EnhancedUNetWithAttention


def export_to_onnx(weights_path=  "weights/cgnet_epoch45.pth",
                   onnx_path="cgdnet_net_loss45.onnx",
                   sample_img_path=None):

    """
    动态分辨率ONNX导出
    Args:
        weights_path: 模型权重路径
        onnx_path: 输出的ONNX文件路径
        sample_img_path: 可选示例图片路径（用于验证）
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 加载模型
    model = CGNet().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    # 2. 准备动态输入（任意分辨率）
    dummy_input = torch.randn(1, 3, 256, 256).to(device)  # 基础尺寸，实际可接受任意尺寸

    # 3. 导出ONNX（完全动态H/W）
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=13,  # 推荐使用较新版本
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {
                0: "batch_size",
                2: "height",
                3: "width"
            },
            "output": {
                0: "batch_size",
                2: "height",
                3: "width"
            }
        }
    )

    # 4. 验证分辨率一致性（如果提供了示例图片）
    if sample_img_path and os.path.exists(sample_img_path):
        try:
            with Image.open(sample_img_path) as img:
                h, w = img.size[1], img.size[0]  # PIL的size是(width, height)
                test_input = torch.randn(1, 3, h, w).to(device)
                with torch.no_grad():
                    test_output = model(test_input)
                assert test_output.shape[2:] == test_input.shape[2:], "输入输出尺寸不匹配"
                print(f"✓ 验证通过：输入{h}x{w} → 输出{test_output.shape[2]}x{test_output.shape[3]}")
        except Exception as e:
            print(f"⚠ 验证失败: {str(e)}")

    print(f"模型已导出至: {onnx_path}")
    print("注意：导出的ONNX模型支持任意输入分辨率，输出将自动匹配输入尺寸")


if __name__ == "__main__":
    export_to_onnx(
        weights_path=  "weights/cgnet_epoch45.pth",
        onnx_path="cgdnet_net_loss45.onnx",
        sample_img_path=r"D:\Project\Test\Denoise\dataset\noisy\00001.png"  # 可选：用于验证的图片路径
    )

