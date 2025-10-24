import os
import torch
from PIL import Image
from torchvision import transforms
from skimage.metrics import peak_signal_noise_ratio as psnr

from Resdual_Unet.CGD_net_train_loss import CGNet
# from Resdual_Unet.CGD_net_train_light import CGNet
# from Resdual_Unet.CGD_net_train_loss import CGNet
# from Resdual_Unet.CGD_net_train import CGNet
# from Resdual_Unet.CGD_net_train_Resdual import TinyUNet
# from Resdual_Unet.CGD_net_train_plus import CGNet
# from Resdual_Unet.CascadedGaze_Net_train_plus import CGNet
# from Resdual_Unet.train_Unet_small import TinyUNet
# from Resdual_Unet.train_attention import EnhancedUNetWithAttention


from Resdual_Unet.train_attention_without_data_process import EnhancedUNetWithAttention


# --- 数据预处理 --- #
def load_image(image_path, transform=None):
    image = Image.open(image_path).convert("RGB")
    if transform:
        return transform(image).unsqueeze(0)  # 增加 batch 维度
    return image


# --- 计算 PSNR --- #
def calculate_psnr(img1, img2):
    if img1.device != img2.device:
        img2 = img2.to(img1.device)

    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


# --- 推理函数 --- #
def inference(model, image_path, transform=None, device="cuda"):
    model.eval()
    with torch.no_grad():
        noisy = load_image(image_path, transform).to(device)
        denoised = model(noisy)
        return denoised.squeeze().cpu()


# --- 主函数 --- #
def run_inference():
    model_path = "weights/cgnet_epoch37.pth"
    noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    clean_dir = r"D:\Project\Test\Denoise\dataset\clean"
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 数据预处理：不再 resize，保持原始分辨率
    transform = transforms.ToTensor()

    model = CGNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    noisy_files = sorted([f for f in os.listdir(noisy_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    clean_files = sorted([f for f in os.listdir(clean_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    assert len(noisy_files) == len(clean_files), "噪声图像与干净图像数量不一致！"

    total_psnr = 0.0
    num_images = len(noisy_files)

    for noisy_name, clean_name in zip(noisy_files, clean_files):
        noisy_path = os.path.join(noisy_dir, noisy_name)
        clean_path = os.path.join(clean_dir, clean_name)
        output_path = os.path.join(output_dir, noisy_name)

        denoised_tensor = inference(model, noisy_path, transform=transform, device=device)

        denoised_image = transforms.ToPILImage()(denoised_tensor)
        denoised_image.save(output_path)

        clean_image = load_image(clean_path, transform).to(device)
        psnr_val = calculate_psnr(denoised_tensor, clean_image.squeeze(0))
        total_psnr += psnr_val

        print(f"✓ {noisy_name} — PSNR: {psnr_val:.2f} dB")

    avg_psnr = total_psnr / num_images
    print(f"\n--- 推理完成 ---")
    print(f"平均 PSNR: {avg_psnr:.2f} dB")


if __name__ == "__main__":
    run_inference()
