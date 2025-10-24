import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm


# --- 模型定义：与训练中保持一致 ---
class TinyUNet(nn.Module):
    def __init__(self):
        super(TinyUNet, self).__init__()
        self.enc1 = self.conv_block(3, 16)
        self.enc2 = self.conv_block(16, 32)
        self.enc3 = self.conv_block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = self.conv_block(64, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(32, 16)
        self.final = nn.Conv2d(16, 3, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU(inplace=True)
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.final(d1)

    # --- PSNR 计算 ---


def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


# --- 数据集定义（推理模式） ---
class InferenceDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, transform=None):
        self.noisy_paths = sorted([os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir)])
        self.clean_paths = sorted([os.path.join(clean_dir, f) for f in os.listdir(clean_dir)])
        self.transform = transform

    def __len__(self):
        return len(self.noisy_paths)

    def __getitem__(self, idx):
        noisy_img = Image.open(self.noisy_paths[idx]).convert("RGB")
        clean_img = Image.open(self.clean_paths[idx]).convert("RGB")
        if self.transform:
            noisy_img = self.transform(noisy_img)
            clean_img = self.transform(clean_img)
        return noisy_img, clean_img, os.path.basename(self.noisy_paths[idx])

    # --- 保存图像函数 ---


def save_image(tensor, filename, output_dir):
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    # 将tensor转换为PIL图像
    transform = transforms.ToPILImage()
    # 移除非必要的批处理维度并转换
    img = transform(tensor.squeeze(0).cpu())
    # 保存图像
    img.save(os.path.join(output_dir, filename))


# --- 推理函数 ---
def run_inference():
    noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    clean_dir = r"D:\Project\Test\Denoise\dataset\clean"
    model_path = r"Resdual_Unet/weights\tiny_unet_epoch50.pth"
    output_dir = r"D:\Project\Test\Denoise\dataset\denoised"  # 新增：输出目录

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"推理设备: {device}")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

    dataset = InferenceDataset(noisy_dir, clean_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = TinyUNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    total_psnr = 0.0

    with torch.no_grad():
        for noisy, clean, name in tqdm(dataloader, desc="Running inference"):
            noisy = noisy.to(device)
            clean = clean.to(device)
            with autocast():
                denoised = model(noisy)

            # 保存去噪后的图像
            save_image(denoised, name[0], output_dir)

            psnr = calculate_psnr(denoised, clean)
            total_psnr += psnr
            print(f"{name[0]} - PSNR: {psnr:.2f} dB (已保存去噪图像)")

    avg_psnr = total_psnr / len(dataloader)
    print(f"\n测试集平均 PSNR: {avg_psnr:.2f} dB")
    print(f"所有去噪图像已保存到: {output_dir}")


if __name__ == "__main__":
    run_inference()