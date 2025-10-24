import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np

# --- 启用 cuDNN 自动优化 ---
torch.backends.cudnn.benchmark = True


# --- 改进的数据增强 ---
class AddGaussianNoise(object):
    def __init__(self, mean=0., std=0.03):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        # 移除training检查，始终添加噪声
        return tensor + torch.randn(tensor.size(), device=tensor.device) * self.std + self.mean

    # --- SSIM 损失函数 ---


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 3
        self.register_buffer('window', self.create_window(window_size, self.channel))

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([np.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel != self.channel:
            raise ValueError(f"输入图像通道数必须为3，但得到{channel}")

        window = self.window.type_as(img1)

        mu1 = nn.functional.conv2d(img1, window, padding=self.window_size // 2, groups=channel)
        mu2 = nn.functional.conv2d(img2, window, padding=self.window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = nn.functional.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = nn.functional.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channel) - mu2_sq
        sigma12 = nn.functional.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channel) - mu1_mu2

        C1 = (0.01 * 1) ** 2  # 因为输入已经是[0,1]范围
        C2 = (0.03 * 1) ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return 1 - ssim_map.mean()

    # --- 混合损失函数 ---


class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss()

    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        l1_loss = self.l1(pred, target)
        ssim_loss = self.ssim(pred, target)
        return 0.5 * mse_loss + 0.3 * l1_loss + 0.2 * ssim_loss

    # --- 改进的残差UNet ---


class ResidualUNet(nn.Module):
    def __init__(self):
        super(ResidualUNet, self).__init__()

        # 编码器
        self.enc1 = self._make_res_block(3, 16)
        self.enc2 = self._make_res_block(16, 32)
        self.enc3 = self._make_res_block(32, 64)

        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=2, dilation=2),
            nn.GroupNorm(4, 128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(4, 128),
            nn.LeakyReLU(0.2)
        )

        # 解码器
        self.up3 = self._upsample_block(128, 64)
        self.up2 = self._upsample_block(64, 32)
        self.up1 = self._upsample_block(32, 16)

        # 输出层
        self.final = nn.Sequential(
            nn.Conv2d(16, 3, 1),
            nn.Tanh()
        )

        # 残差连接调整层
        self.res_conv = nn.Conv2d(3, 16, 1)

    def _make_res_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.GroupNorm(4, out_c),
            nn.LeakyReLU(0.2),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.GroupNorm(4, out_c),
            nn.LeakyReLU(0.2)
        )

    def _upsample_block(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 2, stride=2),
            nn.GroupNorm(4, out_c),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        # 残差连接预处理
        identity = self.res_conv(x)

        # 编码路径
        e1 = self.enc1(x)
        e2 = self.enc2(nn.MaxPool2d(2)(e1))
        e3 = self.enc3(nn.MaxPool2d(2)(e2))

        # 瓶颈层
        b = self.bottleneck(nn.MaxPool2d(2)(e3))

        # 解码路径
        d3 = self.up3(b)
        d3 = d3 + e3  # 特征融合

        d2 = self.up2(d3)
        d2 = d2 + e2

        d1 = self.up1(d2)
        d1 = d1 + identity  # 残差连接

        return self.final(d1)

    # --- 数据集定义 ---


class DenoisingDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, transform=None):
        self.noisy_paths = sorted(
            [os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        self.clean_paths = sorted(
            [os.path.join(clean_dir, f) for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])

        # 基本转换
        self.base_transform = transforms.Compose([
            transforms.Resize((540, 960)),  # 降低分辨率以适应显存
            transforms.ToTensor()
        ])

        # 训练增强
        self.train_transform = transforms.Compose([
            transforms.Resize((540, 960)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.05, 0.05, 0.05),
            transforms.ToTensor(),
            AddGaussianNoise()
        ])

        self.transform = transform if transform else self.base_transform

    def __len__(self):
        return min(len(self.noisy_paths), len(self.clean_paths))

    def __getitem__(self, idx):
        noisy_img = Image.open(self.noisy_paths[idx]).convert("RGB")
        clean_img = Image.open(self.clean_paths[idx]).convert("RGB")

        # 确保两张图像应用相同的随机变换
        seed = torch.random.seed()
        torch.random.manual_seed(seed)
        noisy = self.transform(noisy_img)
        torch.random.manual_seed(seed)
        clean = self.transform(clean_img)

        return noisy, clean

    # --- PSNR 计算 ---


def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse)) if mse > 0 else float('inf')


# --- 训练函数 ---
def train_denoiser():
    # 配置参数
    noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    clean_dir = r"D:\Project\Test\Denoise\dataset\clean"
    batch_size = 2
    num_epochs = 50
    lr = 0.0003
    num_workers = 0  # 在Windows上设为0避免多进程问题
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 数据加载
    train_dataset = DenoisingDataset(noisy_dir, clean_dir, transform=None)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    # 初始化模型
    model = ResidualUNet().to(device)
    criterion = HybridLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = GradScaler()

    # 训练循环
    best_psnr = 0
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        epoch_psnr = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for noisy, clean in pbar:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast():
                denoised = model(noisy)
                loss = criterion(denoised, clean)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_psnr = calculate_psnr(denoised.detach(), clean).item()
            epoch_loss += loss.item()
            epoch_psnr += batch_psnr

            pbar.set_postfix(loss=f"{loss.item():.4f}", psnr=f"{batch_psnr:.2f}dB")

        # 打印统计信息
        avg_loss = epoch_loss / len(train_loader)
        avg_psnr = epoch_psnr / len(train_loader)
        print(f"Epoch [{epoch + 1}/{num_epochs}] Loss: {avg_loss:.4f} PSNR: {avg_psnr:.2f}dB")

        # 保存最佳模型
        if avg_psnr > best_psnr:
            torch.save(model.state_dict(), "weights_RES/best_denoiser.pth")
            best_psnr = avg_psnr
            print(f"✅ 保存最佳模型 (PSNR: {best_psnr:.2f}dB)")

    print("训练完成！最佳模型已保存至 weights_RES/best_denoiser.pth")


if __name__ == "__main__":
    train_denoiser()