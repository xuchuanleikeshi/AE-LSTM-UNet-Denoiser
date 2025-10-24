import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from torchvision.transforms import functional as TF
# --- 启用 cuDNN 自动优化 ---
torch.backends.cudnn.benchmark = True


# --- 数据增强模块 ---
class AddNoiseVariation(object):
    """动态噪声增强"""

    def __init__(self, std_range=(0.02, 0.1)):
        self.min_std, self.max_std = std_range

    def __call__(self, tensor):
        std = torch.empty(1).uniform_(self.min_std, self.max_std).item()
        return tensor + torch.randn_like(tensor) * std


class RandomBlur(object):
    """随机模糊增强"""

    def __init__(self, max_kernel=3):
        self.max_kernel = max_kernel

    def __call__(self, tensor):
        if random.random() > 0.5:
            k = random.choice([3, 5, 7])
            # 替代你的 F.gaussian_blur
            return TF.gaussian_blur(tensor, kernel_size=k)
        return tensor

    # --- 改进的数据集 ---


class DenoisingDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, train=True, crop_size=256):
        self.noisy_paths = sorted([os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.clean_paths = sorted([os.path.join(clean_dir, f) for f in os.listdir(clean_dir)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.train = train
        self.crop_size = crop_size

        # 训练和验证不同的增强策略
        self.train_transform = transforms.Compose([
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.1, 0.1, 0.1),
            transforms.ToTensor(),
            AddNoiseVariation(),
            RandomBlur()
        ])
        self.val_transform = transforms.Compose([
            transforms.ToTensor()
        ])

    def __len__(self):
        return min(len(self.noisy_paths), len(self.clean_paths))

    def __getitem__(self, idx):
        noisy_img = Image.open(self.noisy_paths[idx]).convert("RGB")
        clean_img = Image.open(self.clean_paths[idx]).convert("RGB")

        # 确保相同的随机变换应用于噪声和干净图像
        seed = torch.random.seed()
        torch.random.manual_seed(seed)
        noisy = self.train_transform(noisy_img) if self.train else self.val_transform(noisy_img)
        torch.random.manual_seed(seed)
        clean = self.train_transform(clean_img) if self.train else self.val_transform(clean_img)

        return noisy, clean

    # --- 注意力机制模块 ---


class ChannelAttention(nn.Module):
    """通道注意力模块"""

    def __init__(self, in_channels, reduction_ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 平均池化分支
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        # 最大池化分支
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))

        # 特征相加后通过sigmoid
        out = avg_out + max_out
        return self.sigmoid(out).view(x.size(0), x.size(1), 1, 1)


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 沿通道维度的平均和最大池化
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)

        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """卷积块注意力模块(通道+空间)"""

    def __init__(self, in_channels, reduction_ratio=8):
        super(CBAM, self).__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        # 先通道注意力
        x = x * self.channel_att(x)
        # 后空间注意力
        x = x * self.spatial_att(x)
        return x

    # --- 改进的UNet模型 ---


class ResidualBlockWithCBAM(nn.Module):
    """带CBAM的残差块"""

    def __init__(self, in_channels, out_channels, use_cbam=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(4, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(4, out_channels)
        self.cbam = CBAM(out_channels) if use_cbam else None
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))

        if self.cbam:
            x = self.cbam(x)

        return self.act(x + residual)


class UpsampleBlock(nn.Module):
    """上采样块 (亚像素卷积)"""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.PixelShuffle(2),
            nn.Conv2d(in_c // 4, out_c, 3, padding=1),
            nn.GroupNorm(4, out_c),
            nn.GELU()
        )

    def forward(self, x):
        return self.conv(x)


class EnhancedUNetWithAttention(nn.Module):
    """集成注意力机制的UNet"""

    def __init__(self):
        super().__init__()

        # 编码器（在高层特征加入注意力）
        self.enc1 = ResidualBlockWithCBAM(3, 16, use_cbam=False)
        self.enc2 = ResidualBlockWithCBAM(16, 32, use_cbam=True)
        self.enc3 = ResidualBlockWithCBAM(32, 64, use_cbam=True)

        # 瓶颈层（空洞卷积+注意力）
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=2, dilation=2),
            nn.GroupNorm(8, 128),
            CBAM(128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU()
        )

        # 解码器（亚像素上采样）
        self.up3 = UpsampleBlock(128, 64)
        self.dec3 = ResidualBlockWithCBAM(128, 64, use_cbam=True)

        self.up2 = UpsampleBlock(64, 32)
        self.dec2 = ResidualBlockWithCBAM(64, 32, use_cbam=True)

        self.up1 = UpsampleBlock(32, 16)
        self.dec1 = ResidualBlockWithCBAM(32, 16, use_cbam=False)

        # 输出层（带全局残差）
        self.final = nn.Sequential(
            nn.Conv2d(16, 3, 1),
            nn.Tanh()
        )
        self.skip_conv = nn.Conv2d(3, 16, 1)

    def forward(self, x):
        identity = x
        x_skip = self.skip_conv(x)

        # 编码路径
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))

        # 瓶颈层
        b = self.bottleneck(F.max_pool2d(e3, 2))

        # 解码路径
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.final(d1 + x_skip) + identity * 0.2

    # --- 复合损失函数 ---


class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        return 0.7 * self.mse(pred, target) + 0.3 * self.l1(pred, target)


# --- PSNR 计算 ---
def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse)) if mse > 0 else float('inf')


# --- 训练函数 ---
def train_denoiser():
    # 配置参数
    noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    clean_dir = r"D:\Project\Test\Denoise\dataset\clean"
    batch_size = 1
    num_epochs = 200
    lr = 0.0001
    num_workers = 4 if os.name != 'nt' else 0  # Windows下建议设为0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 数据加载
    train_dataset = DenoisingDataset(noisy_dir, clean_dir, train=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )

    # 验证集
    val_dataset = DenoisingDataset(noisy_dir, clean_dir, train=False)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # 初始化模型
    model = EnhancedUNetWithAttention().to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    criterion = HybridLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)
    scaler = GradScaler()

    os.makedirs("weights_enhanced", exist_ok=True)

    # 训练循环
    best_psnr = 0
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_psnr = 0

        # 训练阶段
        pbar = tqdm(train_loader, desc=f"Train Epoch {epoch + 1}/{num_epochs}")
        for noisy, clean in pbar:
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast():
                denoised = model(noisy)
                loss = criterion(denoised, clean)

            scaler.scale(loss).backward()

            # 梯度裁剪
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

            batch_psnr = calculate_psnr(denoised.detach(), clean).item()
            train_loss += loss.item()
            train_psnr += batch_psnr

            pbar.set_postfix(loss=f"{loss.item():.4f}", psnr=f"{batch_psnr:.2f}dB")

        # 验证阶段
        model.eval()
        val_loss = 0
        val_psnr = 0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy = noisy.to(device)
                clean = clean.to(device)

                denoised = model(noisy)
                loss = criterion(denoised, clean)

                val_loss += loss.item()
                val_psnr += calculate_psnr(denoised, clean).item()

        # 计算平均指标
        train_loss /= len(train_loader)
        train_psnr /= len(train_loader)
        val_loss /= len(val_loader)
        val_psnr /= len(val_loader)

        # 更新学习率
        scheduler.step(val_loss)

        # 保存最佳模型
        # 保存当前 epoch 的模型
        model_path = f"weights_enhanced/denoiser_epoch_{epoch + 1}.pth"
        torch.save(model.state_dict(), model_path)

        # 打印日志
        print(f"Epoch {epoch + 1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | Train PSNR: {train_psnr:.2f}dB | "
              f"Val Loss: {val_loss:.4f} | Val PSNR: {val_psnr:.2f}dB")

    print(f"训练完成！最佳验证PSNR: {best_psnr:.2f}dB")
    print("模型已保存至 weights_enhanced/best_denoiser.pth")


if __name__ == "__main__":
    # 检查数据集路径
    # if not os.path.exists("./dataset/noisy") or not os.path.exists("./dataset/clean"):
    #     print("错误：请确保数据集路径 './dataset/noisy' 和 './dataset/clean' 存在！")
    # else:
    train_denoiser()