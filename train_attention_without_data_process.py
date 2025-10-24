import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# --- 启用 cuDNN 自动优化 ---
torch.backends.cudnn.benchmark = True


# --- 数据集定义（无数据增强）---
class DenoisingDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir):
        self.noisy_paths = sorted([os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.clean_paths = sorted([os.path.join(clean_dir, f) for f in os.listdir(clean_dir)
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])

        # 仅使用基础转换
        self.transform = transforms.Compose([
            transforms.ToTensor()
        ])

    def __len__(self):
        return min(len(self.noisy_paths), len(self.clean_paths))

    def __getitem__(self, idx):
        noisy_img = Image.open(self.noisy_paths[idx]).convert("RGB")
        clean_img = Image.open(self.clean_paths[idx]).convert("RGB")

        # 直接应用相同的转换
        noisy = self.transform(noisy_img)
        clean = self.transform(clean_img)

        return noisy, clean

    # --- 注意力机制模块（保持不变）---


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
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        out = avg_out + max_out
        return self.sigmoid(out).view(x.size(0), x.size(1), 1, 1)


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        return self.sigmoid(out)


class CBAM(nn.Module):
    """卷积块注意力模块"""

    def __init__(self, in_channels, reduction_ratio=8):
        super(CBAM, self).__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x

    # --- UNet模型（保持不变）---


class ResidualBlockWithCBAM(nn.Module):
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
    def __init__(self):
        super().__init__()
        self.enc1 = ResidualBlockWithCBAM(3, 16, use_cbam=False)
        self.enc2 = ResidualBlockWithCBAM(16, 32, use_cbam=True)
        self.enc3 = ResidualBlockWithCBAM(32, 64, use_cbam=True)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=2, dilation=2),
            nn.GroupNorm(8, 128),
            CBAM(128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU()
        )

        self.up3 = UpsampleBlock(128, 64)
        self.dec3 = ResidualBlockWithCBAM(128, 64, use_cbam=True)
        self.up2 = UpsampleBlock(64, 32)
        self.dec2 = ResidualBlockWithCBAM(64, 32, use_cbam=True)
        self.up1 = UpsampleBlock(32, 16)
        self.dec1 = ResidualBlockWithCBAM(32, 16, use_cbam=False)

        self.final = nn.Sequential(
            nn.Conv2d(16, 3, 1),
            nn.Tanh()
        )
        self.skip_conv = nn.Conv2d(3, 16, 1)

    def forward(self, x):
        identity = x
        x_skip = self.skip_conv(x)

        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))

        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.final(d1 + x_skip) + identity * 0.2

    # --- 损失函数和指标（保持不变）---


class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        return 0.7 * self.mse(pred, target) + 0.3 * self.l1(pred, target)


def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse)) if mse > 0 else float('inf')


# --- 训练函数（简化版）---
def train_denoiser():
    # 配置参数
    noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    clean_dir = r"D:\Project\Test\Denoise\dataset\clean"
    batch_size = 1
    num_epochs = 100
    lr = 0.0005
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据加载
    train_dataset = DenoisingDataset(noisy_dir, clean_dir)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 模型初始化
    model = EnhancedUNetWithAttention().to(device)
    criterion = HybridLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = GradScaler()

    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        train_psnr = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for noisy, clean in pbar:
            noisy, clean = noisy.to(device), clean.to(device)

            optimizer.zero_grad()
            with autocast():
                denoised = model(noisy)
                loss = criterion(denoised, clean)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            batch_psnr = calculate_psnr(denoised.detach(), clean).item()
            train_psnr += batch_psnr

            pbar.set_postfix(loss=f"{loss.item():.4f}")
            print("PSNR: {:.4f}".format(batch_psnr))

        print(f"Epoch {epoch + 1} Loss: {epoch_loss / len(train_loader):.4f}")

        # 保存模型
        # if (epoch + 1) % 10 == 0:
        torch.save(model.state_dict(), f"weights_enhanced_attention/epoch_{epoch + 1}.pth")



if __name__ == "__main__":
    train_denoiser()