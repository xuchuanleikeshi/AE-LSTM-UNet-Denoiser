import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# --- 启用 cuDNN 自动优化 ---
torch.backends.cudnn.benchmark = True

# --- 数据集定义 ---
class DenoisingDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, transform=None):
        self.noisy_paths = sorted([os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir)])
        self.clean_paths = sorted([os.path.join(clean_dir, f) for f in os.listdir(clean_dir)])
        self.transform = transform if transform else transforms.ToTensor()

    def __len__(self):
        return len(self.noisy_paths)

    def __getitem__(self, idx):
        noisy_img = Image.open(self.noisy_paths[idx]).convert("RGB")
        clean_img = Image.open(self.clean_paths[idx]).convert("RGB")
        return self.transform(noisy_img), self.transform(clean_img)

# --- GCE模块 (3个深度卷积 + 1逐点卷积 + GELU) ---
class GCE(nn.Module):
    def __init__(self, channels):
        super(GCE, self).__init__()
        self.depthwise1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.depthwise2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels)
        self.depthwise3 = nn.Conv2d(channels, channels, 3, padding=4, dilation=4, groups=channels)
        self.pointwise = nn.Conv2d(channels * 3, channels, 1)
        self.gelu = nn.GELU()

    def forward(self, x):
        d1 = self.depthwise1(x)
        d2 = self.depthwise2(x)
        d3 = self.depthwise3(x)
        merged = torch.cat([d1, d2, d3], dim=1)
        out = self.pointwise(merged)
        return self.gelu(out)

# --- RangeFuser模块 (简单版) ---
class RangeFuser(nn.Module):
    def __init__(self, channels):
        super(RangeFuser, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.fuse = nn.Conv2d(channels * 2, channels, 1)
        self.gelu = nn.GELU()

    def forward(self, x):
        out1 = self.conv1(x)
        out3 = self.conv3(x)
        merged = torch.cat([out1, out3], dim=1)
        return self.gelu(self.fuse(merged))

# --- CascadedGaze块（GCE+RangeFuser+残差连接）---
class CascadedGazeBlock(nn.Module):
    def __init__(self, channels):
        super(CascadedGazeBlock, self).__init__()
        self.gce = GCE(channels)
        self.fuser = RangeFuser(channels)

    def forward(self, x):
        out = self.gce(x)
        out = self.fuser(out)
        return out + x  # 残差连接

# --- 单个编码器层（堆叠Ng个CascadedGazeBlock）---
class EncoderLayer(nn.Module):
    def __init__(self, in_channels, out_channels, num_blocks=2):
        super(EncoderLayer, self).__init__()
        self.conv_in = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.blocks = nn.Sequential(*[CascadedGazeBlock(out_channels) for _ in range(num_blocks)])

    def forward(self, x):
        x = self.conv_in(x)
        x = self.blocks(x)
        return x

# --- 完整 CGNet 架构 ---
class CGNet(nn.Module):
    def __init__(self):
        super(CGNet, self).__init__()
        self.enc1 = EncoderLayer(3, 32, num_blocks=2)
        self.enc2 = EncoderLayer(32, 64, num_blocks=2)
        self.enc3 = EncoderLayer(64, 128, num_blocks=4)

        self.pool = nn.MaxPool2d(2)

        # Middle模块
        self.middle = EncoderLayer(128, 256, num_blocks=4)

        # 上采样阶段
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = EncoderLayer(128, 128, num_blocks=2)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = EncoderLayer(64, 64, num_blocks=2)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = EncoderLayer(32, 32, num_blocks=2)

        # Head模块
        self.head = nn.Conv2d(32, 3, kernel_size=1)

    def forward(self, x):
        # 编码器
        e1 = self.enc1(x)  # 输出 (B, 32, H, W)
        e2 = self.enc2(self.pool(e1))  # 输出 (B, 64, H/2, W/2)
        e3 = self.enc3(self.pool(e2))  # 输出 (B, 128, H/4, W/4)

        # Middle模块
        b = self.middle(self.pool(e3))  # 输出 (B, 256, H/8, W/8)

        # 解码器
        d3 = self.up3(b)  # (B, 128, H/4, W/4)
        d3 = self.dec3(d3 + e3)  # 进行逐元素加（残差融合）

        d2 = self.up2(d3)  # (B, 64, H/2, W/2)
        d2 = self.dec2(d2 + e2)  # 逐元素加

        d1 = self.up1(d2)  # (B, 32, H, W)
        d1 = self.dec1(d1 + e1)  # 逐元素加

        # Head模块输出
        out = self.head(d1)

        return out + x  # 整体残差连接（输入 + 输出）
    # def __init__(self):
    #     super(CGNet, self).__init__()
    #     self.enc1 = EncoderLayer(3, 32, num_blocks=2)
    #     self.enc2 = EncoderLayer(32, 64, num_blocks=2)
    #     self.enc3 = EncoderLayer(64, 128, num_blocks=4)
    #
    #     self.pool = nn.MaxPool2d(2)
    #
    #     # Bottleneck
    #     self.bottleneck = EncoderLayer(128, 256, num_blocks=4)
    #
    #     # 上采样阶段
    #     self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
    #     self.dec3 = EncoderLayer(256, 128, num_blocks=2)
    #
    #     self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
    #     self.dec2 = EncoderLayer(128, 64, num_blocks=2)
    #
    #     self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
    #     self.dec1 = EncoderLayer(64, 32, num_blocks=2)
    #
    #     self.final = nn.Conv2d(32, 3, kernel_size=1)

    # def forward(self, x):
    #     e1 = self.enc1(x)
    #     e2 = self.enc2(self.pool(e1))
    #     e3 = self.enc3(self.pool(e2))
    #
    #     b = self.bottleneck(self.pool(e3))
    #
    #     d3 = self.up3(b)
    #     d3 = self.dec3(torch.cat([d3, e3], dim=1))
    #
    #     d2 = self.up2(d3)
    #     d2 = self.dec2(torch.cat([d2, e2], dim=1))
    #
    #     d1 = self.up1(d2)
    #     d1 = self.dec1(torch.cat([d1, e1], dim=1))
    #
    #     out = self.final(d1)
    #     return out + x  # 残差连接 (input + denoised)

# --- PSNR 计算 ---
def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# --- 训练函数 ---
def train_denoiser():
    noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    clean_dir = r"D:\Project\Test\Denoise\dataset\clean"
    batch_size = 1
    num_epochs = 100
    lr = 0.0001
    num_workers = 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.ToTensor()
    dataset = DenoisingDataset(noisy_dir, clean_dir, transform=transform)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )

    model = CGNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler()

    os.makedirs("weights1", exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_psnr = 0.0

        for noisy, clean in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            optimizer.zero_grad()
            with autocast():
                denoised = model(noisy)
                loss = criterion(denoised, clean)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_psnr += calculate_psnr(denoised.detach(), clean).item()

        avg_loss = total_loss / len(dataloader)
        avg_psnr = total_psnr / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.4f}, PSNR: {avg_psnr:.2f} dB")

        torch.save(model.state_dict(), f"weights1/cgnet_epoch{epoch+1}.pth")

    print("模型训练完成，所有权重已保存至 weights1/ 目录")

if __name__ == "__main__":
    train_denoiser()
