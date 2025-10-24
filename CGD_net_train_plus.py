import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

torch.backends.cudnn.benchmark = True
# 更改缓存目录
# torch.hub.set_dir(r'D:\DownLoad')
# 数据集定义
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

# GCE 模块
class GCEBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCEBlock, self).__init__()
        self.branch1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.branch2 = nn.Conv2d(in_channels, out_channels, 3, dilation=2, padding=2)
        self.branch3 = nn.Conv2d(in_channels, out_channels, 3, dilation=4, padding=4)
        self.merge = nn.Conv2d(out_channels * 3, out_channels, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        merged = torch.cat([b1, b2, b3], dim=1)
        return self.relu(self.merge(merged))

# 改进版 UNet（CGNet + 残差 + 感知）
class CGNet(nn.Module):
    def __init__(self):
        super(CGNet, self).__init__()
        self.enc1 = self.conv_block(3, 32)
        self.enc2 = self.conv_block(32, 64)
        self.enc3 = self.conv_block(64, 128)

        self.pool = nn.MaxPool2d(2)
        self.gce = GCEBlock(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = self.conv_block(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = self.conv_block(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = self.conv_block(64, 32)

        self.final = nn.Conv2d(32, 3, 1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.gce(self.pool(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1)) + e3

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1)) + e2

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1)) + e1

        out = self.final(d1)
        return out + x  # 最后整体残差连接

# PSNR 计算
def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

# 感知损失（VGG16 特征）
class PerceptualLoss(nn.Module):
    def __init__(self, layers=['relu2_2']):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg16(pretrained=False).features[:16].eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.criterion = nn.MSELoss()

    def forward(self, x, y):
        return self.criterion(self.vgg(x), self.vgg(y))

# 训练主函数
def train_denoiser():
    noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    clean_dir = r"D:\Project\Test\Denoise\dataset\clean"
    batch_size = 1
    num_epochs = 200
    lr = 1e-4
    num_workers = 4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    dataset = DenoisingDataset(noisy_dir, clean_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True)

    model = CGNet().to(device)
    mse_loss = nn.MSELoss()
    perceptual_loss = PerceptualLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scaler = GradScaler()

    os.makedirs("weights_cgnet1", exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_psnr = 0.0

        for noisy, clean in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()

            with autocast():
                output = model(noisy)
                loss_mse = mse_loss(output, clean)
                loss_perceptual = perceptual_loss(output, clean)
                loss = loss_mse + 0.1 * loss_perceptual

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_psnr += calculate_psnr(output.detach(), clean).item()

        avg_loss = total_loss / len(dataloader)
        avg_psnr = total_psnr / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.4f}, PSNR: {avg_psnr:.2f} dB")
        torch.save(model.state_dict(), f"weights_cgnet1/cgnet_epoch{epoch+1}.pth")

    print("训练完成，模型已保存至 weights_cgnet1/ 目录")

if __name__ == "__main__":
    train_denoiser()
