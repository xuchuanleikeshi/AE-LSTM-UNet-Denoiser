import torch

# 检查 PyTorch 版本
print("PyTorch version:", torch.__version__)

# 检查 CUDA 是否可用
print("CUDA available:", torch.cuda.is_available())

# 检查当前 GPU 设备
if torch.cuda.is_available():
    print("Current GPU device:", torch.cuda.current_device())
    print("GPU device name:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
    print("cuDNN version:", torch.backends.cudnn.version())
else:
    print("CUDA is not available.")