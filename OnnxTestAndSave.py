import os
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


# --- ONNX模型测试类 ---
class ONNXDenoiserTester:
    def __init__(self, onnx_path, noisy_dir, clean_dir):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        # 初始化ONNX Runtime会话
        self.session = ort.InferenceSession(onnx_path,
                                            providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        print(f"ONNX模型加载成功，使用的执行提供者: {self.session.get_providers()}")

    def calculate_psnr(self, img1, img2):
        """计算PSNR指标（与PyTorch版本保持一致）"""
        mse = np.mean((img1 - img2) ** 2)
        return 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else float('inf')

    def load_test_dataset(self):
        """加载测试数据集"""
        self.noisy_paths = sorted([os.path.join(self.noisy_dir, f) for f in os.listdir(self.noisy_dir)])
        self.clean_paths = sorted([os.path.join(self.clean_dir, f) for f in os.listdir(self.clean_dir)])
        print(f"加载测试集: {len(self.noisy_paths)} 张噪声图像 | {len(self.clean_paths)} 张干净图像")

    def preprocess(self, image_path):
        """图像预处理（与训练时保持一致）"""
        img = Image.open(image_path).convert('RGB')
        return self.transform(img).numpy()[np.newaxis, ...]  # 添加batch维度

    def run_inference(self):
        """运行完整测试流程"""
        self.load_test_dataset()
        total_psnr = 0.0

        for noisy_path, clean_path in tqdm(zip(self.noisy_paths, self.clean_paths),
                                           total=len(self.noisy_paths),
                                           desc="测试进度"):
            # 预处理
            noisy_input = self.preprocess(noisy_path)
            clean_target = self.preprocess(clean_path)

            # ONNX推理
            ort_inputs = {self.session.get_inputs()[0].name: noisy_input}
            denoised = self.session.run(None, ort_inputs)[0]

            # 计算PSNR
            psnr = self.calculate_psnr(denoised, clean_target)
            total_psnr += psnr

            # 打印单张结果
            print(f"\n{os.path.basename(noisy_path)}  - PSNR: {psnr:.2f} dB")

            # 可视化保存结果（可选）
            # self.save_result(noisy_input[0], denoised[0], clean_target[0], os.path.basename(noisy_path))

            # 输出平均PSNR
        avg_psnr = total_psnr / len(self.noisy_paths)
        print(f"\n🔍 测试集平均PSNR: {avg_psnr:.2f} dB")

    def save_result(self, noisy, denoised, clean, filename, save_dir="onnx_results"):
        """保存对比结果（可选）"""
        os.makedirs(save_dir, exist_ok=True)

        def tensor_to_img(tensor):
            return Image.fromarray((np.clip(tensor.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8))

            # 保存各版本图像

        tensor_to_img(noisy).save(os.path.join(save_dir, f"noisy_{filename}"))
        tensor_to_img(denoised).save(os.path.join(save_dir, f"denoised_{filename}"))
        tensor_to_img(clean).save(os.path.join(save_dir, f"clean_{filename}"))

        # 生成对比图（水平拼接）
        width = sum(img.shape[2] for img in [noisy, denoised, clean])
        height = max(img.shape[1] for img in [noisy, denoised, clean])
        comparison = np.zeros((3, height, width))

        comparison[:, :noisy.shape[1], :noisy.shape[2]] = noisy
        comparison[:, :denoised.shape[1], noisy.shape[2]:noisy.shape[2] + denoised.shape[2]] = denoised
        comparison[:, :clean.shape[1], noisy.shape[2] + denoised.shape[2]:] = clean

        tensor_to_img(comparison).save(os.path.join(save_dir, f"comparison_{filename}"))


# --- 主执行函数 ---
if __name__ == "__main__":
    # 配置路径
    onnx_model_path = "Resdual_Unet/weights/tiny_unet.onnx"
    test_noisy_dir = r"D:\Project\Test\Denoise\dataset\noisy"
    test_clean_dir = r"D:\Project\Test\Denoise\dataset\clean"

    # 创建测试器并运行
    tester = ONNXDenoiserTester(onnx_model_path, test_noisy_dir, test_clean_dir)
    tester.run_inference()