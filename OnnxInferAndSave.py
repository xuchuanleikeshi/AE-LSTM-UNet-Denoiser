import os
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


class ImageDenoiser:
    def __init__(self, model_path, input_dir, output_dir):
        """
        ONNX图像去噪处理器
        :param model_path: ONNX模型路径
        :param input_dir: 输入图像目录
        :param output_dir: 输出目录
        """
        self.input_dir = input_dir
        self.output_dir = output_dir

        # 初始化ONNX运行时
        self.session = ort.InferenceSession(
            model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )

        # 图像预处理（保持与训练一致）
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        print(f"✔️ 模型加载成功 | 输入尺寸: {self.session.get_inputs()[0].shape}")

    def load_image_paths(self):
        """获取待处理图像路径列表"""
        valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        return sorted([
            os.path.join(self.input_dir, f)
            for f in os.listdir(self.input_dir)
            if f.lower().endswith(valid_ext)
        ])

    def process_and_save(self):
        """处理并保存图像（保持原始属性）"""
        image_paths = self.load_image_paths()
        print(f"📂 共发现 {len(image_paths)} 张待处理图像")

        for img_path in tqdm(image_paths, desc="🔄 处理进度"):
            try:
                # 1. 加载原始图像（保留所有信息）
                original_img = Image.open(img_path).convert('RGB')

                # 2. 预处理（仅修改尺寸）
                processed = self.transform(original_img)
                input_tensor = processed.numpy()[np.newaxis, ...]

                # 3. 执行去噪
                ort_inputs = {self.session.get_inputs()[0].name: input_tensor}
                denoised = self.session.run(None, ort_inputs)[0]

                # 4. 后处理并保存（保持原始属性）
                self._save_image(denoised, original_img, img_path)

            except Exception as e:
                print(f"❌ 处理 {os.path.basename(img_path)}  失败: {str(e)}")

    def _save_image(self, tensor, original_img, original_path):
        """保存处理结果（保持原始属性）"""
        # 将结果转换为PIL图像
        denoised_array = np.clip(tensor.squeeze(0).transpose(1, 2, 0), 0, 1) * 255
        denoised_img = Image.fromarray(denoised_array.astype(np.uint8))

        # 恢复原始尺寸
        if denoised_img.size != original_img.size:
            denoised_img = denoised_img.resize(original_img.size, Image.LANCZOS)

        # 保留原始EXIF等信息
        if hasattr(original_img, 'info'):
            denoised_img.info = original_img.info

            # 保持原文件名和格式
        filename = os.path.basename(original_path)
        output_path = os.path.join(self.output_dir, filename)
        denoised_img.save(output_path, quality=95, subsampling=0)
        print(f"💾 已保存: {output_path}")


if __name__ == "__main__":
    # 配置路径
    onnx_model = "weights/tiny_unet.onnx"
    input_folder = r"F:\中兴\wangyan_CQUPT\Data"
    output_folder = r"D:\Project\Test\results"

    # 执行处理
    processor = ImageDenoiser(onnx_model, input_folder, output_folder)
    processor.process_and_save()
    print(f"\n🎉 所有结果已保存至: {output_folder}")