import os
import onnxruntime as ort
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import cv2


# --- 图像预处理（动态分辨率） ---
def preprocess(image_path):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    transform = transforms.ToTensor()
    tensor = transform(image).unsqueeze(0)  # (1,3,H,W)
    return tensor.numpy(), (w, h)


# --- 后处理 + 保存 ---
def postprocess_and_save(output_tensor, save_path, target_size):
    output_image = output_tensor.squeeze(0).transpose(1, 2, 0)  # (H,W,3)
    output_image = np.clip(output_image, 0, 1)
    output_image = (output_image * 255).astype(np.uint8)
    if output_image.shape[:2] != target_size[::-1]:  # (H,W) 与 (w,h) 比较
        output_image = cv2.resize(output_image, target_size, interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(save_path, cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR))


# --- 批量处理文件夹 ---
def run_batch_inference(input_dir, output_dir, onnx_model_path):
    os.makedirs(output_dir, exist_ok=True)

    session = ort.InferenceSession(onnx_model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    for img_name in image_files:
        input_path = os.path.join(input_dir, img_name)
        output_path = os.path.join(output_dir, img_name)

        input_tensor, size = preprocess(input_path)
        output_tensor = session.run(None, {input_name: input_tensor})[0]
        postprocess_and_save(output_tensor, output_path, size)

        print(f"[√] 已处理: {img_name}")

    print("\n所有图片推理与保存完成")


# --- 路径配置 ---
onnx_model_path ="cgdnet_net_loss45.onnx"
input_folder = r"F:\中兴\智能图像-数据\给参赛者下载的数据\竞赛数据\Data"
output_folder = r"D:\Project\Test\Resdual_Unet\denoised_result"

if __name__ == "__main__":
    run_batch_inference(input_folder, output_folder, onnx_model_path)


