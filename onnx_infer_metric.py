import os
import onnxruntime as ort
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import cv2
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim


# --- 图像预处理（动态分辨率） ---
def preprocess(image_path):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    transform = transforms.ToTensor()
    tensor = transform(image).unsqueeze(0)  # (1,3,H,W)
    return tensor.numpy(), np.array(image), (w, h)


# --- 后处理 + 保存 ---
def postprocess_and_save(output_tensor, save_path, target_size):
    output_image = output_tensor.squeeze(0).transpose(1, 2, 0)  # (H,W,3)
    output_image = np.clip(output_image, 0, 1)
    output_image = (output_image * 255).astype(np.uint8)
    if output_image.shape[:2] != target_size[::-1]:  # 如果模型输出尺寸不一致，则调整为目标尺寸
        output_image = cv2.resize(output_image, target_size, interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(save_path, cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR))
    return output_image


# --- PSNR & SSIM ---
def evaluate_metrics(denoised, ground_truth):
    psnr = compute_psnr(ground_truth, denoised, data_range=255)
    ssim = compute_ssim(ground_truth, denoised, channel_axis=-1, data_range=255)
    return psnr, ssim


# --- 批量处理文件夹 ---
def run_batch_inference(input_dir, gt_dir, output_dir, onnx_model_path):
    os.makedirs(output_dir, exist_ok=True)

    session = ort.InferenceSession(onnx_model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    psnr_list = []
    ssim_list = []

    for img_name in image_files:
        input_path = os.path.join(input_dir, img_name)
        gt_path = os.path.join(gt_dir, img_name)
        output_path = os.path.join(output_dir, img_name)

        input_tensor, noisy_image, size = preprocess(input_path)
        gt_image = np.array(Image.open(gt_path).convert("RGB").resize(size, Image.BICUBIC))

        output_tensor = session.run(None, {input_name: input_tensor})[0]
        denoised_image = postprocess_and_save(output_tensor, output_path, size)

        psnr, ssim = evaluate_metrics(denoised_image, gt_image)
        psnr_list.append(psnr)
        ssim_list.append(ssim)

        print(f"[√] {img_name} | PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")

    print(f"\n平均 PSNR: {np.mean(psnr_list):.2f} dB")
    print(f"平均 SSIM: {np.mean(ssim_list):.4f}")


# --- 路径配置 ---
onnx_model_path = "cgdnet_net_loss45.onnx"
input_folder = r"D:\Project\Test\Denoise\dataset\noisy"
gt_folder = r"D:\Project\Test\Denoise\dataset\clean"
output_folder = r"D:\Project\Test\Resdual_Unet\denoised_result"

if __name__ == "__main__":
    run_batch_inference(input_folder, gt_folder, output_folder, onnx_model_path)
    print("所有图片推理与评估完成")




