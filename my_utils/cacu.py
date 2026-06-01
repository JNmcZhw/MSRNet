import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as F
from skimage.metrics import peak_signal_noise_ratio
from pytorch_msssim import ssim
import torch.nn.functional as F_torch


class CustomImageDataset(Dataset):
    def __init__(self, gt_dir, pred_dir, transform=None):
        """
        自定义数据集类，加载Ground Truth和重建图像
        :param gt_dir: Ground Truth 图像目录
        :param pred_dir: 重建图像目录
        :param transform: 用于图像预处理的transform
        """
        self.gt_dir = gt_dir
        self.pred_dir = pred_dir
        self.gt_images = sorted(os.listdir(gt_dir))  # 读取GT图像文件列表
        self.pred_images = sorted(os.listdir(pred_dir))  # 读取重建图像文件列表
        self.transform = transform  # 可选的图像转换

        assert len(self.gt_images) == len(self.pred_images), "GT图像和重建图像数量不匹配"

    def __len__(self):
        return len(self.gt_images)

    def __getitem__(self, idx):
        """
        获取指定索引的GT和重建图像
        :param idx: 索引
        :return: 返回处理后的GT和重建图像以及文件名
        """
        gt_image_path = os.path.join(self.gt_dir, self.gt_images[idx])
        pred_image_path = os.path.join(self.pred_dir, self.pred_images[idx])

        gt_image = Image.open(gt_image_path).convert('RGB')
        pred_image = Image.open(pred_image_path).convert('RGB')

        if self.transform:
            gt_image = self.transform(gt_image)
            pred_image = self.transform(pred_image)

        return gt_image, pred_image, self.gt_images[idx]


# 定义图像预处理转换
transform = transforms.Compose([
    transforms.ToTensor(),  # 转换为 Tensor
])


# 计算 PSNR
def calculate_psnr(gt_image, pred_image):
    """
    计算 PSNR（Peak Signal-to-Noise Ratio）
    :param gt_image: Ground Truth 图像
    :param pred_image: 重建图像
    :return: PSNR 值
    """
    gt_image = gt_image.squeeze(0).cpu().numpy()
    pred_image = pred_image.squeeze(0).cpu().numpy()
    return peak_signal_noise_ratio(gt_image, pred_image, data_range=1)


# 计算 SSIM
def calculate_ssim(gt_image, pred_image, down_ratio=1):
    """
    计算 SSIM（Structural Similarity Index）
    :param gt_image: Ground Truth 图像
    :param pred_image: 重建图像
    :param down_ratio: 下采样比例，用于提高计算效率
    :return: SSIM 值
    """

    h, w = gt_image.shape[2], gt_image.shape[3]

    gt_resized = F_torch.adaptive_avg_pool2d(gt_image, (int(h / down_ratio), int(w / down_ratio)))
    pred_resized = F_torch.adaptive_avg_pool2d(pred_image, (int(h / down_ratio), int(w / down_ratio)))

    return ssim(pred_resized, gt_resized, data_range=1, size_average=False)


def custom_loader(gt_dir, pred_dir):
    # 创建自定义数据集
    dataset = CustomImageDataset(gt_dir, pred_dir, transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    psnr = 0
    ssim = 0

    for idx, (gt_image, pred_image, filename) in enumerate(dataloader):
        psnr_val = calculate_psnr(gt_image, pred_image).item()
        ssim_val = calculate_ssim(gt_image, pred_image).item()
        psnr += psnr_val
        ssim += ssim_val
        print(f"Processing {filename[0]}...")
        print(f"PSNR for {filename[0]}: {psnr_val:.2f} dB")
        print(f"SSIM for {filename[0]}: {ssim_val:.4f}")

    print(f"Final PSNR: {psnr / len(dataloader):.2f}, SSIM: {ssim / len(dataloader):.4f}")


gt_directory = r""
pred_directory = r""

custom_loader(gt_directory, pred_directory)
