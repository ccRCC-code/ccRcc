import numpy as np
import torch, cv2, os
# import matplotlib.pyplot as plt
from PIL import Image

from scipy.ndimage import zoom
def processHeatmapATT(scores, coords, meta_info={}, DEBUG=True, save_path=None,
                       apply_blur=True, apply_interpolation=False, apply_overlap=True, apply_weighting=True, cmap='coolwarm'):
    """
    Args:
        apply_blur (bool): Whether to apply Gaussian blur to smooth the heatmap.
        apply_interpolation (bool): Whether to apply interpolation for smoothing.
        apply_overlap (bool): Whether to add overlapping patches.
        apply_weighting (bool): Whether to apply sigmoid weighting to scores.
        cmap (str): Colormap to use.
    """
    print(f"Preparing heatmap.")
    
    blur = apply_blur
    interpolation = apply_interpolation
    overlap = apply_overlap
    weighting = apply_weighting
    cmap = cmap if isinstance(cmap, str) else 'coolwarm'
    alpha = 0.4
    _, _, vis_level, w, h = coords[0]
    patch_size = (int(w), int(h))

    level_dim = meta_info['level_dimensions']
    fg_level =  meta_info['fg_lv']
    scale = level_dim[fg_level][0] / level_dim[vis_level][0]

    region_size = level_dim[fg_level]  # Entire image size at the chosen level
    patch_size = np.round(np.array(patch_size) * scale).astype(int)
    print(f" FG Level: {fg_level}\n Heatmap size: {region_size}")

    overlay = np.zeros(np.flip(region_size), dtype=float)  # Heatmap overlay
    counter = np.zeros(np.flip(region_size), dtype=np.uint16)  # Count overlay
    for idx in range(len(coords)):
        score = scores[idx]
        coord = np.round(np.array(coords[idx][:2]) * scale).astype(int)

        if weighting:
            # Apply sigmoid weighting to smooth out extreme values
            score = score / (1 + np.exp(-score))

        if overlap:
            # Add overlapping region (e.g., 50% overlap)
            overlap_factor = 0.5
            coord = np.round(np.array(coords[idx][:2]) * scale + np.array(patch_size) * overlap_factor).astype(int)

        # Accumulate attention scores
        overlay[coord[1]:coord[1] + patch_size[1], coord[0]:coord[0] + patch_size[0]] += min(1, score)
        counter[coord[1]:coord[1] + patch_size[1], coord[0]:coord[0] + patch_size[0]] += 1

    # Apply interpolation (e.g., bilinear) if enabled
    if interpolation:
        overlay = zoom(overlay, zoom=(scale, scale), order=1)  # Bilinear interpolation

    # Apply Gaussian Blur if enabled
    if blur:
        p_size = (patch_size[0] * 0.5).astype(int) * 2 + 1
        print(" p_size: ", p_size)
        overlay = cv2.GaussianBlur(overlay, (p_size, p_size), p_size / 3.)


    # Get the original image (thumbnail)
    thumb_img = meta_info['thumb_img']
    thumb_mask = meta_info['thumb_msk']
    # print(f" thumb_msk: ", thumb_mask.shape)
    # print(f" thumb_msk count: ", np.unique(thumb_mask, return_counts=True))


    kernel = np.ones((3, 3), np.uint8)
    thumb_mask = cv2.erode(thumb_mask, kernel, iterations=2)
    thumb_mask[thumb_mask > 0] = 1
    mix_msk = overlay * thumb_mask

    # 归一化灰度图（确保数值在 0-255 之间）
    heatmap_gray = cv2.normalize(mix_msk, None, 0, 255, cv2.NORM_MINMAX)
    # 生成伪彩色热力图
    heatmap_color = cv2.applyColorMap(heatmap_gray.astype(np.uint8), cv2.COLORMAP_JET)
    # 创建 mask（仅保留灰度值不为 0 的区域）
    thres_heatmap = int(meta_info['thres_heatmap'] * 255)
    mask = heatmap_gray > thres_heatmap  # 生成布尔掩码 
    heatmap_gray[heatmap_gray <= thres_heatmap] = 0
    heatmap_gray = heatmap_gray.astype(np.uint8)

    # breakpoint()
    mask = mask.astype(np.uint8) * 255  # 转换为 0 或 255 的二值图
    # 仅在 mask 指定的区域叠加热力图
    heatmap_masked = cv2.bitwise_and(heatmap_color, heatmap_color, mask=mask)
    # # 转换原图为 BGR 格式（确保匹配通道）
    thumb_img = cv2.cvtColor(thumb_img, cv2.COLOR_RGB2BGR)
    # 叠加热力图到原图
    blended = cv2.addWeighted(thumb_img, 1 - alpha, heatmap_masked, alpha, 0)

    if DEBUG:
        if save_path is None:
            save_path = '../infer/heatmap'
        os.makedirs(save_path, exist_ok=True)
        cv2.imwrite(f"{save_path}/blended.jpg", blended)
        cv2.imwrite(f"{save_path}/gray.jpg", heatmap_gray)
        cv2.imwrite(f"{save_path}/heatmap_masked.jpg", heatmap_masked)
        # cv2.imwrite(f"{save_path}/thumb_mask.jpg", np.ascontiguousarray(np.array(thumb_mask)[..., ::-1]*255))
        cv2.imwrite(f"{save_path}/thumb_img.jpg", thumb_img)
        # breakpoint()
    ratio = np.sum(mask>0) / (np.sum(thumb_mask>0) + 1e-5)
    print(' heatmap ratio: ', ratio)
    torch.cuda.empty_cache()

    return [heatmap_gray, ratio]
