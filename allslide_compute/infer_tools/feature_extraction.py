import torch
import numpy as np
import os
import cv2
import torchvision.transforms as transforms
from skimage import measure
from tqdm import tqdm
from deepzoom import open_slide
from PIL import Image

from foreground_extraction import extract_fg

from scipy.ndimage import zoom
import heapq
from collections import defaultdict


def get_rois(mask, t1=64, t2=1):
    valid_region = []
    labels = measure.label(mask.astype(np.uint8), connectivity=2)
    for region in measure.regionprops(labels):
        if region.label == 0:
            continue
        if region.area < t1:
            continue
        min_y, min_x, max_y, max_x = region.bbox
        valid_region.append([min_y + t2, min_x + t2, max_y - t2, max_x - t2])

    return valid_region

def read_data(slide,x,y,lv,w,h):
    patch = slide.read_region((x, y), lv, (w, h))
    return patch


def count_tissue(thumb_msk):
    from skimage.metrics import structural_similarity as ssim

    def get_rois_tissue(mask, t1=64, t2=1):
        valid_region = []
        mask = cv2.erode(mask, (3,3), iterations=3)
        mask = cv2.dilate(mask, (3,3), iterations=3)
        labels = measure.label(mask.astype(np.uint8), connectivity=2)
        for region in measure.regionprops(labels):
            if region.label == 0:
                continue
            if region.area < t1:
                continue
            min_y, min_x, max_y, max_x = region.bbox
            valid_region.append([min_y + t2, min_x + t2, max_y - t2, max_x - t2])

        return valid_region
    thumb_fg = np.copy(thumb_msk)
    thumb_fg[thumb_fg>0]=255
    image = Image.fromarray(thumb_fg)
    image = np.ascontiguousarray(np.array(image))
    # cv2.imwrite(f"./fg.jpg", image)

    valid_region = get_rois_tissue(thumb_msk)
    areas = []
    max_area = 0
    regions = [] 
    areas = []
    # ini max_bbox
    if len(valid_region)==0:
        print(f"No Valid Tissue")
        return 0
    else:
        max_bbox = valid_region[0]

    for region in valid_region:
        min_y, min_x, max_y, max_x = region
        area = (max_x-min_x) * (max_y-min_y)

        if area >= max_area:
            max_bbox = [min_y, min_x, max_y, max_x]
            max_area = area
        img = thumb_msk[min_y:max_y, min_x:max_x]
        img[img>0]=255
        # img = thumb_img[min_y:max_y, min_x:max_x,:]
        # image = Image.fromarray(img)
        # image = np.ascontiguousarray(np.array(image)[..., ::-1])
        # cv2.imwrite(f"/home/SENSETIME/luyang1/Documents/workspace/test/region-{area}.jpg", image)
        regions.append(img)
        areas.append(area)
    min_y, min_x, max_y, max_x = max_bbox
    max_region = thumb_msk[min_y:max_y, min_x:max_x]

    tissue_count = 0
    for i, cur_region in enumerate(regions):
        cur_region[cur_region>0]=255
        max_region[max_region>0]=255
        # image = Image.fromarray(cur_region)
        # image = np.ascontiguousarray(np.array(image)[..., ::-1])
        # image = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        # cv2.imwrite(f"/home/SENSETIME/luyang1/Documents/workspace/test/region-size-0-{areas[i]}.jpg", image)
        
        max_h, max_w = max_region.shape[:2]
        h, w = cur_region.shape[:2]
        if h>max_h:
            cur_region = cv2.resize(cur_region, (int(w*max_h/h),max_h), cv2.INTER_CUBIC)
        elif w>max_w:
            cur_region = cv2.resize(cur_region, (max_w,int(h*max_w/w)), cv2.INTER_CUBIC)
        h, w = cur_region.shape[:2]
        p_h_l = (max_h - h) // 2
        p_h_r = max_h - p_h_l - h
        p_w_l = (max_w - w) // 2
        p_w_r = max_w - p_w_l - w
        cur_region = np.pad(cur_region, pad_width=((p_h_l, p_h_r), (p_w_l, p_w_r)), mode='constant')
        win_size = min(max_h, max_w, 7)
        win_size = win_size - 1 if win_size % 2 == 0 else win_size
        ssim_error = ssim(max_region, cur_region, win_size=win_size) # default win_size = 7
        if ssim_error >=0.5:
            tissue_count+=1
        # print(areas[i], ssim_error)
    print(f"#Tissue: {tissue_count}\n")
    return tissue_count


def render(name, overlay, counter, patch_size, meta_info, DEBUG=False, heatmap_save_path='./'):
    # Normalize overlay by count to avoid artificial boost from overlapping patches
    nonzero_mask = counter > 0
    overlay[nonzero_mask] = overlay[nonzero_mask] / counter[nonzero_mask]
    blur = True # apply_blur
    alpha = 0.4
    # Apply Gaussian Blur if enabled
    if blur:
        p_size = (patch_size[0] * 0.5).astype(int) * 2 + 1
        # print("  p_size: ", p_size)
        overlay = cv2.GaussianBlur(overlay, (p_size, p_size), p_size / 3.)
    thumb_img = np.copy(meta_info['thumb_img'])
    thumb_msk = np.copy(meta_info['thumb_msk'])
    # print(f" thumb_msk: ", thumb_msk.shape)
    # print(f" thumb_msk count: ", np.unique(thumb_msk, return_counts=True))

    kernel = np.ones((3, 3), np.uint8)
    thumb_msk = cv2.erode(thumb_msk, kernel, iterations=2)
    thumb_msk[thumb_msk > 0] = 1
    mix_msk = overlay * thumb_msk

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

    ratio = np.sum(mask>0) / (np.sum(thumb_msk>0) + 1e-5)
    print(f'  {name} heatmap ratio: ', ratio)
    if ratio < meta_info['seg_ratio_thres']:
        heatmap_gray=None
    else:
        if DEBUG:
            cv2.imwrite(f"{heatmap_save_path}/{name}-blended.jpg", blended)
            # cv2.imwrite(f"{heatmap_save_path}/{name}-gray.jpg", heatmap_gray)
            # cv2.imwrite(f"{heatmap_save_path}/{name}-heatmap_masked.jpg", heatmap_masked)
            # cv2.imwrite(f"{heatmap_save_path}/{name}-thumb_msk.jpg", np.ascontiguousarray(np.array(thumb_msk)[..., ::-1]*255))
            cv2.imwrite(f"{heatmap_save_path}/{name}-thumb_img.jpg", thumb_img)
    return [heatmap_gray, ratio]


def checkWhite(image):
    # 将图像转换为灰度图（避免重复转换）
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 统计灰度值大于200的像素个数
    white_pixels = np.sum(gray > 200)
    # 计算比例
    ratio = white_pixels / gray.size
    
    return ratio > 0.75


def checkWhiteHSV(image, white_thresh=0.8):    
    # 转为 HSV，更容易区分颜色和亮度
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 提取 V 通道（亮度）
    v_channel = hsv[:, :, 2]
    
    # 设定亮度阈值，判断是否为“白色背景”
    # 可配合饱和度做更准确过滤（背景饱和度通常很低）
    white_mask = (v_channel > 200) & (hsv[:, :, 1] < 30)
    
    # 计算白色像素比例
    white_ratio = np.sum(white_mask) / white_mask.size

    return white_ratio > white_thresh  # 比如 80% 以上是白的，就认为是“空图”

class patch_loader(torch.utils.data.Dataset):
    def __init__(self, wsi, T, patchsize, datatype, reading_scale, running_scale, ratio, thumb_msk, valid_region):
        self.T = T
        self.patchlist = []
        self.datatype = datatype
        self.reading_scale = reading_scale
        self.running_scale = running_scale
        self.ratio = ratio
        self.wsi = wsi
        self.thumb_msk = thumb_msk
        self.run_patchsize = patchsize

        mw, mh = wsi.level_dimensions[0]
        mpp_x = float(wsi.mpp_x)
        mpp_y = float(wsi.mpp_y)
        print(f" mpp: {[mpp_x, mpp_y]}")
        running_mpp = 1

        obj_power = int(wsi.objective_power)
        read_lv = int(np.log(obj_power // reading_scale) / np.log(ratio))
        self.read_lv = read_lv
        scale_w, scale_h = round(wsi.level_dimensions[0][0] / wsi.level_dimensions[read_lv][0]), round(wsi.level_dimensions[0][1] / wsi.level_dimensions[read_lv][1])
        slide_mppx, slide_mppy = float(wsi.mpp_x), float(wsi.mpp_y)
        level_mppx, level_mppy = slide_mppx * scale_w, slide_mppy * scale_h

        print('========== running_mpp: ',running_mpp)
        print('level_mppy: ',level_mppy)
        self.read_mpp_patchsizes = (int(patchsize * running_mpp/level_mppx), int(patchsize *  running_mpp/level_mppy))

        print(f' read lv: {read_lv}\n self.read_mpp_patchsizes: {self.read_mpp_patchsizes}\n reading_scale: {reading_scale}\n running_scale: {running_scale}\n obj_power: {obj_power}\n ratio: {ratio}')
        rw, rh = wsi.level_dimensions[read_lv]

        # get foreground msk 
        h, w = self.thumb_msk.shape

        check_ps_x = round(self.read_mpp_patchsizes[0] * w / rw)
        check_ps_y = round(self.read_mpp_patchsizes[1] * w / rw)
        print('  check ps: ', check_ps_x, check_ps_y)
        exists = []
        print('  len regions: ', len(valid_region))
        step_x = check_ps_x // 2
        step_y = check_ps_y // 2
        step_x = max(1, check_ps_x - 1)
        step_y = max(1, check_ps_y - 1)

        print('step:', step_x, step_y)
        for region in valid_region:
            min_y, min_x, max_y, max_x = region

            # 确保 `check_ps_x, check_ps_y` 不超过当前区域大小
            if (max_y - min_y) < check_ps_y or (max_x - min_x) < check_ps_x:
                continue

            for x in range(min_x, max_x, step_x):
                for y in range(min_y, max_y, step_y):
                    x1 = x
                    x2 = min(x + check_ps_x, max_x)  # 防止超出 max_x
                    y1 = y
                    y2 = min(y + check_ps_y, max_y)  # 防止超出 max_y

                    # 如果 x2 调整后变小了，需要修正 x1，防止 x1 超过 min_x
                    x1 = max(min_x, x2 - check_ps_x)
                    y1 = max(min_y, y2 - check_ps_y)

                    if x2 >= max_x:
                        x2 = max_x
                        x1 = x2 - check_ps_x

                    tmp_msk = thumb_msk[y1:y2, x1:x2]

                    if tmp_msk.mean() > 5e-2:
                        xx1 = int(x1 * rw / w)
                        yy1 = int(y1 * rh / h)
                        ww = int(self.read_mpp_patchsizes[0])
                        hh = int(self.read_mpp_patchsizes[1])
                        # ww = int(self.read_patchsize)
                        # hh = int(self.read_patchsize)

                        if [xx1, yy1] not in exists:
                            self.patchlist.append([xx1, yy1, read_lv, ww, hh])
                            exists.append([xx1, yy1])

        self.running_mpp = running_mpp
        self.reading_mpp = level_mppx

        if len(self.patchlist) == 0: 
            print(len(self.patchlist), check_ps_x, check_ps_y, w, h, "empty patch list")
        else:
            print(len(self.patchlist), check_ps_x, check_ps_y, w, h, self.patchlist[0])

    def __getitem__(self, index):
        x, y, lv, w, h = self.patchlist[index]
        im = np.ascontiguousarray(np.array(read_data(self.wsi, x, y, lv, w, h))[..., ::-1])

        im = cv2.resize(im, (int(self.run_patchsize), int(self.run_patchsize)), cv2.INTER_CUBIC)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im_tensor = self.T(im)
        data_final = [im_tensor, x, y, lv, w, h, im]
        return tuple(data_final)

    def __len__(self):
        return len(self.patchlist)

def extract_feature(model=None, wsi_path='', datatype='', gpu='0', log_f=None, num_workers=2, batchsize = 4, meta_info={}, DEBUG=False, cooks=None, debug_save_path = '../infer/debug'):
    running_scale=10
    patchsize = 224
    device = torch.device('cuda')
    model_fg, model_fe = model
    ret_list = []
    ret_fe_list = []
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    if datatype == 'tmap': num_workers=0
    if DEBUG:
        N_samples = 10
        sample = 0
        

    cls_T = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        # constants_zoo = {
        #     'imagenet': {'mean': (0.485, 0.456, 0.406), 'std': (0.229, 0.224, 0.225)},
        #     'ctranspath': {'mean': (0.485, 0.456, 0.406), 'std': (0.229, 0.224, 0.225)},
        #     'openai_clip':{'mean': (0.48145466, 0.4578275, 0.40821073), 'std': (0.26862954, 0.26130258, 0.27577711)},
        #     'uniform': {'mean': (0.5, 0.5, 0.5), 'std': (0.5, 0.5, 0.5)}
        # }
    datatype = wsi_path.split('.')[-1]
    wsi_name = wsi_path.split('/')[-1]
    
    wsi = open_slide(wsi_path)
    # fg_lv, foreground = wsi.read_foreground()

    try:
        log_f.write(f"properties: wsi.mpp_x:{wsi.mpp_x}, wsi.mpp_y: {wsi.mpp_y}\n")
        meta_info['mpp'] = [float(wsi.mpp_x), float(wsi.mpp_y)]

    except:
        log_f.write(f"properties: wsi.mpp_x: unkown, wsi.mpp_y: unkown\n")

    thumb_msk, thumb_img, fg_lv = extract_fg(wsi, model_fg)
    print('  thumb_msk 1st: ', np.unique(thumb_msk, return_counts=True))
    num_tissue = count_tissue(thumb_msk)
    meta_info['thumb_msk'] = thumb_msk
    meta_info['fg_lv'] = fg_lv
    meta_info['thumb_img'] = thumb_img
    meta_info['num_tissue'] = num_tissue


    valid_region = get_rois(thumb_msk)

    thumb_msk_vis = np.fliplr(np.copy(thumb_msk))
    thumb_msk_vis = cv2.erode(thumb_msk_vis, (3,3), iterations=1)

    fg, counts = np.unique(thumb_msk_vis, return_counts=True)
    try:
        valid_area = np.sum(counts[np.where(fg>0)])
    except:
        valid_area = 0
    
    print(f"FG: {valid_area}, Counts: {counts} - {fg}")
    log_f.write(f"FG: {valid_area}, Counts: {counts} - {fg}\n")
    mw, mh = wsi.level_dimensions[0]
    h, w = thumb_msk.shape
    valid_area_0 = mw / w * valid_area * mw / w
    print(f'  valid_area_0: {valid_area_0}')
    log_f.write(f'valid_area_0: {valid_area_0}\n')
    meta_info['valid_area'] = valid_area
    meta_info['valid_area_0'] = valid_area_0


    level_dimensions = wsi.level_dimensions
    writing_scale = int(wsi.objective_power)
    down_pyramid_ratio = round(level_dimensions[0][0] / level_dimensions[1][0])
    print(f"  down_pyramid_ratio: {down_pyramid_ratio}\n level_dimensions: {level_dimensions}\n wsi.objective_power: {wsi.objective_power}")
    log_f.write(f"  down_pyramid_ratio: {down_pyramid_ratio}\n level_dimensions: {level_dimensions}\n wsi.objective_power: {wsi.objective_power}\n")

    meta_info['level_dimensions'] = level_dimensions
    meta_info['down_pyramid_ratio'] = down_pyramid_ratio


    reading_scale = writing_scale  # 40
    ds = 0
    while (reading_scale >= running_scale):
        reading_scale /= down_pyramid_ratio
        ds = 1
    if ds == 1:
        reading_scale *= down_pyramid_ratio
    # if wsi_path.endswith('.mrxs') or wsi_path.endswith('.svs'):
    #     reading_scale = writing_scale



    # --- oganize cls loader ---
    dataloader = patch_loader(wsi, cls_T, patchsize, datatype, reading_scale, running_scale, down_pyramid_ratio,
                            thumb_msk=thumb_msk, valid_region=valid_region)
    inference_loader = torch.utils.data.DataLoader(
        dataloader,
        batch_size=batchsize, shuffle=False, num_workers=num_workers,
        pin_memory=False
    )
    if DEBUG:
        os.makedirs((os.path.join(debug_save_path, 'samples', wsi_name)), exist_ok=True)
        os.makedirs((os.path.join(debug_save_path, 'heatmaps', wsi_name)), exist_ok=True)
    
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    interpolation = False #apply_interpolation
    overlap = True # apply_overlap
    weighting = True #apply_weighting

    vis_level = dataloader.read_lv
    scale = level_dimensions[fg_lv][0] / level_dimensions[vis_level][0]

    region_size = level_dimensions[fg_lv]  # Entire image size at the chosen level

    patch_size = dataloader.read_mpp_patchsizes
    patch_size = np.round(np.array(patch_size) * scale).astype(int)
    print(f"  FG Level: {fg_lv}\n Heatmap size: {region_size}")


    if cooks != None:
        overlay = {}
        counter = {}
        probs = {}
        for name in cooks:
            probs[name] = []
            overlay[name] = np.zeros(np.flip(region_size), dtype=float)  # Heatmap overlay
            counter[name] = np.zeros(np.flip(region_size), dtype=np.uint16)  # Count overlay

    top_k = meta_info['top_K']
    cook_heaps = defaultdict(list)  # {cook_name: heap of (score, box, feature)}

    for iter, (image, x, y, lv, w, h, ori_image) in enumerate(tqdm(inference_loader)):
        image_var = image.to(device)
        with torch.no_grad():

            output = model_fe.run_fe(image_var)
            if cooks != None:
                scores = {}
                # KFC Get!
                for name, cook in cooks.items():
                    scores[name] = cook.run_kfc(output).cpu().numpy()
                    probs[name].extend(scores[name])

            for b, cur_fe in enumerate(output):
                image_this = ori_image[b, ...].detach().numpy()
                too_white = checkWhiteHSV(image_this)
                # too_white = checkWhite(image_this)
                if too_white: continue
                
                cur_x = x[b].cpu()#.numpy()
                cur_y = y[b].cpu()#.numpy()
                cur_lv = lv[b].cpu()#.numpy()
                cur_w = w[b].cpu()#.numpy()
                cur_h = h[b].cpu()#.numpy()
                cur_fe = cur_fe.cpu()#.numpy()
                ret_list.append([cur_x, cur_y, cur_lv, cur_w, cur_h])
                ret_fe_list.append(cur_fe)

                cur_box = [cur_x, cur_y, cur_lv, cur_w, cur_h]
                cur_fe = cur_fe  # already a tensor or numpy

                if cooks is not None:
                    for name in cooks.keys():
                        score = scores[name][b]

                        heapq.heappush(cook_heaps[name], (score, cur_box, cur_fe))
                        if len(cook_heaps[name]) > top_k:
                            heapq.heappop(cook_heaps[name])

                if cook != None:
                    for name, score in scores.items():
                        coord = np.round(np.array([cur_x, cur_y]) * scale).astype(int)
                        
                        if weighting:
                            # Apply sigmoid weighting to smooth out extreme values
                            score[b] = score[b] / (1 + np.exp(-score[b]))

                        if overlap:
                            # Add overlapping region (e.g., 50% overlap)
                            overlap_factor = 0.3
                            coord = np.round(np.array([cur_x, cur_y]) * scale + np.array(patch_size) * overlap_factor).astype(int)

                        # Accumulate attention scores
                        overlay[name][coord[1]:coord[1] + patch_size[1], coord[0]:coord[0] + patch_size[0]] += min(1, score[b])
                        counter[name][coord[1]:coord[1] + patch_size[1], coord[0]:coord[0] + patch_size[0]] += 1

                if DEBUG and sample < N_samples: 
                    dx = x[b].cpu().data.numpy()
                    dy = y[b].cpu().data.numpy()
                    image_this = cv2.cvtColor(image_this, cv2.COLOR_BGR2RGB) # RGB->BGR
                    cv2.imwrite(os.path.join(debug_save_path, "samples", wsi_name)+f'/{dx}_{dy}_{patchsize}.patch.png',image_this)
                    sample += 1

    # Renderring Heatmap
    kfc_heatmaps = {}
    for name in cooks:
        K = meta_info['top_K']
        final_prob = float(np.mean(np.sort(probs[name])[-K:]))
        heatmap_save_path = os.path.join(debug_save_path, 'heatmaps', wsi_name) if DEBUG else './'
        kfc_heatmaps[name] = render(name, overlay[name], counter[name], patch_size, meta_info, DEBUG, heatmap_save_path)
        kfc_heatmaps[name].append(final_prob)
        print('  KFC Score: ', final_prob)

    print('#Fe: ', len(ret_fe_list))
    log_f.write(f'#Fe: {len(ret_fe_list)}\n')

    if len(ret_fe_list)>0:
        # np.save(os.path.join(save_path, wsi_name)+'.info.npy', ret_list)
        # np.save(os.path.join(save_path, wsi_name)+'.fe.npy', ret_fe_list)
        pass
    else:
        print("Empty Feature list.")
    torch.cuda.empty_cache()
    wsi.close()

    ret_cook_list = {}

    for name, heap in cook_heaps.items():
        # 按分数从高到低排序
        heap_sorted = sorted(heap, key=lambda x: -x[0])
        ret_cook_list[name] = [[item[1] for item in heap_sorted],  [item[2] for item in heap_sorted]]
        print(name, ': ', len(ret_cook_list[name][0]))
    # breakpoint()
    return [ret_list, ret_fe_list], meta_info, kfc_heatmaps, ret_cook_list