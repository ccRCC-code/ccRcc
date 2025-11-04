import numpy as np
import torch

def organize_data(feature):
    coords = []
    feat = []
    info_data, feat_data = feature
    # 遍历每行数据，提取 x, y 和 cur_fe
    for idx, row in enumerate(info_data):
        # 假设每行数据是 [x, y, lv, w, h]
        x = row[0]  # x坐标
        y = row[1]  # y坐标
        lv = row[2]  # y坐标
        w = row[3]  # y坐标
        h = row[4]  # y坐标
        cur_fe = feat_data[idx]  # cur_fe
        coords.append([x, y, lv, w, h])
        feat.append(cur_fe)

    feat = torch.stack(feat, dim=0)

    cur_data = {'input': feat, 'coords': coords}
    return cur_data


# @torch.no_grad()
def infer(feature = [], model=None, log_f=None, meta_info={}, return_heatmap=False, save_path=None, suppress_class=None, redirect_cls=None, bias=1):
    device = torch.device('cuda')
    infer_data = organize_data(feature)
    image_patches = infer_data['input'].to(device, dtype=torch.float32)
    image_patches = image_patches.unsqueeze(0)
    with torch.no_grad():
        if return_heatmap:
            coords = infer_data['coords']
            prob, pred, score = model.run_fe(image_patches, return_heatmap)
            from heatmap_tools import processHeatmapATT
            attn, _, _, _, _ = score
            score = torch.softmax(attn, dim=-1)[0].max(0)[0].cpu().numpy()
            heatmap = processHeatmapATT(score, coords, meta_info=meta_info, save_path=save_path)
            del score
            torch.cuda.empty_cache()

            return prob, pred, heatmap
        else:
            prob, pred = model.run_fe(image_patches, suppress_class=suppress_class, redirect_cls=redirect_cls, bias=bias)
            torch.cuda.empty_cache()

            return prob, pred





