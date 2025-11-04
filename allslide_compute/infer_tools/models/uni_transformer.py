import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
#
# Modify: /home/zcb/anaconda3/envs/py38/lib/python3.8/site-packages/timm/models/vision_transformer.py
# import timm_models_bkup as timm_models
#
# import timm_models
from .timm_models import create_model


class UpConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv(self.upsample(x))


class UNITransformer(nn.Module):
    
    def __init__(
        self,
        img_size=(768, 768),  # (H, W)
        embed_dims=[32, 64, 160, 256],
        pretrained=None,
    ):
        super().__init__()
        # self.model = timm_models.create_model(
        #     "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5,
        #     num_classes=0, dynamic_img_size=True
        # )
        self.model = create_model(
            "vit_large_patch16_224", img_size=224, patch_size=16, init_values=1e-5,
            num_classes=0, dynamic_img_size=True
        )
        if pretrained:
            print('Load checkpoint from', pretrained)
            self.model.load_state_dict(torch.load(pretrained, map_location='cpu'), strict=True)
        self.conv1 = nn.Sequential(
            UpConvBlock(1024, 256),
            UpConvBlock(256, embed_dims[0])
        )
        self.conv2 = UpConvBlock(1024, embed_dims[1])
        self.conv3 = nn.Sequential(
            nn.Conv2d(1024, embed_dims[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(embed_dims[2]),
            nn.ReLU()
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(1024, embed_dims[3], kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dims[3]),
            nn.ReLU()
        )
        # image_info
        self.img_size = img_size
        self.feat_size = (
            img_size[0] // 16,
            img_size[1] // 16,
        )
    
    def set_image(self, image_tensor):
        bs, _, h, w = image_tensor.shape
        assert h % 16 == 0 and w % 16 == 0
        # Sliding-window inference
        sub_images = []
        offsets = []
        for i in range(0, h - 112, 112):
            for j in range(0, w - 112, 112):
                end_h = min(i + 224, h)
                end_w = min(j + 224, w)
                sub_image = image_tensor[:, None, :, end_h - 224 : end_h, end_w - 224 : end_w]
                sub_images.append(sub_image)
                #
                offsets.append(((end_h - 224) // 16, (end_w - 224) // 16))
        sub_images = torch.cat(sub_images, dim=1)  # (bs, #patches, 3, 224, 224)
        sub_images = sub_images.view(-1, 3, 224, 224)  # (bs * #patches, 3, 224, 224)
        #
        with torch.no_grad():
            self.model.eval()
            sub_feats = self.model.forward_features(sub_images) # (#feat_levels, bs * #patches, 197, 1024)
            sub_feats = sub_feats[:, :, self.model.num_prefix_tokens :].contiguous().view(-1, sub_images.shape[0], 14, 14, 1024).detach()
        sub_feats = sub_feats.permute(0, 1, 4, 2, 3)  # (#feat_levels, bs * #patches, 1024, 14, 14)
        num_feat_levels, _, num_channels, feat_h, feat_w = sub_feats.shape
        sub_feats = sub_feats.contiguous().view(num_feat_levels, bs, -1, num_channels, 14, 14)
        #
        res_feat = torch.zeros(num_feat_levels, bs, num_channels, h // 16, w // 16, device=sub_feats.device, dtype=torch.float32)
        cnt_map = torch.zeros(h // 16, w // 16, device=sub_feats.device, dtype=torch.float32)
        for off_ind, (off_y, off_x) in enumerate(offsets):
            res_feat[..., off_y : off_y + feat_h, off_x : off_x + feat_w] += sub_feats[:, :, off_ind]
            cnt_map[off_y : off_y + feat_h, off_x : off_x + feat_w] += 1
        assert cnt_map.min() > 0
        self.features = res_feat / cnt_map[None, None, None]
        return self.features

    def forward(self, x):
        '''
        Params:
            x: torch.Tensor(bs, 3, H, W)
        Output:
            seg_preds: List[torch.Tensor(bs, out_channels, H_i, W_i)]
        '''
        # features.shape = (4, bs, 1024, H // 16, W // 16)
        features = self.set_image(x)
        res = [
            self.__getattr__(f'conv{i + 1}')(features[i])
            for i in range(features.shape[0])
        ]
        return res


if __name__ == '__main__':
    device = torch.device('cuda')
    model = UNITransformer(img_size=(256, 256)).to(device)
    x = torch.ones(1, 3, 256, 256).to(device)
    with torch.no_grad():
        outputs = model(x)
    for output in outputs:
        print(output.shape)
