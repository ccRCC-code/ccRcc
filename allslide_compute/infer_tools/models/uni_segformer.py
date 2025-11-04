import torch
import torch.nn as nn
import torch.nn.functional as F
from .resize_utils import resize
#
from .uni_transformer import UNITransformer
from .segformer_head import SegFormerHead
from .criterion import Criterion


class EncoderDecoder(nn.Module):
    """Encoder Decoder segmentors.
    """

    def __init__(
            self,
            img_size=(512, 512),  # (H, W)
            embed_dims=[32, 64, 160, 256],
            pretrained_uni='uni.bin',
            num_classes=2
        ):
        super(EncoderDecoder, self).__init__()
        self.encoder = UNITransformer(img_size=img_size, embed_dims=embed_dims, pretrained=pretrained_uni)
        self.decoder = SegFormerHead(in_channels=embed_dims, num_classes=num_classes)

    def forward(self, img):
        hiddens = self.encoder(img)
        output = self.decoder(hiddens)
        output = resize(
            input=output,
            size=img.shape[2:],
            mode='bilinear',
            align_corners=False
        ) # size * 4
        return output


def seg_former(num_classes, pretrained_base=None, **kwargs):
    model = EncoderDecoder(img_size=(512 ,512), embed_dims=[32, 64, 160, 256], pretrained_uni=pretrained_base, num_classes=num_classes)
    return model


class UniSegFormer(nn.Module):
    def __init__(self, num_classes, loss_name, loss_kwargs=dict(), **kwargs):
        super().__init__()
        self.loss_name = loss_name
        self.criterion = Criterion.get_criterion(loss_name, loss_kwargs)
        self.cls_criterion = Criterion.get_criterion('cross_entropy')
        self.num_classes = num_classes
        self.model = seg_former(num_classes=self.num_classes)

    def forward(self, x, gt_dict=None, mode='train', *args):
        logits = self.model(x)
        if mode == 'train':
            gt_seg = gt_dict['gt_seg']
            gt_cls = gt_dict['gt_cls']
            loss = self.criterion(logits, gt_seg)
            # cls_loss = self.cls_criterion(cls_logits, gt_cls)
            # loss_names = [self.loss_name, 'cls_cross_entropy']
            # loss_items = [loss.item(), cls_loss.item()]
            # return loss_names, loss_items, loss + 0.1 * cls_loss
            loss_names = [self.loss_name]
            loss_items = [loss.item()]
            return loss_names, loss_items, loss
        elif mode == 'eval':
            probs = logits.softmax(1)
            _, pred_seg = torch.max(probs, 1)
            # cls_probs = cls_logits.softmax(1)
            # _, pred_cls = torch.max(cls_probs, 1)

            gt_seg = gt_dict['gt_seg']
            gt_cls = gt_dict['gt_cls']
            return pred_seg.detach().cpu().numpy(), \
                   probs.detach().cpu().numpy(), \
                   gt_seg.detach().cpu().numpy(), \
                   gt_dict['image_name']
                   # pred_cls.detach().cpu().numpy().tolist(), \
                   # gt_cls.detach().cpu().numpy().tolist()

        elif mode == 'prob_detach':
            return logits.softmax(1).detach()
        elif mode == 'prob':
            return logits.softmax(1)









if __name__ == '__main__':
    device = torch.device('cuda')
    model = EncoderDecoder(img_size=(256, 256)).to(device)
    x = torch.ones(2, 3, 256, 256).to(device)
    print('Input', x.shape)
    with torch.no_grad():
        output = model(x)
    print('Output', output.shape)
