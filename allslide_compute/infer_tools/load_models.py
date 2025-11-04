import torchvision.transforms as transforms
import torch
import cv2
import numpy as np


class fg_net:
    def __init__(self, ckpt_path=None, device=torch.device('cuda')):
        import models.fg as fg
        model = fg.__dict__.get('foreground_seg')()
        model = torch.nn.DataParallel(model)
        model = model.to(device)
        model.load_state_dict(torch.load(ckpt_path))
        model.eval()
        self.model = model
        self.device = device
        self.t = transforms.Compose([transforms.ToTensor()])

    def run(self, im_PIL):
        w, h = im_PIL.size
        im_PIL_ = im_PIL.resize((512, 512))
        timg = self.t(im_PIL_)
        timg = torch.unsqueeze(timg, dim=0).to(self.device)
        pred, _ = self.model(timg)
        pred = torch.squeeze(pred)
        pred = torch.argmax(pred, 0)
        pred = pred.data.cpu().numpy().astype(np.uint8)
        pred = cv2.resize(pred, (w, h), cv2.INTER_NEAREST)
        return pred, im_PIL



class fe_net:
    def __init__(self, running_scale=10., device=torch.device('cuda'), ckpt_path=None,):
        self.running_scale = running_scale
        print(ckpt_path)
        self.fe_model = torch.jit.load(ckpt_path)
        self.device = device

    def run_fe(self, im_tensor):
        output_fe = self.fe_model(im_tensor)

        return output_fe

class kfc_net:
    def __init__(self, running_scale=10., device=torch.device('cuda'), ckpt_path=None,):
        self.running_scale = running_scale
        from models.kfc import FCClassifier
        kfc_model = FCClassifier()
        state_dict = torch.load(ckpt_path)
        kfc_model.load_state_dict(state_dict)
        kfc_model.to(device)
        kfc_model.eval()
        self.device = device
        self.kfc_model = kfc_model

    def run_kfc(self, feats):
        outputs = self.kfc_model(feats)
        probs = torch.sigmoid(outputs.squeeze(1))
        # preds = (probs > 0.9).int()
        return probs


class cls_net:
    def __init__(self, running_scale=10., device=torch.device('cuda'), ckpt_path=None, num_classes = 2):
        self.running_scale = running_scale
        from models.architecture.transformer import AttnMIL6 as AttnMIL
        milnet = AttnMIL(n_class=num_classes)

        try:
            milnet.load_state_dict(torch.load(ckpt_path))
        except:
            try:
                checkpoint = torch.load(ckpt_path, map_location="cpu")
                # 取出真正的权重部分
                state_dict = checkpoint.get("model", checkpoint)
                milnet.load_state_dict(state_dict, strict=True)
            except:
                checkpoint = torch.load(ckpt_path)
                from collections import OrderedDict
                new_state_dict = OrderedDict()
                for k, v in checkpoint.items():
                    if k.startswith("module."):
                        new_key = k[7:]
                    else:
                        new_key = k
                    new_state_dict[new_key] = v
                milnet.load_state_dict(new_state_dict, strict=True)
        milnet.to(device)
        milnet.eval()

        self.model_cls = milnet
        self.device = device

    def run_fe(self, im_tensor, return_heatmap=False, suppress_class=None, redirect_cls=None, bias=1):
        # sub_preds, slide_preds, attn
        if return_heatmap:
            _, slide_preds, attn = self.model_cls(im_tensor, use_attention_mask=False)
            prob = torch.softmax(slide_preds, dim=-1)
            pred = torch.argmax(prob, dim=-1)
            return prob.cpu().detach().numpy(), pred.cpu().detach().numpy(), attn
        else:
            _, slide_preds, _ = self.model_cls(im_tensor, use_attention_mask=False)

            def bias_toward_class(logits, suppress_cls, redirect_cls, bias):
                logits = logits.clone()
                logits[:, suppress_cls] += bias       # bias 为负数，抑制
                logits[:, redirect_cls] -= bias / 2   # 提升 redirect 类
                probs = torch.softmax(logits, dim=-1)
                return probs, probs.argmax(dim=-1)
            prob, pred = bias_toward_class(slide_preds, suppress_class, redirect_cls, bias)
            # slide_preds[:, suppress_class] *= alpha
            # prob = torch.softmax(slide_preds, dim=-1)

            # pred = torch.argmax(prob, dim=-1)
            return prob.cpu().detach().numpy(), pred.cpu().detach().numpy()


class seg_net:
    def __init__(self, running_scale=10., device=torch.device('cuda'),
                 ckpt_path=None):

        # from models.mobilenet_seg import mobilenetv3_large_seg
        # seg_model = mobilenetv3_large_seg()
        
        from models.dla_up_seg import dla18up
        seg_model = dla18up(num_classes=4)
        
        seg_model = torch.nn.DataParallel(seg_model)
        try:
            seg_model.load_state_dict(torch.load(ckpt_path), strict=True)
        except:
            checkpoint = torch.load(ckpt_path)
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in checkpoint['state_dict'].items():
                name = "module."+k[6:]
                new_state_dict[name] = v
            seg_model.load_state_dict(new_state_dict, strict=True)
        seg_model = seg_model.to(device)

        seg_model.eval()
        self.seg_model = seg_model
        self.running_scale = running_scale
        self.device = device

    def run_seg(self, im_tensor):
        f1, cls = self.seg_model(im_tensor)
        b, c, _, _ = im_tensor.size()
        
        pred_seg = f1.softmax(1)

        return pred_seg  # b 4 2048 2048


class seg_net_uni:
    def __init__(self, running_scale=10., device=torch.device('cuda'),
                 ckpt_path=None):

        from models.uni_segformer import seg_former
        seg_model = seg_former(num_classes=4)
        print("Using SegFormer")
        seg_model = torch.nn.DataParallel(seg_model)
        try:
            seg_model.load_state_dict(torch.load(ckpt_path), strict=True)
        except:
            checkpoint = torch.load(ckpt_path)
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in checkpoint['state_dict'].items():
                name = "module."+k[6:]
                new_state_dict[name] = v
            seg_model.load_state_dict(new_state_dict, strict=True)
        seg_model = seg_model.to(device)

        seg_model.eval()
        self.seg_model = seg_model
        self.running_scale = running_scale
        self.device = device

    def run_seg(self, im_tensor):
        logits = self.seg_model(im_tensor)
        b, c, _, _ = im_tensor.size()
        
        pred_seg = logits.softmax(1)

        return pred_seg  # b 4 2048 2048

