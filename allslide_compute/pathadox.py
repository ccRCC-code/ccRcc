import os
import logging
import torch

def py_check_license_host(lic_file_path, production_name):
    pass


def decode_mymodel(part_type, production_name):
    if part_type.lower() == 'he' or part_type == '':
        import infer_tools.load_models as load_models
        model_fg = load_models.fg_net(ckpt_path=os.path.join(os.path.dirname(__file__), 'ckpt/fg.pth'))
        print(f"Model FG loaded.")

        model_fe = load_models.fe_net(
            ckpt_path=os.path.join(os.path.dirname(__file__), 'ckpt/PO.pt'), running_scale=10)
        print(f"Model Fe loaded.")

        model_cls_binary = {}
        for name in ['bap1-v2.0', 'pbrm1-v1', 'setd2-v2.0', 'vhl-v2.0']:
            model_cls_binary[name] = load_models.cls_net(
                ckpt_path=os.path.join(os.path.dirname(__file__), f'ckpt/{name}.pth'), running_scale=10, num_classes = 2)
            print(f"Model CLS Binary [{name}] loaded.")

        kfcs = {}
        for name in ['binary']:
            kfcs[name] = load_models.kfc_net(
                ckpt_path=os.path.join(os.path.dirname(__file__), f'ckpt/kfc_{name}.pth'), running_scale=10)
            print(f"Model KFC {name} loaded.")

        return {
                "fg": model_fg, 
                "fe": model_fe, 
                "cls_binary": model_cls_binary, 
                "kfcs": kfcs, 
            }

    else:
        print('not exists part_type ', part_type)


def allslide_compute(part_type=None, model=None, wsi_path=None, datatype=None, xml_path=None, production_name=None, gpu=None, log=None, thres_cls=0.29, thres_heatmap = 0.1, json_path = None, worker_fe=1, batchsize_fe=128, seg_ratio_thres = 0.05,  version="0.0.1.1", seg_overlap=0.85, DEBUG=False, debug_path='../infer/debug/'):
    print('version: ', version)
    datatype = datatype.lower()
    if part_type.lower() == 'he' or part_type == '':
        wsi_name = wsi_path.split('/')[-1]
        err_msg = ""

        meta_info = {
            'mpp': [-1, -1], 
            'thres_cls': thres_cls, # 0.00195
            'worker_fe': worker_fe,
            'top_K': 32,
            'batchsize_fe': batchsize_fe,
            'thres_heatmap': thres_heatmap,
            'seg_ratio_thres': seg_ratio_thres, # 0.01
            'seg_overlap': seg_overlap, # 0.8
            'version': version,
            'result': [],
            'wsi_path': wsi_path,
            }

        if log is not None:
            log_f = open(log, 'a')
        print('meta_info: ', meta_info)

        # FE
        print("FE")
        from infer_tools.feature_extraction import extract_feature
        # feature: [[x, y, lv, w, h], fe]
        feature, meta_info, kfc_heatmaps, feature_by_cook = extract_feature(model=[model['fg'], model['fe']], wsi_path=wsi_path, datatype=datatype, gpu=gpu, log_f=log_f, num_workers=worker_fe, batchsize = batchsize_fe, meta_info=meta_info, DEBUG=DEBUG, cooks=model["kfcs"])

        # CLS Binary
        print("CLS Binary")
        from infer_tools.inference import infer
        for name in model['cls_binary']:
            print(wsi_name, name)
            prob_cls, pred_cls, binary_heatmap = infer(feature = feature, model=model["cls_binary"][name], meta_info=meta_info,log_f=log_f, return_heatmap=True, save_path=f'/home/mnt_shared/XJYY-Pathology/code/infer/heatmap/{wsi_name}/{name}')

    else:
        print('not exists part_type ', part_type)


if __name__ == '__main__':
    models = decode_mymodel('', '')
    print(models)
