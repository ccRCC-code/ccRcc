import pathadox as pathadox
import run_config
import cv2
from PIL import Image
import numpy as np
import os
import warnings


# 忽略 FutureWarning 警告
warnings.filterwarnings("ignore", category=FutureWarning)

Image.MAX_IMAGE_PIXELS = None

print('DEV: LM')

production_name = 'SenseCare-Path'
part_type = 'he'

cfg = run_config.config(production_name=production_name, gpu='0')

wsi_path ='xxxxxxx/052299ed-757d-4dbf-9958-72797f3dd8d0.svs'

datatype = wsi_path.split('.')[-1]

model = pathadox.decode_mymodel(part_type=part_type, production_name=cfg.production_name)
print('Decode model success.')
print('wsi_path: ', wsi_path)

logs_path = '../infer/logs/'
os.makedirs(logs_path, exist_ok=True)
log = os.path.join(logs_path, wsi_path.split('/')[-1] + '.txt')
ret = pathadox.allslide_compute(
    part_type=part_type,
    model=model,
    batchsize_fe=512,
    thres_cls=0.5,
    wsi_path=wsi_path,
    datatype=datatype,
    production_name=cfg.production_name,
    gpu=cfg.gpu,
    log=log,
    DEBUG=True,
)
