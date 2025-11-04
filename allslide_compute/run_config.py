import os
import cv2
import numpy as np

class config:
    def __init__(self, production_name = 'SenseCare-Path', gpu = '0'):
        self.production_name = production_name
        self.gpu = gpu
