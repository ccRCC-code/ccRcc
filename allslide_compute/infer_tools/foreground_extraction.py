import torch, cv2
import numpy as np
from scipy import ndimage

class FgExtract:
    def __init__(self, wsi, model):
        self.wsi = wsi
        self.model = model

    def __call__(self):
        level, thumb_img = self.wsi.read_foreground()
        thumb_msk, im_PIL = self.model.run(thumb_img)

        shapes = thumb_msk.shape
        print(f"FG Thumbmsk Size: h-{shapes[0]} w-{shapes[1]}")
        
        # image = np.ascontiguousarray(np.array(im_PIL)[..., ::-1])
        # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        # cv2.imwrite(f"./fg.jpg", image)

        if np.sum(thumb_msk) == 0:
            thumb_msk = self.ostu(np.array(thumb_img))
            print("OTSU!")

        im_array = np.array(im_PIL)
        valid_msk = cv2.cvtColor(im_array, cv2.COLOR_RGB2GRAY)
        valid_msk[valid_msk > 250] = 0
        valid_msk[valid_msk != 0] = 255
        valid_msk = ndimage.binary_fill_holes(valid_msk) * 1.
        thumb_msk = thumb_msk & valid_msk.astype(np.uint8)
        return thumb_msk, np.array(im_PIL), level

    def ostu(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret1, th1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        th1 = cv2.morphologyEx(th1.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        th1 = cv2.erode(th1, kernel)
        th1[th1 > 0] = 1.0
        return th1


def extract_fg(wsi, model_fg):
    fg_extract = FgExtract(wsi, model_fg)
    thumb_msk, thumb_img, level = fg_extract()
    torch.cuda.empty_cache()

    return thumb_msk, thumb_img, level
