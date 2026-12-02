
import cv2
import numpy as np

SRC_W, SRC_H = 720, 480   # camera resolution
CROP_TOP = 216            # Processing image to be bottom 55%
IMG_W, IMG_H = 128, 64    # network input size (width, height)


def crop_resize(bgr):
    h = bgr.shape[0]
    top = int(round(CROP_TOP * h / SRC_H))  # scaling the top boundary in case resolution is different. 
    return cv2.resize(bgr[top:], (IMG_W, IMG_H), interpolation=cv2.INTER_AREA) 


def preprocess(bgr):
    small = crop_resize(bgr)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 # Claude claims? that rescaling colors from 0 to 1.0 works more reliably. 
