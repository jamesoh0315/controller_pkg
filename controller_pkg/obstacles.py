
import cv2
import numpy as np

SRC_H = 480
RED_TOP = 380            # red band = rows RED_TOP..bottom of a 480-row frame


def red_line_fraction(bgr):

    ## Detect fractions of red pixels in the image, which will be used to detect the crosswalk
    top = int(RED_TOP * bgr.shape[0] / SRC_H)
    hsv = cv2.cvtColor(bgr[top:], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h < 8) | (h > 170)) & (s > 120) & (v > 80)
    return float(red.mean())


class MotionDetector:

    ## Given that the robot is still, frame changes will occur if pedestrian crosses. Consider this motion, and wait. 
    def __init__(self, diff_threshold=25, scale=0.25):
        self.diff_threshold = diff_threshold
        self.scale = scale
        self.prev = None

    def reset(self):
        self.prev = None

    def update(self, bgr):
        small = cv2.resize(bgr, None, fx=self.scale, fy=self.scale,
                           interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY),
                                (5, 5), 0)
        if self.prev is None:
            self.prev = gray
            return 0.0
        changed = cv2.absdiff(gray, self.prev) > self.diff_threshold
        self.prev = gray
        return float(np.mean(changed))
