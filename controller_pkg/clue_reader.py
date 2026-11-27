"""Clue board reader front end - competition safe (camera image only).

Plain OpenCV/numpy, no ROS, no labels, no simulator knowledge. Used by the
competition controller and by the CNN dataset scripts, so the CNN is trained
on exactly the crops it will see live.

    from controller_pkg.clue_reader import read_frame
    for board in read_frame(bgr_image):
        board.clue_id      # 1-8, from the type word printed on the board
        board.slots        # NUM_SLOTS character crops (CHAR_H x CHAR_W gray)

Pipeline per frame:
  1. find board candidates: box-shaped blue blobs with a pale panel inside;
     drop candidates nested inside another one (letters like O/D/B on a
     close-up board look like tiny boards)
  2. readability check on every candidate (size, not cut off, nothing in
     front of the banner)
  3. find the banner's 4 corners (the hole inside the blue frame) and warp it
     flat to the sim's native 600x400 banner layout
  4. identify the board by matching the type-word area against the 8 known
     type words -> clue id 1-8 (also rejects things that aren't boards)
  5. cut the value line into fixed slots (the font is monospace, so every
     character - including spaces - is exactly ADVANCE px wide)
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---- banner layout (from world_pkg clueboard_generator.py) ----------------
BANNER_W, BANNER_H = 600, 400
FONT_PATH = '/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf'
FONT_SIZE = 90
TYPE_XY = (250, 30)
VALUE_XY = (30, 250)
ADVANCE = 50.41            # every glyph (and space) is this wide at size 90
TEXT_TOP, TEXT_BOT = 20, 101   # glyph extent below the draw position
CLUE_TYPES = ['SIZE', 'VICTIM', 'CRIME', 'TIME',
              'PLACE', 'MOTIVE', 'WEAPON', 'BANDIT']   # clue id = index + 1

NUM_SLOTS = 11             # slot 11 (12th char) runs off the 600 px banner
SLOT_PAD = 4
CHAR_W, CHAR_H = 32, 48    # crop size fed to the CNN

# ---- thresholds ------------------------------------------------------------
MIN_BANNER_H = 35          # px in the camera image
MIN_BANNER_W = 55
MAX_OCCLUDED = 0.04
MIN_RING_BLUE = 0.80
MIN_ID_SCORE = 0.5         # type-word match needed to accept a board


@dataclass
class Board:
    box: tuple                 # x, y, w, h of the blue frame in the image
    readable: bool
    metrics: dict = field(default_factory=dict)
    corners: np.ndarray = None     # banner TL, TR, BR, BL in the image
    flat: np.ndarray = None        # 600x400 BGR banner
    clue_id: int = 0               # 1-8, 0 = not identified
    id_score: float = 0.0
    slots: list = field(default_factory=list)


# ---------------------------------------------------------------- step 1
def _masks(hsv):
    blue = cv2.inRange(hsv, (100, 70, 40), (135, 255, 255))
    pale = cv2.inRange(hsv, (0, 0, 70), (180, 60, 255))
    return blue, pale


def find_candidates(img):
    """Boxes of things that look like clue boards, biggest first."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue, pale = _masks(hsv)
    boxes = []
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < 600 or not 0.6 < w / h < 3.0:
            continue
        inner = pale[y + h // 6:y + h - h // 6, x + w // 6:x + w - w // 6]
        if inner.size == 0 or np.count_nonzero(inner) < 0.3 * inner.size:
            continue
        boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: -b[2] * b[3])

    def inside(a, b):     # a inside b
        return (a[0] >= b[0] and a[1] >= b[1] and
                a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3])
    kept = []
    for b in boxes:
        if not any(inside(b, k) for k in kept):
            kept.append(b)
    return kept


# ---------------------------------------------------------------- step 2
def readability(img, box):
    """Measurements of the banner inside `box` (None if no banner found)."""
    x, y, w, h = box
    H, W = img.shape[:2]
    pad = 4
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    pale = cv2.inRange(hsv, (0, 0, 70), (180, 60, 255))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(pale)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8) * 255,
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    hull_mask = np.zeros(pale.shape, np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 255)
    bx, by, bw, bh = cv2.boundingRect(hull)

    blue = cv2.inRange(hsv, (95, 40, 30), (140, 255, 255))
    red = cv2.inRange(hsv, (0, 80, 60), (12, 255, 255)) | \
        cv2.inRange(hsv, (165, 80, 60), (180, 255, 255))
    foreign = hull_mask & ~pale & ~blue & ~red
    foreign = cv2.morphologyEx(foreign, cv2.MORPH_OPEN,
                               np.ones((5, 5), np.uint8))
    occluded = np.count_nonzero(foreign) / max(np.count_nonzero(hull_mask), 1)
    ring = cv2.dilate(hull_mask, np.ones((9, 9), np.uint8)) & ~hull_mask
    ring_blue = np.count_nonzero(ring & blue) / max(np.count_nonzero(ring), 1)
    (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
    fill = cv2.contourArea(hull) / max(rw * rh, 1)
    clipped = (x0 + bx <= 1 or y0 + by <= 1 or
               x0 + bx + bw >= W - 1 or y0 + by + bh >= H - 1)
    return {'banner_h': bh, 'banner_w': bw, 'occluded': occluded,
            'ring_blue': ring_blue, 'fill': fill, 'clipped': clipped}


def is_readable(m):
    return (m is not None and m['banner_h'] >= MIN_BANNER_H and
            m['banner_w'] >= MIN_BANNER_W and
            m['occluded'] <= MAX_OCCLUDED and
            m['ring_blue'] >= MIN_RING_BLUE and
            m['fill'] >= 0.8 and not m['clipped'])


# ---------------------------------------------------------------- step 3
def _order(pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def banner_corners(img, box):
    """TL, TR, BR, BL of the banner = the hole inside the blue frame."""
    x, y, w, h = box
    H, W = img.shape[:2]
    pad = max(w, h) // 8
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    hsv = cv2.cvtColor(img[y0:min(y + h + pad, H), x0:min(x + w + pad, W)],
                       cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (95, 40, 30), (140, 255, 255))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blue)
    if n < 2:
        return None
    frame = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
             ).astype(np.uint8)
    cnts, _ = cv2.findContours(frame, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    board = np.zeros_like(frame)
    cv2.drawContours(board, cnts, -1, 1, cv2.FILLED)
    banner = cv2.morphologyEx(board & (1 - frame), cv2.MORPH_OPEN,
                              np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(banner)
    hull_area = cv2.contourArea(cv2.convexHull(np.vstack(cnts)))
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 0.3 * hull_area:
        # frame isn't a closed ring (a branch / car / hill cuts across it):
        # use the pale pixels inside the frame's convex hull instead
        board = np.zeros_like(frame)
        cv2.fillConvexPoly(board, cv2.convexHull(np.vstack(cnts)), 1)
        pale = cv2.inRange(hsv, (0, 0, 70), (180, 60, 255)) // 255
        k = max(3, (min(w, h) // 12) | 1)
        banner = cv2.morphologyEx(board & pale & (1 - frame), cv2.MORPH_CLOSE,
                                  np.ones((k, k), np.uint8)) & board
        n, lab, stats, _ = cv2.connectedComponentsWithStats(banner)
        if n < 2:
            return None
    big = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
           ).astype(np.uint8)
    cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.1, 19):
        quad = cv2.approxPolyDP(hull, eps * peri, True)
        if len(quad) == 4:
            break
    else:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return _order(quad) + np.float32([x0, y0])


def warp_banner(img, corners):
    dst = np.float32([[0, 0], [BANNER_W, 0], [BANNER_W, BANNER_H],
                      [0, BANNER_H]])
    M = cv2.getPerspectiveTransform(np.float32(corners), dst)
    return cv2.warpPerspective(img, M, (BANNER_W, BANNER_H),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- step 4
_TYPE_ROI = (TYPE_XY[1] + TEXT_TOP - 12, TYPE_XY[1] + TEXT_BOT + 12,
             TYPE_XY[0] - 20, BANNER_W)          # y0, y1, x0, x1
_type_templates = None


def _templates():
    """The 8 type words, rendered exactly like the sim draws them."""
    global _type_templates
    if _type_templates is None:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
        y0, y1, x0, x1 = _TYPE_ROI
        _type_templates = []
        for word in CLUE_TYPES:
            pil = Image.new('L', (BANNER_W, BANNER_H), 255)
            ImageDraw.Draw(pil).text(TYPE_XY, word, 0, font=font)
            t = np.array(pil)[y0:y1, x0:x1]
            _type_templates.append(cv2.GaussianBlur(t, (0, 0), 3))
    return _type_templates


def identify(flat):
    """(clue_id 1-8, match score) from the type word on a flat banner."""
    y0, y1, x0, x1 = _TYPE_ROI
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    # search +-10 px around the expected spot to absorb alignment error
    m = 10
    roi = g[max(y0 - m, 0):y1 + m, max(x0 - m, 0):min(x1 + m, BANNER_W)]
    roi = cv2.GaussianBlur(roi, (0, 0), 3)
    best, best_id = -1.0, 0
    for i, t in enumerate(_templates()):
        tt = t[:, :roi.shape[1]] if t.shape[1] > roi.shape[1] else t
        s = float(cv2.matchTemplate(roi, tt, cv2.TM_CCOEFF_NORMED).max())
        if s > best:
            best, best_id = s, i + 1
    return best_id, best


# ---------------------------------------------------------------- step 5
def slot_boxes():
    """(x0, y0, x1, y1) of every value-line slot in banner coordinates."""
    y0 = VALUE_XY[1] + TEXT_TOP - SLOT_PAD
    y1 = VALUE_XY[1] + TEXT_BOT + SLOT_PAD
    return [(int(round(VALUE_XY[0] + i * ADVANCE)), y0,
             int(round(VALUE_XY[0] + (i + 1) * ADVANCE)), y1)
            for i in range(NUM_SLOTS)]


def cut_slots(flat):
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    return [cv2.resize(g[y0:y1, x0:x1], (CHAR_W, CHAR_H),
                       interpolation=cv2.INTER_AREA)
            for x0, y0, x1, y1 in slot_boxes()]


# ---------------------------------------------------------------- all
def read_frame(img, only_readable=True):
    """Every board in the frame, readable ones fully processed."""
    boards = []
    for box in find_candidates(img):
        m = readability(img, box)
        b = Board(box=box, readable=is_readable(m), metrics=m or {})
        if b.readable:
            b.corners = banner_corners(img, box)
            if b.corners is None:
                b.readable = False
            else:
                b.flat = warp_banner(img, b.corners)
                b.clue_id, b.id_score = identify(b.flat)
                if b.id_score < MIN_ID_SCORE:
                    b.readable, b.clue_id = False, 0
                else:
                    b.slots = cut_slots(b.flat)
        if b.readable or not only_readable:
            boards.append(b)
    return boards


def debug_view(img, boards):
    """Camera image with every board drawn and labelled (for a debug window)."""
    out = img.copy()
    for b in boards:
        x, y, w, h = b.box
        color = (0, 200, 0) if b.readable else (0, 0, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        if b.corners is not None:
            cv2.polylines(out, [b.corners.astype(np.int32)], True,
                          (255, 255, 0), 1)
        label = (f'{b.clue_id}:{CLUE_TYPES[b.clue_id - 1]} {b.id_score:.2f}'
                 if b.clue_id else 'unreadable')
        cv2.putText(out, label, (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out


# ---------------------------------------------------------------- CNN
def default_model_dir():
    """models/ installed with the package (falls back to the source tree)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        d = Path(get_package_share_directory('controller_pkg')) / 'models'
        if (d / 'char_cnn.onnx').exists():
            return d
    except Exception:
        pass
    return Path(__file__).resolve().parent.parent / 'models'


class CharClassifier:
    """The trained character CNN (ONNX) run with plain OpenCV - no torch.

    Trained by ~/cnn_trainer/train_cnn.py; must use the same preprocess().
    """

    def __init__(self, model_dir=None):
        d = Path(model_dir) if model_dir else default_model_dir()
        self.net = cv2.dnn.readNetFromONNX(str(d / 'char_cnn.onnx'))
        self.classes = (d / 'classes.txt').read_text().split()

    @staticmethod
    def preprocess(gray):
        x = gray.astype(np.float32)
        return (x - x.mean()) / (x.std() + 8.0)

    def classify(self, slots):
        """Slot crops -> (labels, confidences). Label 'blank' = no character."""
        x = np.stack([self.preprocess(s) for s in slots])[:, None]
        self.net.setInput(x)
        logits = self.net.forward()
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs = e / e.sum(1, keepdims=True)
        idx = probs.argmax(1)
        return [self.classes[i] for i in idx], probs.max(1), probs

    def read(self, board, min_conf=0.0):
        """Board -> clue string (spaces/blanks dropped; low-confidence = '?')."""
        labels, conf, _ = self.classify(board.slots)
        return ''.join('?' if c < min_conf else ('' if lab == 'blank' else lab)
                       for lab, c in zip(labels, conf))


if __name__ == '__main__':
    import sys
    clf = CharClassifier()
    for p in sys.argv[1:]:
        im = cv2.imread(p)
        for b in read_frame(im, only_readable=False):
            text = clf.read(b) if b.readable else ''
            print(Path(p).name, b.box, 'readable' if b.readable else '-',
                  b.clue_id, round(b.id_score, 2), text)
