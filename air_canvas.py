# Air Canvas
# Draw in the air with your index finger. Your webcam tracks your hand.
#
# Gestures
#   Index finger up               draw
#   Index and middle fingers up   erase
#   Index finger folded           move without drawing
#   Thumbs up                     close the tutorial
#
# Toolbar
#   Point at a colour or Save to use it straight away.
#   Point at Home, Clear or the theme button and hold to use it.
#
# Keyboard (backup for when the camera is not working)
#   S save    C clear    H home    T light or dark theme
#   1 or 2    pick a mode on the home screen
#   R         retry the camera after an error
#   Esc       quit
#
# Run with: python air_canvas.py

import os

# Opens the Windows camera much faster, must be set before cv2 is imported
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
os.environ.setdefault("GLOG_minloglevel", "2")

import ctypes
import ctypes.wintypes
import math
import sys
import threading
import time
import urllib.request
from collections import namedtuple
from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")

# Settings
WINDOW = "Air Canvas"
W, H = 1280, 720
S = 1.0
MX = 112
BAR_H = 76
TARGET_FPS = 60
CAMERA_INDEX = 0
CAMERA_SIZE = (1280, 720)
TRACK_MAX_W = 640
CROP_MARGIN = 0.06
HOLD_SECONDS = 0.5
BRUSH = 7
ERASER_MIN_R = 34
HIRES = 2
LOST_GRACE = 0.15

PAPER_X, PAPER_Y = 24, 24
PAPER_W, PAPER_H = W - 2 * PAPER_X, H - PAPER_Y - 16
PIP_W, PIP_H = 352, 198

# Themes
THEMES = {
    "dark": dict(BG=(0, 0, 0), SURFACE=(12, 12, 12), SURFACE_2=(26, 26, 26), SURFACE_3=(64, 64, 64),
                 BORDER=(40, 40, 40), TEXT=(244, 244, 244), TEXT_2=(150, 150, 150), TEXT_3=(96, 96, 96)),
    "light": dict(BG=(246, 246, 246), SURFACE=(255, 255, 255), SURFACE_2=(236, 236, 236), SURFACE_3=(196, 196, 196),
                  BORDER=(222, 222, 222), TEXT=(18, 18, 18), TEXT_2=(100, 100, 100), TEXT_3=(150, 150, 150)),
}
THEME = "dark"
PAPER = (255, 255, 255)


def apply_theme(name):
    global THEME
    THEME = name
    globals().update(THEMES[name])


apply_theme(THEME)
SKELETON_LINE, SKELETON_JOINT = (255, 255, 255), (0, 0, 255)

INKS = [("Red", (66, 66, 232)), ("Green", (92, 184, 34)), ("Blue", (235, 125, 45)), ("Black", (30, 30, 30))]

# Hand landmarks
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))

NONE, HOVER, DRAW, ERASE = range(4)
ACTIONS = (DRAW, ERASE)
AA, SHIFT = cv2.LINE_AA, 4


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


# Drawing helpers
Sprite = namedtuple("Sprite", "pm inv w h")


def make_sprite(bgra):
    a = bgra[:, :, 3:4].astype(np.uint16)
    pm = (bgra[:, :, :3] * a // 255).astype(np.uint8)
    inv = np.repeat(255 - bgra[:, :, 3:4], 3, axis=2)
    return Sprite(pm, inv, bgra.shape[1], bgra.shape[0])


def sc(v):
    return int(round(v * S))


def _p16(c):
    return int(round(c[0] * S * 16)), int(round(c[1] * S * 16))


def circle(img, c, r, color, th=-1):
    cv2.circle(img, _p16(c), int(round(r * S * 16)), color, th if th < 0 else max(1, round(th * S)), AA, SHIFT)


def line(img, a, b, color, th=1):
    cv2.line(img, _p16(a), _p16(b), color, max(1, round(th * S)), AA, SHIFT)


def arc(img, c, r, rot, start, end, color, th):
    rr = int(round(r * S * 16))
    cv2.ellipse(img, _p16(c), (rr, rr), rot, start, end, color, max(1, round(th * S)), AA, SHIFT)


def blit(dst, spr, x, y, opacity=1.0):
    _blit_px(dst, spr, sc(x), sc(y), opacity)


def _blit_px(dst, spr, x, y, opacity=1.0):
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + spr.w, dst.shape[1]), min(y + spr.h, dst.shape[0])
    if x0 >= x1 or y0 >= y1 or opacity <= 0.01:
        return
    pm, inv = spr.pm[y0 - y:y1 - y, x0 - x:x1 - x], spr.inv[y0 - y:y1 - y, x0 - x:x1 - x]
    if opacity < 0.99:
        pm = cv2.convertScaleAbs(pm, alpha=opacity)
        inv = 255 - cv2.convertScaleAbs(255 - inv, alpha=opacity)
    roi = dst[y0:y1, x0:x1]
    roi[:] = cv2.add(cv2.multiply(roi, inv, scale=1 / 255), pm)


# Text
FONT_FILES = {
    "regular": ["segoeui.ttf", "SF-Pro-Text-Regular.otf", "DejaVuSans.ttf", "Arial.ttf"],
    "semibold": ["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"],
    "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"],
    "symbol": ["seguiemj.ttf", "seguisym.ttf", "DejaVuSans.ttf"],
}
FONT_DIRS = [os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"), "/System/Library/Fonts",
             "/Library/Fonts", "/usr/share/fonts/truetype/dejavu"]


@lru_cache(maxsize=None)
def font(size, weight="regular"):
    for name in FONT_FILES[weight] + FONT_FILES["regular"]:
        for d in FONT_DIRS:
            path = os.path.join(d, name)
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


@lru_cache(maxsize=512)
def text_sprite(text, size, color, weight="regular", tracking=0):
    f = font(sc(size), weight)
    tracking *= S
    ascent, descent = f.getmetrics()
    img = Image.new("L", (max(int(f.getlength(text) + tracking * len(text)) + 3, 1), ascent + descent + 2), 0)
    d = ImageDraw.Draw(img)
    if tracking:
        for i, ch in enumerate(text):
            d.text((1 + f.getlength(text[:i]) + tracking * i, 0), ch, font=f, fill=255)
    else:
        d.text((1, 0), text, font=f, fill=255)
    a = np.asarray(img)
    return make_sprite(np.dstack([np.full_like(a, c) for c in color] + [a]))


def put_text(dst, text, x, cy, size, color, weight="regular", align="left", opacity=1.0, tracking=0):
    spr = text_sprite(text, size, color, weight, tracking)
    x = sc(x) - (spr.w // 2 if align == "center" else spr.w if align == "right" else 0)
    _blit_px(dst, spr, x, sc(cy) - font(sc(size), weight).getmetrics()[0] + int(sc(size) * 0.36), opacity)
    return spr.w / S


def text_w(text, size, weight="regular"):
    return text_sprite(text, size, TEXT, weight).w / S


def _downsample(img, w, h):
    return np.asarray(img.resize((w, h), Image.Resampling.BOX))


# Panels, icons and masks
@lru_cache(maxsize=256)
def panel_sprite(w, h, r, fill, fill_a=255, border=None, border_w=1, border_a=255):
    w, h, r, border_w, ss = sc(w), sc(h), r * S, max(1, sc(border_w)), 3
    img = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    box = [0, 0, w * ss - 1, h * ss - 1]
    if border:
        d.rounded_rectangle(box, int(r * ss), fill=border + (border_a,))
        i = border_w * ss
        box = [i, i, w * ss - 1 - i, h * ss - 1 - i]
    d.rounded_rectangle(box, max(int(r * ss) - (border_w * ss if border else 0), 0), fill=fill + (fill_a,))
    return make_sprite(_downsample(img, w, h))


@lru_cache(maxsize=128)
def icon_sprite(name, size, color, stroke=1.75):
    size, ss = sc(size), 4
    n = size * ss
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c, w = color + (255,), int(round(stroke * S * ss))

    def line(pts):
        d.line([(x * n, y * n) for x, y in pts], fill=c, width=w, joint="curve")

    if name == "home":
        line([(0.1, 0.5), (0.5, 0.14), (0.9, 0.5)])
        line([(0.22, 0.4), (0.22, 0.88), (0.78, 0.88), (0.78, 0.4)])
    elif name == "clear":
        line([(0.12, 0.26), (0.88, 0.26)])
        line([(0.36, 0.26), (0.4, 0.12), (0.6, 0.12), (0.64, 0.26)])
        line([(0.22, 0.26), (0.28, 0.9), (0.72, 0.9), (0.78, 0.26)])
    elif name == "save":
        line([(0.5, 0.1), (0.5, 0.62)])
        line([(0.28, 0.42), (0.5, 0.64), (0.72, 0.42)])
        line([(0.12, 0.68), (0.12, 0.88), (0.88, 0.88), (0.88, 0.68)])
    elif name == "sun":
        d.ellipse([0.3 * n, 0.3 * n, 0.7 * n, 0.7 * n], outline=c, width=w)
        for k in range(8):
            a = k * math.pi / 4
            line([(0.5 + 0.32 * math.cos(a), 0.5 + 0.32 * math.sin(a)), (0.5 + 0.45 * math.cos(a), 0.5 + 0.45 * math.sin(a))])
    elif name == "moon":
        m = Image.new("L", (n, n), 0)
        md = ImageDraw.Draw(m)
        md.ellipse([0.12 * n, 0.12 * n, 0.88 * n, 0.88 * n], fill=255)
        md.ellipse([0.36 * n, -0.02 * n, 1.12 * n, 0.74 * n], fill=0)
        img.paste(Image.new("RGBA", (n, n), c), (0, 0), ImageChops.subtract(m, m.filter(ImageFilter.MinFilter(2 * w + 1))))
    return make_sprite(_downsample(img, size, size))


@lru_cache(maxsize=16)
def round_mask(w, h, r):
    w, h, ss = sc(w), sc(h), 4
    img = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(img).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], int(r * S * ss), fill=255)
    a = np.repeat(np.asarray(img.resize((w, h), Image.Resampling.BOX))[:, :, None], 3, axis=2)
    return a, 255 - a


def blend_masked(dst, src, x, y, mask, opacity=1.0):
    x, y = sc(x), sc(y)
    a, inv = mask
    if opacity < 0.99:
        a = cv2.convertScaleAbs(a, alpha=opacity)
        inv = 255 - a
    roi = dst[y:y + src.shape[0], x:x + src.shape[1]]
    roi[:] = cv2.add(cv2.multiply(roi, inv, scale=1 / 255), cv2.multiply(src, a, scale=1 / 255))


# Hand skeleton
def draw_skeleton(img, pts, scale=None, thickness=2, r=3, outline=False):
    scale = S if scale is None else scale
    p = np.round(pts * (scale * (1 << SHIFT))).astype(np.int32)
    th, rr = max(1, round(thickness * S)), int(round(r * S * 16))
    segs = [p[[a, b]] for a, b in HAND_CONNECTIONS]
    if outline:
        cv2.polylines(img, segs, False, (90, 90, 90), th + 2 * max(1, round(S)), AA, SHIFT)
    cv2.polylines(img, segs, False, SKELETON_LINE, th, AA, SHIFT)
    for q in p:
        cv2.circle(img, (int(q[0]), int(q[1])), rr, SKELETON_JOINT, -1, AA, SHIFT)


# Display setup
def set_ui_scale(scale):
    global S
    S = scale
    for f in (text_sprite, panel_sprite, icon_sprite, round_mask):
        f.cache_clear()


def set_layout(aspect):
    global W, PAPER_W, PAPER_H
    W = int(min(max(round(H * aspect), 960), 1680))
    PAPER_W, PAPER_H = W - 2 * PAPER_X, H - PAPER_Y - 16


def init_display():
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()
    u = ctypes.windll.user32
    w, h = u.GetSystemMetrics(16), u.GetSystemMetrics(17)
    set_layout(w / h)
    set_ui_scale(min(w / W, h / H))


def client_size(hwnd):
    if not hwnd:
        return None
    r = ctypes.wintypes.RECT()
    ctypes.windll.user32.GetClientRect(hwnd, ctypes.byref(r))
    return (r.right, r.bottom) if r.right > 50 and r.bottom > 50 else None


# Hand tracking
class OneEuro:
    def __init__(self, min_cutoff=0.7, beta=0.012, d_cutoff=0.5):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None

    def reset(self):
        self.x = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))

    def __call__(self, x, t):
        x = np.asarray(x, np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * ((x - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.hypot(*self.dx))
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        return self.x


class Hand:
    EXT_ON, EXT_OFF = 1.2, 1.08

    def __init__(self):
        self.tip_f, self.mid_f = OneEuro(), OneEuro()
        self.last_t = -1e9
        self.reset()

    def reset(self):
        self.gesture, self.tip, self.erase, self.pts = NONE, None, None, None
        self.thumbs_up = False
        self.ext = [False] * 4
        self._cand, self._n, self._r = None, 0, None
        self.tip_f.reset()
        self.mid_f.reset()

    def update(self, pts, t):
        if pts is None:
            self.pts, self.thumbs_up = None, False
            if self.gesture != NONE and t - self.last_t > LOST_GRACE:
                self.reset()
            return
        self.pts, self.last_t = pts, t
        self.tip = self.tip_f(pts[8], t)
        c = self.mid_f((pts[8] + pts[12]) / 2, t)
        r = max(ERASER_MIN_R, 0.85 * float(np.hypot(*(pts[8] - pts[12]))))
        self._r = r if self._r is None else self._r + 0.5 * (r - self._r)
        self.erase = (c[0], c[1], self._r)
        self._classify(pts)

    def _classify(self, p):
        wrist = p[0]
        for i, (tip, pip) in enumerate(FINGERS):
            ratio = np.hypot(*(p[tip] - wrist)) / max(np.hypot(*(p[pip] - wrist)), 1e-3)
            self.ext[i] = ratio > (self.EXT_OFF if self.ext[i] else self.EXT_ON)
        i, m, r, k = self.ext
        raw = ERASE if (i and m and not r and not k) else DRAW if (i and not m) else HOVER
        self.thumbs_up = (not any(self.ext) and p[4][1] < p[3][1] < p[2][1] and p[4][1] < p[5:, 1].min()
                          and p[2][1] - p[4][1] > 0.35 * np.hypot(*(p[9] - wrist)))
        if raw == self.gesture:
            self._n = 0
        elif raw in ACTIONS:
            self._n = self._n + 1 if raw == self._cand else 1
            self._cand = raw
            if self._n >= 2:
                self.gesture, self._n = raw, 0
            elif self.gesture in ACTIONS or self.gesture == NONE:
                self.gesture = HOVER
        else:
            self.gesture, self._n = raw, 0


# Hold to select
Target = namedtuple("Target", "id rect action kind data instant", defaults=(False,))


def _inside(rect, x, y, tol):
    return rect[0] - tol <= x <= rect[2] + tol and rect[1] - tol <= y <= rect[3] + tol


class HoldController:
    def __init__(self, duration=HOLD_SECONDS, tolerance=16, grace=LOST_GRACE, cooldown=0.4):
        self.duration, self.tol, self.grace, self.cooldown = duration, tolerance, grace, cooldown
        self.reset(0.0)

    def reset(self, now, cooldown=0.0):
        self.active, self.latched, self.start = None, None, 0.0
        self.last_seen, self.block_until = now, now + cooldown

    def update(self, targets, point, now):
        if point is None:
            if now - self.last_seen > self.grace:
                self.active = self.latched = None
            return None
        self.last_seen = now
        x, y = point
        if self.latched and not _inside(self.latched.rect, x, y, self.tol):
            self.latched = None
        if self.active and not _inside(self.active.rect, x, y, self.tol):
            self.active = None
        if self.active is None:
            if now >= self.block_until:
                for t in targets:
                    if _inside(t.rect, x, y, 0) and not (self.latched and self.latched.id == t.id):
                        if t.instant:
                            self.latched = t
                            return t
                        self.active, self.start = t, now
                        break
            return None
        if now - self.start >= self.duration:
            fired, self.active, self.latched = self.active, None, self.active
            self.block_until = now + self.cooldown
            return fired
        return None

    def progress(self, tid, now):
        if self.active and self.active.id == tid:
            return min(1.0, (now - self.start) / self.duration)
        return 0.0

    def hovered(self):
        t = self.active or self.latched
        return t.id if t else None


# Canvas and strokes
class Surface:
    def __init__(self, kind, w, h, origin=(0, 0)):
        self.kind, self.w, self.h = kind, w, h
        self.origin = np.array(origin, np.float64)
        self.clear()

    def clear(self):
        if self.kind == "paper":
            self.layers = [(np.full((sc(self.h), sc(self.w), 3), 255, np.uint8), S, None, PAPER),
                           (np.full((self.h * HIRES, self.w * HIRES, 3), 255, np.uint8), HIRES, None, PAPER)]
        else:
            self.layers = [(np.zeros((sc(self.h), sc(self.w), 3), np.uint8), S, None, (0, 0, 0)),
                           (np.full((sc(self.h), sc(self.w), 3), 255, np.uint8), S, (0, 0, 0), (255, 255, 255))]
        self.version = getattr(self, "version", 0) + 1

    def rescale(self):
        size = (sc(self.w), sc(self.h))
        if self.kind == "paper":
            _, _, ink, ec = self.layers[0]
            self.layers[0] = (cv2.resize(self.layers[1][0], size, interpolation=cv2.INTER_AREA), S, ink, ec)
        else:
            self.layers = [(cv2.resize(img, size, interpolation=cv2.INTER_LINEAR), S, ink, ec)
                           for img, _, ink, ec in self.layers]
        self.version += 1

    @property
    def ink(self):
        return self.layers[0][0]

    @property
    def inv(self):
        return self.layers[1][0]

    def _draw(self, pts, thickness, erase, color=None):
        pts = np.asarray(pts, np.float64)
        for img, s, ink, erase_color in self.layers:
            col = erase_color if erase else (ink or color)
            p = np.round((pts - self.origin) * (s * (1 << SHIFT))).astype(np.int32)
            th = max(1, int(round(thickness * s)))
            if len(p) == 1:
                cv2.circle(img, (int(p[0][0]), int(p[0][1])), max(1, th // 2) << SHIFT, col, -1, AA, SHIFT)
            else:
                cv2.polylines(img, [p], False, col, th, AA, SHIFT)
        self.version += 1

    def stroke(self, pts, color, thickness=BRUSH):
        self._draw(pts, thickness, False, color)

    def erase(self, pts, r):
        self._draw(pts, 2 * r, True)


def quad_bezier(a, c, b):
    n = int(np.clip((np.hypot(*(c - a)) + np.hypot(*(b - c))) / 3, 2, 64))
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b


class Pen:
    def __init__(self):
        self.pts, self.color = [], None

    def add(self, surface, p, color):
        p = np.asarray(p, np.float64)
        if not self.pts:
            self.color = color
            surface.stroke([p], color)
        elif np.hypot(*(p - self.pts[-1])) < 0.75:
            return
        self.pts = (self.pts + [p])[-3:]
        if len(self.pts) == 2:
            surface.stroke([self.pts[0], (self.pts[0] + self.pts[1]) / 2], self.color)
        elif len(self.pts) == 3:
            p0, p1, p2 = self.pts
            surface.stroke(quad_bezier((p0 + p1) / 2, p1, (p1 + p2) / 2), self.color)

    def end(self, surface):
        if len(self.pts) >= 2:
            surface.stroke([(self.pts[-2] + self.pts[-1]) / 2, self.pts[-1]], self.color)
        self.pts = []


class Eraser:
    def __init__(self):
        self.prev = None

    def add(self, surface, p, r):
        p = np.asarray(p, np.float64)
        surface.erase([p] if self.prev is None else [self.prev, p], r)
        self.prev = p

    def end(self):
        self.prev = None


# Camera setup
TrackResult = namedtuple("TrackResult", "seq t view pts")


class AutoLight:
    def __init__(self):
        self.gamma, self._luts = 1.0, {}

    def __call__(self, frame):
        lum = float(np.mean(cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA)))
        goal = 1.0 if lum >= 90 else min(1.0, max(0.45, math.log(110 / 255) / math.log(max(lum, 4) / 255)))
        self.gamma += 0.1 * (goal - self.gamma)
        g = round(self.gamma, 2)
        if g >= 0.98:
            return frame
        lut = self._luts.get(g)
        if lut is None:
            lut = self._luts[g] = np.clip(255 * (np.arange(256) / 255) ** g, 0, 255).astype(np.uint8)
        return cv2.LUT(frame, lut)


def open_camera():
    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
            cap.set(cv2.CAP_PROP_FPS, 60)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
        cap.release()
    return None


def ensure_model():
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return
    tmp = MODEL_PATH + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, MODEL_PATH)


# Camera and tracking threads
class Engine:
    def __init__(self):
        self.status, self.error, self.ready = "Starting", None, False
        self.latest = None
        self.cam_fps = self.track_ms = 0.0
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._frame, self._frame_t, self._frame_seq = None, 0.0, 0
        self._threads = []

    def start(self):
        self._spawn(self._run_tracker, "tracker")

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout=3)

    def _spawn(self, fn, name, *args):
        t = threading.Thread(target=fn, args=args, name=name, daemon=True)
        self._threads.append(t)
        t.start()

    def _run_capture(self, cap):
        fails, n, t0 = 0, 0, time.perf_counter()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                now = time.perf_counter()
                if not ok or frame is None:
                    fails += 1
                    if fails > 60:
                        self.error = ("Camera disconnected",
                                      "The camera stopped sending frames. Reconnect it, then press R to retry.")
                        break
                    time.sleep(0.02)
                    continue
                fails, n = 0, n + 1
                with self._cond:
                    self._frame, self._frame_t = frame, now
                    self._frame_seq += 1
                    self._cond.notify()
                if now - t0 >= 1.0:
                    self.cam_fps, n, t0 = n / (now - t0), 0, now
        finally:
            cap.release()
            with self._cond:
                self._cond.notify_all()

    def _run_tracker(self):
        try:
            self.status = "Preparing hand tracking model"
            try:
                ensure_model()
            except OSError:
                self.error = ("Hand-tracking model missing",
                              "It could not be downloaded. Check your internet connection, then press R to retry.")
                return
            self.status = "Starting camera"
            cap = open_camera()
            if cap is None:
                self.error = ("Camera unavailable",
                              "No camera could be opened. Close other apps that may be using it and check "
                              "Windows Settings > Privacy > Camera (allow desktop apps), then press R to retry.")
                return
            self._spawn(self._run_capture, "capture", cap)
            self.status = "Loading hand tracking"
            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            with vision.HandLandmarker.create_from_options(options) as landmarker:
                self._track_loop(landmarker)
        except Exception as e:
            self.error = ("Something went wrong", f"{type(e).__name__}: {e}")
        finally:
            self._stop.set()

    def _track_loop(self, landmarker):
        light, seq, last_ts, crop = AutoLight(), 0, -1, None
        while not self._stop.is_set() and self.error is None:
            with self._cond:
                self._cond.wait_for(lambda: self._frame_seq != seq or self._stop.is_set(), timeout=0.5)
                if self._frame_seq == seq or self._frame is None:
                    continue
                frame, t_cap, seq = self._frame, self._frame_t, self._frame_seq
            t0 = time.perf_counter()
            fh, fw = frame.shape[:2]
            if crop is None:
                cw = fw * (1 - 2 * CROP_MARGIN)
                ch = cw * H / W
                if ch > fh * (1 - 2 * CROP_MARGIN):
                    ch = fh * (1 - 2 * CROP_MARGIN)
                    cw = ch * W / H
                x0, y0 = int((fw - cw) / 2), int((fh - ch) / 2)
                crop = (x0, y0, x0 + int(cw), y0 + int(ch), W / int(cw))
            frame = light(cv2.flip(frame, 1))
            small = frame if fw <= TRACK_MAX_W else cv2.resize(
                frame, (TRACK_MAX_W, round(fh * TRACK_MAX_W / fw)), interpolation=cv2.INTER_AREA)
            ts = max(int(t_cap * 1000), last_ts + 1)
            last_ts = ts
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(mp_image, ts)
            x0, y0, x1, y1, scale = crop
            pts = None
            if result.hand_landmarks:
                norm = np.array([(lm.x, lm.y) for lm in result.hand_landmarks[0]], np.float64)
                pts = (norm * (fw, fh) - (x0, y0)) * scale
            view = cv2.resize(frame[y0:y1, x0:x1], (sc(W), sc(H)), interpolation=cv2.INTER_CUBIC)
            self.latest = TrackResult(seq, t_cap, view, pts)
            self.ready = True
            self.track_ms += 0.1 * ((time.perf_counter() - t0) * 1000 - self.track_ms)


# Application
class App:
    def __init__(self, engine_factory=Engine):
        self.engine_factory = engine_factory
        self.engine = engine_factory()
        self.screen = "loading"
        self.hand, self.hold = Hand(), HoldController()
        self.frame_times = []
        self.pen, self.eraser = Pen(), Eraser()
        self.paper = Surface("paper", PAPER_W, PAPER_H, (PAPER_X, PAPER_Y))
        self.overlay = Surface("overlay", W, H)
        self.color_index, self.sel_t = 0, -1.0
        self.res, self.seq = None, -1
        self.anim = {}
        self.toast_msg = None
        self.snap, self.trans_t = None, -1.0
        self.last_out = None
        self.tut_seen, self.tut_open, self.tut_close, self.thumb_t = False, None, None, None
        self.quit = False
        self._cache = {}
        self.now = time.perf_counter()
        self.hwnd, self.client, self.client_t = None, None, 0.0

        self.build_backdrop()
        self.build_masks()

        cw, ch, gap, cy0 = (W - 2 * MX - 24) // 2, 200, 24, 356
        self.home_targets = [
            Target("canvas", (MX, cy0, MX + cw, cy0 + ch), lambda: self.go("canvas"), "card",
                   ("Blank canvas", ("Draw on a white sheet,", "then save it as an image."))),
            Target("camera", (MX + cw + gap, cy0, W - MX, cy0 + ch), lambda: self.go("camera"), "card",
                   ("Draw on camera", ("Draw over the live view", "of your webcam."))),
            Target("theme", (W - MX - 44, 186, W - MX, 230), self.toggle_theme, "square", ("theme", "")),
        ]
        self.tool_targets, self.separators = [], []
        items = ([("home", "Home")], [("ink", n) for n, _ in INKS], [("clear", "Clear"), ("save", "Save")],
                 [("theme", "")])
        cell, gap, sep, pad = 48, 4, 18, 8
        total = sum(len(g) for g in items) * cell + (sum(len(g) for g in items) - len(items)) * gap + (len(items) - 1) * sep
        x, ink_i, top = (W - total) // 2, 0, 16
        self.island = (x - pad, top, x + total + pad, top + cell + 2 * pad)
        for gi, group in enumerate(items):
            if gi:
                self.separators.append(x - gap + sep // 2)
                x += sep - gap
            for kind, label in group:
                rect = (x, top + pad, x + cell, top + pad + cell)
                if kind == "ink":
                    i = ink_i
                    self.tool_targets.append(Target(f"ink{i}", rect, lambda i=i: self.set_color(i), "ink",
                                                    (i, label), instant=True))
                    ink_i += 1
                else:
                    action = {"home": lambda: self.go("home"), "clear": self.clear, "save": self.save,
                              "theme": self.toggle_theme}[kind]
                    self.tool_targets.append(Target(kind, rect, action, "icon", (kind, label), instant=kind == "save"))
                x += cell + gap
        self.warm()

    def warm(self):
        screen, tut = self.screen, self.tut_open
        for theme in [t for t in THEMES if t != THEME] + [THEME]:
            apply_theme(theme)
            self.build_backdrop()
            warm, self.tut_open = self.blank.copy(), 0.0
            self.draw_island(warm, 1.0)
            self.draw_tutorial(warm, 1.0)
            self.render_home(0.0)
            self.render_canvas(0.0)
        self.screen, self.tut_open = screen, tut
        self._cache.clear()

    def build_masks(self):
        self.pip_mask = round_mask(PIP_W, PIP_H, 8)
        self.paper_mask = round_mask(PAPER_W, PAPER_H, 10)
        self.frame_mask = round_mask(PAPER_W + 2, PAPER_H + 2, 11)

    # Actions
    def go(self, screen):
        if screen == self.screen:
            return
        self.end_strokes()
        now = self.now
        self.snap, self.trans_t = None if self.last_out is None else self.last_out.copy(), now
        self.screen = screen
        self.hold.reset(now, cooldown=0.5)
        if screen in ("canvas", "camera") and not self.tut_seen:
            self.tut_seen, self.tut_open, self.tut_close = True, now + 0.35, None

    def build_backdrop(self):
        self.blank = np.empty((sc(H), sc(W), 3), np.uint8)
        self.blank[:] = BG
        self._cache.clear()

    def rescale(self, scale):
        set_ui_scale(scale)
        self.paper.rescale()
        self.overlay.rescale()
        self.build_masks()
        self._out, self.snap = None, None
        self.warm()

    # Window
    def open_window(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.imshow(WINDOW, self.blank)
        cv2.waitKey(1)
        if sys.platform == "win32":
            self.hwnd = ctypes.windll.user32.FindWindowW(None, WINDOW)
            ctypes.windll.user32.ShowWindow(self.hwnd, 3)

    def track_window(self, now):
        size = client_size(self.hwnd)
        if size is None:
            return
        if size != self.client:
            self.client, self.client_t = size, now
            return
        scale = min(size[0] / W, size[1] / H)
        if now - self.client_t > 0.2 and abs(scale - S) > 1e-3:
            self.rescale(scale)

    def fit_client(self, frame):
        if self.client is None:
            return frame
        cw, ch = self.client
        fh, fw = frame.shape[:2]
        if fw > cw or fh > ch:
            k = min(cw / fw, ch / fh)
            frame = cv2.resize(frame, (max(1, int(fw * k)), max(1, int(fh * k))), interpolation=cv2.INTER_AREA)
            fh, fw = frame.shape[:2]
        dx, dy = cw - fw, ch - fh
        if dx or dy:
            frame = cv2.copyMakeBorder(frame, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT, value=BG)
        return frame

    # Theme
    def toggle_theme(self):
        apply_theme("light" if THEME == "dark" else "dark")
        self.snap, self.trans_t = None if self.last_out is None else self.last_out.copy(), self.now
        self.build_backdrop()

    @staticmethod
    def theme_icon():
        return "sun" if THEME == "dark" else "moon"

    @staticmethod
    def theme_label():
        return "Light mode" if THEME == "dark" else "Dark mode"

    def light_at(self, x, y):
        if self.over_island(x, y) or self.screen == "home":
            return THEME == "light"
        if self.screen == "camera":
            return False
        return self.screen != "canvas" or _inside((PAPER_X, PAPER_Y, PAPER_X + PAPER_W, PAPER_Y + PAPER_H), x, y, 0) \
            or THEME == "light"

    def over_island(self, x, y):
        return _inside(self.island, x, y, 10)

    def surface(self):
        return self.paper if self.screen == "canvas" else self.overlay

    def end_strokes(self):
        self.pen.end(self.surface())
        self.eraser.end()

    # Colour selection
    def set_color(self, i):
        self.color_index, self.sel_t = i, self.now

    # Clear canvas
    def clear(self):
        if self.screen in ("canvas", "camera"):
            self.end_strokes()
            self.surface().clear()
            self.toast("Canvas cleared")

    # Save drawing
    def save(self):
        if self.screen == "canvas":
            img = self.paper.layers[1][0].copy()
        elif self.screen == "camera" and self.res is not None:
            img = self.camera_base().copy()
        else:
            return
        n = 1
        while os.path.exists(os.path.join(HERE, f"drawing_{n}.png")):
            n += 1
        path = os.path.join(HERE, f"drawing_{n}.png")

        def write():
            ok, buf = cv2.imencode(".png", img)
            if ok:
                buf.tofile(path)
            self.toast(f"Saved {os.path.basename(path)}" if ok else "Couldn't save the drawing")
            print(f"Saved {path}" if ok else f"Failed to save {path}")

        threading.Thread(target=write, daemon=True).start()

    def toast(self, text):
        self.toast_msg = (text, self.now)

    def retry(self):
        self.engine.stop()
        self.engine = self.engine_factory()
        self.engine.start()
        self.screen, self.res, self.seq = "loading", None, -1
        self.hand.reset()

    # Per-frame update
    def targets(self):
        return self.home_targets if self.screen == "home" else self.tool_targets if self.screen in ("canvas", "camera") else []

    def pointer(self):
        return None if self.hand.gesture == NONE or self.tutorial_active() else self.hand.tip

    def tick(self, now, dt):
        self.now = now
        eng = self.engine
        if eng.error and self.screen != "error":
            self.go("error")
        elif self.screen == "loading" and eng.ready:
            self.go("home")
        res = eng.latest
        if res is not None and res.seq != self.seq:
            self.res, self.seq = res, res.seq
            self.hand.update(res.pts, res.t)
            self.apply_drawing()
        if self.tut_open is not None and self.tut_close is None and now >= self.tut_open:
            if not self.hand.thumbs_up:
                self.thumb_t = None
            elif self.thumb_t is None:
                self.thumb_t = now
            elif now - self.thumb_t >= 0.6:
                self.tut_close = now
        fired = self.hold.update(self.targets(), self.pointer(), now)
        if fired:
            fired.action()
        k = 1 - math.exp(-dt * 14)
        hovered = self.hold.hovered()
        for t in self.targets():
            v = self.anim.get(t.id, 0.0)
            self.anim[t.id] = v + k * ((1.0 if t.id == hovered else 0.0) - v)

    def apply_drawing(self):
        if self.screen not in ("canvas", "camera") or self.tutorial_active():
            return
        hand, surface = self.hand, self.surface()
        g = hand.gesture
        if g == DRAW and not self.over_island(*hand.tip):
            x, y = hand.tip
            if self.screen == "canvas":
                x = min(max(x, PAPER_X), PAPER_X + PAPER_W - 1)
                y = min(max(y, PAPER_Y), PAPER_Y + PAPER_H - 1)
            self.pen.add(surface, (x, y), INKS[self.color_index][1])
        else:
            self.pen.end(surface)
        if g == ERASE and not self.over_island(*hand.erase[:2]):
            self.eraser.add(surface, hand.erase[:2], hand.erase[2])
        else:
            self.eraser.end()

    # Screens
    def fresh(self, src):
        if getattr(self, "_out", None) is None or self._out.shape != src.shape:
            self._out = np.empty_like(src)
        np.copyto(self._out, src)
        return self._out

    def render(self, now):
        out = getattr(self, "render_" + self.screen)(now)
        self.draw_toast(out, now)
        t = (now - self.trans_t) / 0.3
        if self.snap is not None and t < 1:
            out = cv2.addWeighted(self.snap, 1 - ease(t), out, ease(t), 0)
        self.last_out = out
        return out

    def render_loading(self, now):
        out = self.fresh(self.blank)
        put_text(out, "Air Canvas", W // 2, 330, 40, TEXT, "semibold", "center", tracking=-1)
        c = (W // 2, 400)
        circle(out, c, 13, SURFACE_3, 2)
        arc(out, c, 13, (now * 320) % 360, 0, 80, TEXT, 2)
        status = self.engine.status
        put_text(out, status, W // 2, 448, 15, TEXT_2, align="center")
        if self._cache.get("status") != status:
            self._cache["status"], self._cache["status_t"] = status, now
        if now - self._cache["status_t"] > 5:
            put_text(out, "Some cameras take a few seconds to start", W // 2, 476, 13, TEXT_3, align="center")
        return out

    def render_error(self, now):
        out = self.fresh(self.blank)
        title, msg = self.engine.error or ("Error", "")
        circle(out, (W // 2, 250), 28, TEXT_2, 2)
        line(out, (W // 2, 237), (W // 2, 254), TEXT, 3)
        circle(out, (W // 2, 264), 2, TEXT)
        put_text(out, title, W // 2, 320, 30, TEXT, "semibold", "center", tracking=-1)
        y = 364
        for row in self._wrap(msg, 15, 620):
            put_text(out, row, W // 2, y, 15, TEXT_2, align="center")
            y += 26
        put_text(out, "Press R to retry  ·  Esc to quit", W // 2, y + 30, 14, TEXT_3, align="center")
        return out

    @staticmethod
    def _wrap(text, size, width):
        lines, cur = [], ""
        for word in text.split():
            test = (cur + " " + word).strip()
            if cur and font(size).getlength(test) > width:
                lines.append(cur)
                cur = word
            else:
                cur = test
        return lines + ([cur] if cur else [])

    def render_home(self, now):
        out = self.fresh(self.blank)
        put_text(out, "Air Canvas", MX - 4, 208, 68, TEXT, "bold", tracking=-2)
        line(out, (MX, 270), (W - MX, 270), BORDER, 1)
        sw = put_text(out, "Point at a card and hold", MX, 310, 17, TEXT_2)
        put_text(out, "(Hand tracking)", MX + sw + 6, 310, 17, TEXT_3)
        for t in self.home_targets:
            h = ease(self.anim.get(t.id, 0.0))
            x0, y0, x1, y1 = t.rect
            w, hh, r = x1 - x0, y1 - y0, 8
            blit(out, panel_sprite(w, hh, r, BG, 255, BORDER, 1), x0, y0)
            blit(out, panel_sprite(w, hh, r, SURFACE_2, 255, TEXT_3, 1), x0, y0, h)
            if t.kind == "square":
                blit(out, icon_sprite(self.theme_icon(), 20, TEXT), x0 + 12, y0 + 12)
                put_text(out, self.theme_label(), (x0 + x1) / 2, y1 + 20, 13, TEXT_2, "semibold", "center", h)
                continue
            cx = (x0 + x1) / 2
            put_text(out, t.data[0], cx, y0 + 70, 30, TEXT, "bold", "center", tracking=-0.5)
            for i, row in enumerate(t.data[1]):
                put_text(out, row, cx, y0 + 116 + 24 * i, 16, TEXT_2, align="center")
        if self.res is not None and self.res.pts is not None:
            draw_skeleton(out, self.res.pts, outline=THEME == "light")
        self.draw_cursor(out, now)
        return out

    def camera_base(self):
        key = (self.res.seq, self.overlay.version)
        if self._cache.get("cam_key") != key:
            view = self.res.view
            if view.shape[:2] != self.overlay.inv.shape[:2]:
                view = cv2.resize(view, self.overlay.inv.shape[1::-1])
            self._cache["cam"] = cv2.add(cv2.multiply(view, self.overlay.inv, scale=1 / 255), self.overlay.ink)
            self._cache["cam_key"] = key
        return self._cache["cam"]

    def render_camera(self, now):
        out = self.fresh(self.camera_base() if self.res is not None else self.blank)
        if self.res is not None and self.res.pts is not None:
            draw_skeleton(out, self.res.pts)
        self.draw_eraser(out, dark=False)
        self.draw_island(out, now)
        self.draw_tutorial(out, now)
        self.draw_cursor(out, now)
        return out

    def render_canvas(self, now):
        if self._cache.get("paper_ver") != self.paper.version:
            if "frame" not in self._cache:
                self._cache["frame"] = frame = self.blank.copy()
                fill = np.full((sc(PAPER_H + 2), sc(PAPER_W + 2), 3), BORDER, np.uint8)
                blend_masked(frame, fill, PAPER_X - 1, PAPER_Y - 1, self.frame_mask)
            base, ink = self._cache["frame"].copy(), self.paper.ink
            ph, pw = ink.shape[:2]
            paper = base[sc(PAPER_Y):sc(PAPER_Y) + ph, sc(PAPER_X):sc(PAPER_X) + pw]
            a, inv, r = *self.paper_mask, sc(10) + 2
            corners = [(ys, xs, paper[ys, xs].copy()) for ys in (slice(0, r), slice(ph - r, ph))
                       for xs in (slice(0, r), slice(pw - r, pw))]
            paper[:] = ink
            for ys, xs, under in corners:
                paper[ys, xs] = cv2.add(cv2.multiply(under, inv[ys, xs], scale=1 / 255),
                                        cv2.multiply(ink[ys, xs], a[ys, xs], scale=1 / 255))
            self._cache["paper"], self._cache["paper_ver"] = base, self.paper.version
        out = self.fresh(self._cache["paper"])
        self.draw_pip(out, now)
        self.draw_eraser(out, dark=True)
        self.draw_island(out, now)
        self.draw_tutorial(out, now)
        self.draw_cursor(out, now)
        return out

    # Camera preview
    def draw_pip(self, out, now):
        res = self.res
        if res is None:
            return
        key = (res.seq, self.hand.gesture == ERASE)
        if self._cache.get("pip_key") != key:
            pip = cv2.resize(res.view, (sc(PIP_W), sc(PIP_H)), interpolation=cv2.INTER_AREA)
            k = PIP_W / W
            if res.pts is not None:
                draw_skeleton(pip, res.pts, sc(PIP_W) / W, thickness=1.5, r=2)
            if self.hand.gesture == ERASE:
                ex, ey, er = self.hand.erase
                c = (ex * k, ey * k)
                circle(pip, c, er * k, (255, 255, 255), 2)
                circle(pip, c, er * k, (0, 0, 0), 1)
                circle(pip, c, 2.5, (0, 255, 255))
            self._cache["pip"], self._cache["pip_key"] = pip, key
        x, y = PAPER_X + PAPER_W - PIP_W - 16, PAPER_Y + PAPER_H - PIP_H - 16
        blend_masked(out, self._cache["pip"], x, y, self.pip_mask)

    # Toolbar
    def draw_island(self, out, now):
        x0, y0, x1, y1 = self.island
        blit(out, panel_sprite(x1 - x0, y1 - y0, 12, SURFACE, 245, BORDER, 1), x0, y0)
        cy = (y0 + y1) // 2
        for sx in self.separators:
            line(out, (sx, cy - 14), (sx, cy + 14), BORDER, 1)
        for t in self.tool_targets:
            cx, cy = (t.rect[0] + t.rect[2]) // 2, (t.rect[1] + t.rect[3]) // 2
            h = self.anim.get(t.id, 0.0)
            blit(out, panel_sprite(40, 40, 8, SURFACE_2), cx - 20, cy - 20, h)
            if t.kind == "ink":
                i, _ = t.data
                ink = INKS[i][1]
                if i == self.color_index:
                    sz = int(round(22 + 8 * ease((now - self.sel_t) / 0.25)))
                    blit(out, panel_sprite(sz, sz, sz // 4, TEXT, 0, TEXT, 1), cx - sz / 2, cy - sz / 2)
                blit(out, panel_sprite(20, 20, 5, ink, 255, tuple(int(c * 0.55 + 255 * 0.45) for c in ink), 1),
                     cx - 10, cy - 10)
            else:
                icon = self.theme_icon() if t.data[0] == "theme" else t.data[0]
                blit(out, icon_sprite(icon, 20, TEXT if h > 0.5 else TEXT_2), cx - 10, cy - 10)
            if h > 0.05:
                lab = self.theme_label() if t.data[0] == "theme" else t.data[1]
                tw = text_w(lab, 13, "semibold")
                blit(out, panel_sprite(tw + 20, 26, 6, SURFACE, 250, BORDER, 1), cx - (tw + 20) / 2, y1 + 8, h)
                put_text(out, lab, cx, y1 + 21, 13, TEXT, "semibold", "center", h)

    # Tutorial
    TUTORIAL = [("\u261D", "Draw", "Raise your index finger"),
                ("\u270C", "Erase", "Raise your index and middle fingers"),
                ("\u270A", "Move", "Fold your index finger to stop drawing"),
                ("\U0001F3A8", "Colours and save", "Point at them in the toolbar"),
                ("\u23F3", "Home, clear and theme", "Point at them and hold")]

    def tutorial_card(self):
        if "tut" not in self._cache:
            pw, ph = 480, 520
            panel = panel_sprite(pw, ph, 12, SURFACE, 255, BORDER, 1)
            img = panel.pm.copy()
            put_text(img, "How to draw", 40, 58, 32, TEXT, "bold", tracking=-1)
            ry = 124
            for glyph, title, desc in self.TUTORIAL:
                blit(img, panel_sprite(44, 44, 8, SURFACE_2), 40, ry - 22)
                put_text(img, glyph, 62, ry, 21, TEXT, "symbol", "center")
                put_text(img, title, 100, ry - 10, 16, TEXT, "semibold")
                put_text(img, desc, 100, ry + 12, 14, TEXT_2)
                ry += 62
            label = "Give a thumbs up to start"
            pill_w = int(text_w(label, 16, "semibold")) + 84
            px, py = pw // 2 - pill_w // 2, ph - 82
            blit(img, panel_sprite(pill_w, 52, 8, TEXT), px, py)
            put_text(img, "\U0001F44D", px + 34, py + 26, 19, BG, "symbol", "center")
            put_text(img, label, px + 56, py + 26, 16, BG, "semibold")
            self._cache["tut"] = Sprite(img, panel.inv, panel.w, panel.h)
        return self._cache["tut"]

    def tutorial_active(self):
        return self.tut_open is not None

    def draw_tutorial(self, out, now):
        if self.tut_open is None or now < self.tut_open:
            return
        s = ease((now - self.tut_open) / 0.4)
        if self.tut_close is not None:
            s = 1 - ease((now - self.tut_close) / 0.3)
            if s <= 0:
                self.tut_open = None
                return
        cv2.convertScaleAbs(out, out, alpha=1 - 0.6 * s)
        card = self.tutorial_card()
        blit(out, card, (W - 480) // 2, (H - 520) // 2 + 16 * (1 - s), s)
        pts = self.res.pts if self.res is not None else None
        if pts is not None:
            draw_skeleton(out, pts, outline=THEME == "light")
            if self.thumb_t is not None:
                self.draw_ring(out, pts[4], (now - self.thumb_t) / 0.6, light=False)

    # Pointer, eraser and messages
    @staticmethod
    def draw_ring(out, c, p, light):
        end = 360 * min(p, 1.0)
        circle(out, c, 20, (205, 205, 205) if light else (110, 110, 110), 1)
        if light:
            arc(out, c, 20, -90, 0, end, (20, 20, 20), 3.5)
        arc(out, c, 20, -90, 0, end, PAPER, 1.5)

    def draw_eraser(self, out, dark):
        hand = self.hand
        if hand.gesture != ERASE or self.tutorial_active():
            return
        x, y, r = (int(round(v)) for v in hand.erase)
        if dark:
            circle(out, (x, y), r, (0, 0, 0), 3)
            circle(out, (x, y), r, (255, 255, 255), 1)
        else:
            circle(out, (x, y), r, (255, 255, 255), 3)
            circle(out, (x, y), r, (0, 0, 0), 1)
            circle(out, (x, y), 4, (0, 255, 255))

    def draw_cursor(self, out, now):
        hand = self.hand
        if hand.gesture == NONE or hand.tip is None or self.tutorial_active():
            return
        x, y = hand.tip
        light = self.light_at(x, y)
        if hand.gesture != ERASE or self.screen == "home":
            circle(out, (x, y), 6, (255, 255, 255))
            circle(out, (x, y), 6, (0, 0, 0), 1)
        if self.hold.active is not None:
            self.draw_ring(out, (x, y), self.hold.progress(self.hold.active.id, now), light)

    def draw_toast(self, out, now):
        if not self.toast_msg:
            return
        text, t0 = self.toast_msg
        age = now - t0
        if age > 1.8:
            self.toast_msg = None
            return
        a = max(0.0, min(1.0, age / 0.15, (1.8 - age) / 0.35))
        y = H - 92 + int(10 * (1 - ease(age / 0.25)))
        w = int(text_w(text, 14, "semibold")) + 44
        blit(out, panel_sprite(w, 40, 8, SURFACE, 245, BORDER, 1), W // 2 - w // 2, y, a)
        put_text(out, text, W // 2, y + 20, 14, TEXT, "semibold", "center", a)

    # Keyboard controls
    def handle_key(self, key):
        if key == 27:
            self.quit = True
        elif key in (ord("s"), ord("S")):
            self.save()
        elif key in (ord("c"), ord("C")):
            self.clear()
        elif key in (ord("t"), ord("T")):
            self.toggle_theme()
        elif key in (ord("h"), ord("H")) and self.screen in ("canvas", "camera"):
            self.go("home")
        elif key in (ord("1"), ord("2")) and self.screen == "home":
            self.go("canvas" if key == ord("1") else "camera")
        elif key in (ord("r"), ord("R")) and self.screen == "error":
            self.retry()

    # Main loop
    def run(self, duration=None):
        win32 = sys.platform == "win32"
        if win32:
            ctypes.windll.winmm.timeBeginPeriod(1)
        self.engine.start()
        self.open_window()
        start = last = next_t = time.perf_counter()
        try:
            while not self.quit:
                now = time.perf_counter()
                self.track_window(now)
                self.tick(now, now - last)
                last = now
                cv2.imshow(WINDOW, self.fit_client(self.render(now)))
                key = cv2.waitKey(1) & 0xFF
                done = time.perf_counter()
                self.frame_times.append(done)
                self.handle_key(key)
                next_t = max(next_t + 1 / TARGET_FPS, done)
                while next_t - time.perf_counter() > 0.0015:
                    time.sleep(next_t - time.perf_counter() - 0.0012)
                while time.perf_counter() < next_t:
                    pass
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if duration and now - start > duration:
                    break
                if len(self.frame_times) > 20000:
                    del self.frame_times[:10000]
        finally:
            self.engine.stop()
            cv2.destroyAllWindows()
            if win32:
                ctypes.windll.winmm.timeEndPeriod(1)


# Performance report for --benchmark
def report(app, seconds):
    t = np.array(app.frame_times)
    t = t[t > t[-1] - seconds + 2] if len(t) > 2 else t
    dt = np.diff(t) * 1000
    print(f"\nFrames: {len(t)}   average FPS: {1000 / dt.mean():.1f}")
    print(f"Frame interval ms  median {np.median(dt):.2f}  p95 {np.percentile(dt, 95):.2f}  "
          f"p99 {np.percentile(dt, 99):.2f}  max {dt.max():.2f}")
    print(f"Tracker: {app.engine.track_ms:.1f} ms   camera: {app.engine.cam_fps:.1f} fps")


if __name__ == "__main__":
    bench = None
    if "--benchmark" in sys.argv:
        i = sys.argv.index("--benchmark")
        bench = float(sys.argv[i + 1]) if i + 1 < len(sys.argv) else 15.0
    init_display()
    app = App()
    app.run(duration=bench)
    if bench:
        report(app, bench)
