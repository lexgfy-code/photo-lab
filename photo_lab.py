# -*- coding: utf-8 -*-
"""
照片调整台（对照 Photoshop 的做法）
左边看照片，右边拉滑块。每一个滑块都对应 PS 里的一个命令，
拉的时候你能看见画面怎么变，就等于在学 PS 的调整层。

五种模式：
    人像照    —— 磨皮、肤色、五官提亮、柔光
    风景照    —— 去灰、清晰度、蓝天、绿植、HDR
    抠图      —— 认出主体，换底色（蓝底/红底/透明）
    老照片修复 —— 去脏点划痕、去黄、明暗恢复（纯算法，不用模型）
    黑白上色  —— 用 siggraph17 模型给黑白照按内容配色

调好之后点「保存成图」，按原始分辨率出图。
"""
import os
import sys
import json
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk, ImageFilter

BASE = os.path.dirname(os.path.abspath(__file__))
PRESET_DIR = os.path.join(BASE, "预设")

# ---------------------------------------------------------------- 图像运算

def to_f(img):
    return np.asarray(img.convert("RGB"), np.float32) / 255.0


def to_img(a):
    return Image.fromarray(np.clip(a * 255.0, 0, 255).astype(np.uint8))


def luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def blur(a, radius):
    if radius <= 0:
        return a
    im = to_img(a).filter(ImageFilter.GaussianBlur(radius))
    return to_f(im)


def hsv_parts(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.max(a, axis=2)
    mn = np.min(a, axis=2)
    d = mx - mn + 1e-6
    h = np.zeros_like(mx)
    m = (mx == r)
    h[m] = ((g - b) / d)[m] % 6
    m = (mx == g) & (mx != r)
    h[m] = ((b - r) / d + 2)[m]
    m = (mx == b) & (mx != r) & (mx != g)
    h[m] = ((r - g) / d + 4)[m]
    h = h * 60.0                      # 0-360 度
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    return h, s, mx


def skin_mask(a):
    """按色相取肤色（PS 里相当于用「色彩范围」＋容差选肤色）。

    只看"红就选"会把红衣服也算进来，所以必须卡住色相：
    肤色在 8~42 度之间（偏橙），饱和度不能太高，太艳的是衣服。
    """
    h, s, v = hsv_parts(a)
    m = (h >= 8) & (h <= 42) & (s >= 0.10) & (s <= 0.62) & (v >= 0.22)
    m = m.astype(np.float32)
    # 边界大幅羽化：PS 里相当于给蒙版加 40~60 像素高斯模糊，
    # 蒙版不羽化，磨皮就会一块一块地花。
    m = blur(np.repeat(m[..., None], 3, axis=2), max(3.0, min(a.shape[:2]) * 0.02))[..., 0]
    return np.clip(m, 0, 1)


def gray_mask_for_hue(a, kind):
    """蓝天 / 绿植的粗略选区。"""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.max(a, axis=2) + 1e-6
    mn = np.min(a, axis=2)
    sat = (mx - mn) / mx
    if kind == "blue":
        m = (b > r) & (b > g) & (sat > 0.15)
    else:
        m = (g > r) & (g > b) & (sat > 0.12)
    m = m.astype(np.float32)
    m = blur(np.repeat(m[..., None], 3, axis=2), max(2, min(a.shape[:2]) * 0.005))[..., 0]
    return np.clip(m, 0, 1)


def apply_all(a, p, scale=1.0):
    """按 PS 的调整顺序走一遍：曝光 → 白平衡 → 明暗 → 对比 → 颜色 → 细节 → 局部。"""
    x = a.copy()
    h, w = x.shape[:2]
    short = min(h, w)
    sk = None

    # 1 曝光（PS：曝光度）
    if p["exposure"]:
        x = x * (2.0 ** p["exposure"])

    # 2 白平衡（PS：Camera Raw 色温 / 色调）
    if p["temp"] or p["tint"]:
        x[..., 0] *= (1 + p["temp"] * 0.28)
        x[..., 2] *= (1 - p["temp"] * 0.28)
        x[..., 1] *= (1 + p["tint"] * 0.18)
    x = np.clip(x, 0, 4)

    # 3 高光 / 阴影 / 白色 / 黑色（PS：Camera Raw 的四个明暗滑块）
    L = luma(x)
    if p["shadows"]:
        x = x + p["shadows"] * 0.45 * ((1 - L) ** 2)[..., None]
    if p["highlights"]:
        x = x + p["highlights"] * 0.45 * (L ** 2)[..., None]
    L = luma(x)
    if p["whites"]:
        x = x + p["whites"] * 0.35 * np.clip((L - 0.72) / 0.28, 0, 1)[..., None]
    if p["blacks"]:
        x = x + p["blacks"] * 0.35 * np.clip((0.28 - L) / 0.28, 0, 1)[..., None]

    # 4 对比度（PS：亮度/对比度，用线性拉，避免死黑死白）
    if p["contrast"]:
        x = (x - 0.5) * (1 + p["contrast"]) + 0.5

    # 5 去灰（PS：色阶自动 + 轻微对比，风景常用）
    if p.get("dehaze", 0) > 0:
        k = float(p["dehaze"])
        lo = np.percentile(x, 0.6)
        hi = np.percentile(x, 99.4)
        if hi - lo > 0.02:
            stretched = np.clip((x - lo) / (hi - lo), 0, 1)
            x = x * (1 - k) + stretched * k

    # 6 自然饱和度 / 饱和度（PS：色相/饱和度 里的两个）
    L = luma(x)[..., None]
    if p["vibrance"]:
        mx = np.max(x, axis=2, keepdims=True)
        mn = np.min(x, axis=2, keepdims=True)
        sat = np.clip((mx - mn) / (mx + 1e-6), 0, 1)
        f = p["vibrance"] * (1 - sat)
        x = L + (x - L) * (1 + f)
    if p["saturation"]:
        x = L + (x - L) * (1 + p["saturation"])

    # 7 蓝天 / 绿植单独加（PS：可选颜色）
    if p.get("blue", 0):
        m = gray_mask_for_hue(x, "blue")[..., None]
        x = x + (x - luma(x)[..., None]) * p["blue"] * m
        x = x * (1 - 0.12 * p["blue"] * m)
    if p.get("green", 0):
        m = gray_mask_for_hue(x, "green")[..., None]
        x = x + (x - luma(x)[..., None]) * p["green"] * m

    x = np.clip(x, 0, 1)

    # 8 清晰度（PS：Camera Raw 的「清晰度」，大半径局部对比）
    if p["clarity"]:
        r = max(6.0, short * 0.012) * scale
        low = blur(x, r)
        x = x + (x - low) * p["clarity"]

    # 9 磨皮（PS：人像常用的「表面模糊」+ 蒙版）
    if p.get("smooth", 0) > 0:
        sk = skin_mask(x)
        r = max(3.0, short * 0.006) * scale
        soft = blur(x, r)
        # 保留皮肤纹理，不然会变成塑料脸
        tex = x - blur(x, max(1.0, r * 0.35))
        soft = soft + tex * 0.25
        k = (p["smooth"] * sk)[..., None]
        x = x * (1 - k) + soft * k

    # 10 肤色提亮（PS：减淡工具刷脸）
    if p.get("skin_light", 0):
        if sk is None:
            sk = skin_mask(x)
        x = x + (p["skin_light"] * 0.30 * sk)[..., None]

    # 11 五官提亮：眼白、牙齿（PS：减淡工具只刷"亮且不是皮肤"的地方）
    if p.get("feature_light", 0):
        L = luma(x)
        if sk is None:
            sk = skin_mask(x)
        m = np.clip((L - 0.72) / 0.22, 0, 1) * np.clip(1 - sk * 3.0, 0, 1)
        x = x + (p["feature_light"] * 0.20 * m)[..., None]

    # 12 柔光（PS：盖印图层 + 高斯模糊 + 滤色，做发丝光）
    if p.get("glow", 0):
        L = luma(x)[..., None]
        g = blur(np.clip(x - 0.55, 0, 1) * 3.0, max(8.0, short * 0.03) * scale)
        x = 1 - (1 - x) * (1 - g * p["glow"] * 0.8)

    # 13 降噪（PS：减少杂色，只压暗部噪点）—— 必须在锐化之前
    if p.get("denoise", 0):
        L = luma(x)[..., None]
        soft = blur(x, max(1.0, short * 0.0022) * scale)
        k = p["denoise"] * np.clip(1 - L * 2.4, 0, 1)
        x = x * (1 - k) + soft * k

    # 14 锐化（PS：USM 锐化）
    if p["sharpen"]:
        r = max(1.0, short * 0.0016) * scale
        low = blur(x, r)
        x = x + (x - low) * p["sharpen"] * 2.0

    # 15 暗角（PS：镜头校正里的晕影）
    if p.get("vignette", 0):
        yy = np.linspace(-1, 1, h)[:, None] ** 2
        xx = np.linspace(-1, 1, w)[None, :] ** 2
        d = np.sqrt(xx + yy) / 1.414
        v = 1 - p["vignette"] * np.clip((d - 0.35) / 0.65, 0, 1) ** 1.6
        x = x * v[..., None]

    return np.clip(x, 0, 1)


# ---------------------------------------------------------------- 抠图

MODEL_DIR = os.path.join(BASE, "models")
_sess = None
_sess_name = ""
_spec = None

# 文件名 → (输入边长, 均值, 标准差, 输出是否需要 min-max 归一化)
MODEL_SPECS = [
    ("rmbg14.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False),
    ("rmbg14_quant.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False),
    ("rmbg14_fp16.onnx", 1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False),
    ("isnet-general-use.onnx", 1024, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True),
    ("u2net.onnx", 320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True),
    ("u2netp.onnx", 320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True),
]


def get_session():
    """载入抠图模型：优先 RMBG-1.4（抠人像最准），其次 u2net。"""
    global _sess, _sess_name, _spec
    if _sess is not None:
        return _sess, _spec
    import onnxruntime as ort
    for spec in MODEL_SPECS:
        p = os.path.join(MODEL_DIR, spec[0])
        if os.path.exists(p) and os.path.getsize(p) > 1_000_000:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            _sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
            _spec = spec
            _sess_name = spec[0]
            return _sess, spec
    raise FileNotFoundError("models 文件夹里没有抠图模型（rmbg14.onnx 或 u2net.onnx）")


def cutout_mask(a):
    """认出主体，返回 0~1 的蒙版（1＝主体，0＝背景）。"""
    sess, (name, size, mean, std, need_norm) = get_session()
    h, w = a.shape[:2]
    small = np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
                       .resize((size, size), Image.BILINEAR), np.float32) / 255.0
    mean = np.array(mean, np.float32)
    std = np.array(std, np.float32)
    x = ((small - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    iname = sess.get_inputs()[0].name
    outs = sess.run(None, {iname: x})
    m = np.asarray(outs[0], np.float32)
    m = m.reshape(m.shape[-2], m.shape[-1])
    if need_norm:
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    else:
        m = np.clip(m, 0, 1)
    m8 = Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(m8, np.float32) / 255.0


def clean_mask(m, keep_ratio=0.12):
    """去掉零星的小碎块（比如前面飘的一根绳、背景上的一个亮点）。

    只保留面积最大的那一块，以及不小于它 12% 的块——人的身体、抱着的包不会被误删。
    """
    import cv2
    hard = (m > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
    if n <= 2:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = float(areas.max())
    keep = np.zeros(n, np.uint8)
    for i, ar in enumerate(areas, start=1):
        if ar >= big * keep_ratio:
            keep[i] = 1
    return m * keep[lab].astype(np.float32)


def refine_mask(m, shrink_px=0.0, feather_px=1.0):
    """边缘收缩/外扩 + 羽化，等于 PS 里「选择并遮住」的两个滑块。"""
    import cv2
    m8 = np.clip(m * 255, 0, 255).astype(np.uint8)
    k = int(round(abs(shrink_px)))
    if k > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        m8 = cv2.erode(m8, kernel) if shrink_px > 0 else cv2.dilate(m8, kernel)
    if feather_px > 0.3:
        m8 = np.clip(cv2.GaussianBlur(m8.astype(np.float32), (0, 0), float(feather_px)), 0, 255).astype(np.uint8)
    return m8.astype(np.float32) / 255.0


def checkerboard(w, h, cell=18):
    """透明背景用的小格子，方便看清哪儿是真透明。"""
    yy = (np.arange(h) // cell)[:, None]
    xx = (np.arange(w) // cell)[None, :]
    m = ((yy + xx) % 2 == 0).astype(np.float32)
    v = 0.72 + m * 0.12
    return np.repeat(v[..., None], 3, axis=2)


def compose_cutout(a, alpha, bg):
    """把主体贴到指定底色上；bg='trans' 就是透明。"""
    al = alpha[..., None]
    if bg == "trans":
        base = checkerboard(a.shape[1], a.shape[0])
        out = a * al + base * (1 - al)
        return out, np.clip(alpha, 0, 1)
    color = {"white": (1, 1, 1), "blue": (0.36, 0.55, 0.85),
             "red": (0.85, 0.22, 0.22), "gray": (0.85, 0.85, 0.85)}.get(bg, (1, 1, 1))
    base = np.zeros_like(a) + np.array(color, np.float32)
    return a * al + base * (1 - al), np.clip(alpha, 0, 1)


# ---------------------------------------------------------------- 手工修边（画笔）

def brush_dot(layer, cx, cy, r):
    """在一个图层上盖一个软边圆点（等于 PS 里用柔边画笔涂蒙版）。"""
    h, w = layer.shape
    r = max(1.0, float(r))
    x0 = max(0, int(cx - r - 1)); x1 = min(w, int(cx + r + 2))
    y0 = max(0, int(cy - r - 1)); y1 = min(h, int(cy + r + 2))
    if x1 <= x0 or y1 <= y0:
        return
    yy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
    xx = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
    dist = np.sqrt(xx * xx + yy * yy)
    edge = max(1.0, r * 0.4)                 # 边软一点，接缝才不硬
    wgt = np.clip((r - dist) / edge, 0.0, 1.0)
    sub = layer[y0:y1, x0:x1]
    np.maximum(sub, wgt, out=sub)


def brush_layers(strokes, shape, k=1.0):
    """把笔迹重建成「加」「减」两张图层；k 是相对预览的放大倍数。"""
    h, w = shape
    add = np.zeros((h, w), np.float32)
    sub = np.zeros((h, w), np.float32)
    for g in strokes:
        layer = add if g["val"] > 0 else sub
        r = g["r"] * k
        for (x, y) in g["pts"]:
            brush_dot(layer, x * k, y * k, r)
    return add, sub


def apply_brush(base, add=None, sub=None):
    """把手工加减叠到自动蒙版上：加＝把 0 的地方补成 1，减＝把 1 的地方抠成 0。"""
    m = np.clip(base, 0, 1)
    if add is not None:
        m = m + add * (1.0 - m)
    if sub is not None:
        m = m - sub * m
    return np.clip(m, 0, 1)


# ---------------------------------------------------------------- 老照片修复

def _keep_small(m, strength):
    """只留下面积小的块：脏点、霉斑的尺寸远小于五官和建筑，
    面积大的块是画面内容，一律不动。"""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    h, w = m.shape
    lim = max(24.0, (min(h, w) * 0.02) ** 2 * strength)
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
    ok = areas <= lim
    ok[0] = False
    return ok[lab].astype(np.uint8)


def _keep_thin(m, strength):
    """只留下细长的块：划痕是一条线，方头方脑的块多半是真正的轮廓。"""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    bw = stats[:, cv2.CC_STAT_WIDTH].astype(np.float32)
    bh = stats[:, cv2.CC_STAT_HEIGHT].astype(np.float32)
    ar = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
    fill = ar / np.maximum(bw * bh, 1.0)
    long_side = np.maximum(bw, bh)
    short_side = np.minimum(bw, bh)
    # 只认 1~2 像素粗的细线：真实画面里的绳子、栏杆、窗户条都比这个粗
    ok = (long_side >= 15) & (short_side <= max(2.0, 3.0 * (1.3 - strength))) & (fill < 0.5)
    ok[0] = False
    return ok[lab].astype(np.uint8)


def restore_damage(a8, dust, scratch, patch):
    """PS：污点修复画笔 / 修补工具 / 内容识别填充。

    思路和 PS 一样：先把"不属于这张照片的东西"（灰尘点、霉斑、细划痕）
    找出来变成选区，再用周围的像素把它补上。找的时候只认小面积和细长条，
    人的轮廓、房檐、字迹面积太大或太方，不会被误伤。
    """
    import cv2
    h, w = a8.shape[:2]
    gray = cv2.cvtColor(a8, cv2.COLOR_RGB2GRAY)
    mask = np.zeros((h, w), np.uint8)

    # 只在"平坦的地方"动手：灰尘、霉点都是落在光滑的相纸或天空上，
    # 窗框、栏杆、衣服纹理这些地方本身起伏就大，一律放过，不然会把画面内容补掉。
    gf = gray.astype(np.float32)
    mean = cv2.blur(gf, (9, 9))
    var = cv2.blur(gf * gf, (9, 9)) - mean * mean
    sd = np.sqrt(np.maximum(var, 0))
    flat = (sd < (5.0 + 5.0 * max(dust, scratch))).astype(np.uint8)

    if dust > 0:
        res = cv2.absdiff(gray, cv2.medianBlur(gray, 5)).astype(np.float32)
        t = int(round(7 + 14 * dust))
        # 三条一起卡：比阈值高、比这一小片本身的起伏突出、还要比 15×15 邻域"孤立"
        # 皮肤颗粒、胶片颗粒是成片的，孤立性过不了关，脸就不会被补花。
        thr = np.maximum(float(t), 2.0 * sd)
        env = cv2.blur(res, (15, 15))
        m = ((res > thr) & (res > 2.2 * np.maximum(env, 1.5)) & (res < 135)).astype(np.uint8) * flat
        mask |= _keep_small(m, dust)

    if scratch > 0:
        res = cv2.absdiff(gray, cv2.medianBlur(gray, 7))
        t = int(round(5 + 12 * scratch))
        m = ((res > t) & (res < 150)).astype(np.uint8)
        mask |= _keep_thin(m, scratch)

    if mask.sum() == 0:
        return a8, mask

    r = int(round(1 + 2.0 * patch))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    mask = cv2.dilate(mask, k)
    out = cv2.inpaint(a8, mask, max(2, 3 + int(5 * patch)), cv2.INPAINT_TELEA)
    return out, mask


def apply_restore(a, p, scale=1.0):
    """老照片的修复顺序（对着 PS 修老照片的老流程）：
    修脏 → 去黄 → 明暗 → 对比 → 褪色 → 降噪 → 锐化。"""
    x = np.clip(a, 0, 1).copy()
    h, w = x.shape[:2]
    short = min(h, w)

    # 1 修脏（PS：污点修复画笔 + 内容识别填充）
    if p.get("dust", 0) > 0 or p.get("scratch", 0) > 0:
        a8 = (x * 255).astype(np.uint8)
        a8, _ = restore_damage(a8, p.get("dust", 0), p.get("scratch", 0), p.get("patch", 0))
        x = a8.astype(np.float32) / 255.0

    # 2 去黄去偏（PS：自动颜色 + 曲线分通道）
    cast = p.get("cast", 0)
    if cast > 0:
        L = luma(x)
        sel = (L > 0.08) & (L < 0.92)
        if sel.sum() > 200:
            m = np.array([float(x[..., i][sel].mean()) for i in range(3)], np.float32) + 1e-6
            g = np.clip(float(m.mean()) / m, 0.7, 1.4)
            x = x * (1.0 + (g - 1.0) * cast)[None, None, :]

    # 3 明暗恢复（PS：色阶自动，把发灰发闷的老片子拉满）
    k = p.get("levels", 0)
    if k > 0:
        lo = float(np.percentile(x, 0.8))
        hi = float(np.percentile(x, 99.2))
        if hi - lo > 0.03:
            st = np.clip((x - lo) / (hi - lo), 0, 1)
            x = x * (1 - k) + st * k

    # 4 对比（PS：亮度/对比度）
    if p.get("contrast", 0):
        x = np.clip((x - 0.5) * (1 + p["contrast"]) + 0.5, 0, 1)

    # 5 褪成黑白（PS：黑白调整层）
    mono = p.get("mono", 0)
    if mono > 0:
        g = np.repeat(luma(x)[..., None], 3, axis=2)
        x = x * (1 - mono) + g * mono

    # 6 降噪（PS：减少杂色，双边滤波保边）
    dn = p.get("denoise", 0)
    if dn > 0:
        import cv2
        a8 = (np.clip(x, 0, 1) * 255).astype(np.uint8)
        d = 4 + 8.0 * dn
        a8 = cv2.bilateralFilter(a8, 5, d * 2.5, d * 1.5)
        x = a8.astype(np.float32) / 255.0

    # 7 锐化（PS：USM 锐化）
    sh = p.get("sharpen", 0)
    if sh > 0:
        r = max(1.0, short * 0.0018) * scale
        x = x + (x - blur(x, r)) * sh * 1.8

    return np.clip(x, 0, 1)


# ---------------------------------------------------------------- 黑白上色

_color_net = None


def get_colorizer():
    """载入上色模型（siggraph17）。第一次要十几秒，之后就一直在内存里。"""
    global _color_net
    if _color_net is not None:
        return _color_net
    import torch
    from colorizers.siggraph17 import SIGGRAPHGenerator
    p = os.path.join(MODEL_DIR, "siggraph17.pth")
    if not os.path.exists(p) or os.path.getsize(p) < 100_000_000:
        raise FileNotFoundError("models 文件夹里没有上色模型 siggraph17.pth（约 130MB）")
    net = SIGGRAPHGenerator()
    try:
        sd = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(p, map_location="cpu", weights_only=False)
    net.load_state_dict(sd)
    net.eval()
    for prm in net.parameters():
        prm.requires_grad_(False)
    _color_net = net
    return net


def colorize(a, size=256):
    """按画面内容猜颜色（PS：神经网络滤镜）。

    模型只吃"亮度"这一个通道，输出 a、b 两个颜色通道；
    再把原片的亮度原样接回去——所以细节永远是原片的，模型只负责想象颜色。
    """
    import cv2
    import torch
    net = get_colorizer()
    h, w = a.shape[:2]
    a8 = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    lab8 = cv2.cvtColor(a8, cv2.COLOR_RGB2LAB)
    L = lab8[..., 0].astype(np.float32) * (100.0 / 255.0)          # 亮度 0~100

    small = cv2.resize(L, (size, size), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(small).view(1, 1, size, size)
    with torch.no_grad():
        out = net(t)
    ab = out[0].numpy().transpose(1, 2, 0)
    ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_CUBIC)

    lab = np.dstack([L, ab]).astype(np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)


def apply_color(a_src, a_col, p, scale=1.0):
    """上色之后的后期（PS：智能对象后面的调整层）：
    先按「上色强度」在 Lab 里混颜色（亮度永远用原片），再明暗、对比、饱和、锐化。"""
    import cv2
    s = float(np.clip(p.get("strength", 0.85), 0, 1))
    a8s = (np.clip(a_src, 0, 1) * 255).astype(np.uint8)
    a8c = (np.clip(a_col, 0, 1) * 255).astype(np.uint8)
    ls = cv2.cvtColor(a8s, cv2.COLOR_RGB2LAB).astype(np.float32)
    lc = cv2.cvtColor(a8c, cv2.COLOR_RGB2LAB).astype(np.float32)
    ls[..., 1:] = lc[..., 1:] * s + ls[..., 1:] * (1 - s)
    ls[..., 0] *= 100.0 / 255.0
    ls[..., 1:] -= 128.0
    x = np.clip(cv2.cvtColor(ls, cv2.COLOR_LAB2RGB), 0, 1)

    short = min(x.shape[:2])
    k = p.get("levels", 0)
    if k > 0:
        lo = float(np.percentile(x, 0.8))
        hi = float(np.percentile(x, 99.2))
        if hi - lo > 0.03:
            st = np.clip((x - lo) / (hi - lo), 0, 1)
            x = x * (1 - k) + st * k
    if p.get("contrast", 0):
        x = np.clip((x - 0.5) * (1 + p["contrast"]) + 0.5, 0, 1)
    L = luma(x)[..., None]
    if p.get("vibrance", 0):
        mx = np.max(x, axis=2, keepdims=True)
        mn = np.min(x, axis=2, keepdims=True)
        sat = np.clip((mx - mn) / (mx + 1e-6), 0, 1)
        x = L + (x - L) * (1 + p["vibrance"] * (1 - sat))
    if p.get("sat", 0):
        x = L + (x - L) * (1 + p["sat"])
    x = np.clip(x, 0, 1)
    if p.get("sharpen", 0):
        r = max(1.0, short * 0.0016) * scale
        x = x + (x - blur(x, r)) * p["sharpen"] * 1.8
    return np.clip(x, 0, 1)


# ---------------------------------------------------------------- 参数定义

def P(**kw):
    base = dict(exposure=0.0, temp=0.0, tint=0.0, highlights=0.0, shadows=0.0,
                whites=0.0, blacks=0.0, contrast=0.0, dehaze=0.0, vibrance=0.0,
                saturation=0.0, blue=0.0, green=0.0, clarity=0.0, smooth=0.0,
                skin_light=0.0, feature_light=0.0, glow=0.0, sharpen=0.0,
                denoise=0.0, vignette=0.0,
                dust=0.0, scratch=0.0, patch=0.0, cast=0.0, levels=0.0, mono=0.0,
                strength=0.85, sat=0.0)
    base.update(kw)
    return base


# 每个滑块：(键, 显示名, 最小, 最大, 默认, PS 对照说明)
PORTRAIT_GROUPS = [
    ("一、明暗（PS：曝光度 / Camera Raw）", [
        ("exposure", "曝光", -1.5, 1.5, 0.00, "曝光度：整体变亮变暗，±1 就是差一档光圈"),
        ("contrast", "对比", -0.5, 0.8, 0.10, "亮度/对比度：暗的更暗、亮的更亮"),
        ("highlights", "高光", -0.8, 0.3, -0.20, "压高光：把额头、鼻梁的亮块收回来，脸上不容易过曝"),
        ("shadows", "阴影", -0.1, 0.8, 0.15, "提阴影：把眼窝、下巴、脖子里的死黑拉起来"),
        ("whites", "白色", -0.3, 0.3, 0.0, "白色点：白衬衫、背景提亮"),
        ("blacks", "黑色", -0.3, 0.3, 0.02, "黑色点：压住最黑的地方，画面不发灰"),
    ]),
    ("二、颜色（PS：Camera Raw / 色相·饱和度）", [
        ("temp", "色温", -0.6, 0.6, 0.04, "色温：往右偏黄（暖），往左偏蓝（冷）"),
        ("tint", "色调", -0.5, 0.5, 0.0, "色调：往右偏洋红，往左偏绿，用来救偏绿的灯"),
        ("vibrance", "自然饱和", -0.5, 1.0, 0.10, "自然饱和度：只给不鲜艳的颜色加色，肤色不容易变脏"),
        ("saturation", "饱和度", -0.6, 0.6, 0.0, "饱和度：一刀切，全体一起浓或一起淡"),
    ]),
    ("三、皮肤（PS：表面模糊 + 曲线 + 蒙版）", [
        ("smooth", "磨皮", 0.0, 1.0, 0.35, "表面模糊：只作用在肤色上，保留毛孔纹理"),
        ("skin_light", "肤色提亮", 0.0, 1.0, 0.12, "减淡工具刷脸：让脸比脖子亮一点，显精神"),
        ("feature_light", "五官提亮", 0.0, 1.0, 0.20, "减淡工具刷眼白、牙齿：人会立刻显得干净"),
        ("glow", "柔光", 0.0, 1.0, 0.0, "盖印+模糊+滤色：高光处透出柔光，室内逆光再加，日常别加"),
    ]),
    ("四、细节（PS：USM 锐化 / 减少杂色 / 镜头晕影）", [
        ("clarity", "清晰度", -0.5, 1.0, 0.08, "清晰度：加大半径的局部对比，五官更立体"),
        ("sharpen", "锐化", 0.0, 1.0, 0.35, "USM 锐化：头发丝、睫毛变清楚"),
        ("denoise", "降噪", 0.0, 1.0, 0.06, "减少杂色：压掉暗部噪点，手机照常用"),
        ("vignette", "暗角", 0.0, 1.0, 0.12, "镜头晕影：四角压暗，视线收到人脸上"),
    ]),
]

LANDSCAPE_GROUPS = [
    ("一、明暗（PS：Camera Raw 基本面板）", [
        ("exposure", "曝光", -1.5, 1.5, 0.00, "曝光度：整体亮度"),
        ("contrast", "对比", -0.5, 0.8, 0.12, "亮度/对比度"),
        ("highlights", "高光", -1.0, 0.2, -0.30, "压高光：救回天空和云彩的层次"),
        ("shadows", "阴影", -0.1, 1.0, 0.22, "提阴影：山体、树丛里的暗部细节出来"),
        ("whites", "白色", -0.3, 0.4, 0.05, "白色点：让云和雪山更亮"),
        ("blacks", "黑色", -0.4, 0.3, -0.05, "黑色点：定住最黑处，画面更扎实"),
    ]),
    ("二、通透（PS：色阶 / 去朦胧）", [
        ("dehaze", "去灰", 0.0, 1.0, 0.25, "色阶自动：把灰蒙蒙的雾霾感拉掉，风景最先要做的一步"),
        ("clarity", "清晰度", 0.0, 1.2, 0.18, "清晰度：石纹、树皮、远山的质感"),
        ("vibrance", "自然饱和", -0.5, 1.0, 0.20, "自然饱和度：给暗淡的植被上色"),
        ("saturation", "饱和度", -0.6, 0.6, 0.0, "饱和度"),
    ]),
    ("三、分色（PS：可选颜色 / 色相饱和度分通道）", [
        ("blue", "蓝天", -0.5, 1.0, 0.30, "可选颜色选蓝色：天更蓝，云更白"),
        ("green", "绿植", -0.5, 1.0, 0.18, "可选颜色选绿色：草木更翠"),
        ("temp", "色温", -0.8, 0.8, -0.03, "色温：日落往暖推，阴天往冷推"),
        ("tint", "色调", -0.5, 0.5, 0.0, "色调"),
    ]),
    ("四、细节（PS：USM 锐化 / 减淡加深 / 晕影）", [
        ("sharpen", "锐化", 0.0, 1.0, 0.22, "USM 锐化：远山轮廓、树叶边缘"),
        ("denoise", "降噪", 0.0, 1.0, 0.06, "减少杂色：天空大片区域容易出色块"),
        ("vignette", "暗角", 0.0, 1.0, 0.16, "镜头晕影：四周压暗，中间的主体更突出"),
        ("glow", "柔光", 0.0, 1.0, 0.0, "盖印+滤色：逆光、日落时给高光加一层柔"),
    ]),
]


RESTORE_GROUPS = [
    ("一、修掉脏东西（PS：污点修复画笔 / 修补工具）", [
        ("dust", "灰尘斑点", 0.0, 1.0, 0.50, "污点修复画笔：把霉点、白灰点、黑点自动圈出来补掉"),
        ("scratch", "划痕细纹", 0.0, 1.0, 0.0, "只认 1~2 像素粗的长线，折痕、划伤用它；先放着不动，有线再拉"),
        ("patch", "填补范围", 0.0, 1.0, 0.25, "修补工具的范围：往右选区变大，破洞大就加大"),
    ]),
    ("二、把颜色救回来（PS：自动颜色 / 色阶 / 黑白）", [
        ("cast", "去黄去偏", 0.0, 1.0, 0.80, "自动颜色：老照片发黄、发褐，这一步把三个通道拉回中性"),
        ("levels", "明暗恢复", 0.0, 1.0, 0.50, "色阶自动：黑白两头重新定，片子才不发灰"),
        ("contrast", "对比", -0.3, 0.8, 0.06, "亮度/对比度：老镜头本来就偏软，给一点点就够"),
        ("mono", "褪成黑白", 0.0, 1.0, 0.0, "黑白调整层：发黄彩色照片想做成经典黑白，就往右拉"),
    ]),
    ("三、质感（PS：减少杂色 / USM 锐化）", [
        ("denoise", "降噪", 0.0, 1.0, 0.42, "减少杂色：扫描件的颗粒，双边滤波只糊噪点不糊边"),
        ("sharpen", "锐化", 0.0, 1.0, 0.18, "USM 锐化：修复后画面会软，最后一步收一下边"),
    ]),
]

COLOR_GROUPS = [
    ("一、上色（PS：神经网络滤镜，模型猜色）", [
        ("strength", "上色强度", 0.0, 1.0, 0.85, "0＝完全是原片，1＝完全用模型猜的颜色；一般 0.8~0.9 最自然"),
        ("sat", "饱和度", -0.5, 1.0, 0.10, "饱和度：模型给的色通常偏淡，加一点才像彩色照片"),
        ("vibrance", "自然饱和", -0.5, 1.0, 0.12, "自然饱和度：只给不鲜艳的地方加色，天空衣服不容易过头"),
    ]),
    ("二、明暗（PS：色阶 / 亮度对比）", [
        ("levels", "明暗恢复", 0.0, 1.0, 0.25, "色阶自动：老底片压得灰，先把黑白两头立起来"),
        ("contrast", "对比", -0.3, 0.8, 0.08, "亮度/对比度"),
    ]),
    ("三、细节（PS：USM 锐化）", [
        ("sharpen", "锐化", 0.0, 1.0, 0.20, "USM 锐化：上色只改颜色不改细节，稍微提一下更透"),
    ]),
]


# ---------------------------------------------------------------- 界面

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("照片调整台（PS 方式）")
        self.root.geometry("1460x880")
        self.root.configure(bg="#2b2b2b")

        self.mode = tk.StringVar(value="portrait")
        self.src = None          # 原图 PIL
        self.src_path = None
        self.preview = None      # 预览用的缩小图 ndarray
        self.vars = {}
        self.after_id = None
        self.mask_prev = None    # 预览尺寸的抠图蒙版
        self.color_prev = None   # 预览尺寸的上色结果
        self._prev_scale = 1.0
        # 手工修边（画笔加减）
        self.strokes = []        # 每一笔：{"val": 1 加 / -1 减, "r": 半径, "pts": [(x, y), ...]}
        self.add_layer = None    # 预览尺寸的「加」图层
        self.sub_layer = None    # 预览尺寸的「减」图层
        self.brush_val = None
        self.brush_size = None
        self._disp = None        # (显示缩放, 左偏移, 上偏移)，用来把鼠标位置换算回照片坐标

        self._build_top()
        self._build_body()
        self._build_sliders()
        self._load_default()

    # ---- 顶部
    def _build_top(self):
        bar = tk.Frame(self.root, bg="#1f1f1f", height=54)
        bar.pack(side="top", fill="x")
        tk.Button(bar, text="打开照片", command=self.open_file, width=12,
                  bg="#3a3a3a", fg="white", relief="flat").pack(side="left", padx=(12, 6), pady=10)
        tk.Button(bar, text="保存成图", command=self.save_file, width=12,
                  bg="#4a7c59", fg="white", relief="flat").pack(side="left", padx=6, pady=10)
        tk.Button(bar, text="全部归零", command=self.reset, width=10,
                  bg="#3a3a3a", fg="white", relief="flat").pack(side="left", padx=6, pady=10)
        tk.Button(bar, text="保存预设", command=self.save_preset, width=10,
                  bg="#3a3a3a", fg="white", relief="flat").pack(side="left", padx=6, pady=10)
        tk.Button(bar, text="读取预设", command=self.load_preset, width=10,
                  bg="#3a3a3a", fg="white", relief="flat").pack(side="left", padx=6, pady=10)

        # 按住看原片：PS 里按 Ctrl+Z 来回看的那种感觉
        self.cmp_btn = tk.Button(bar, text="按住看原片", width=11, bg="#555c3a", fg="white",
                                 relief="flat", activebackground="#6d7a45")
        self.cmp_btn.pack(side="left", padx=(16, 6), pady=10)
        self.cmp_btn.bind("<ButtonPress-1>", lambda e: self.show_original())
        self.cmp_btn.bind("<ButtonRelease-1>", lambda e: self.render())

        # 五个模式单独占一行，字大一点，不容易点错
        modebar = tk.Frame(self.root, bg="#262626")
        modebar.pack(side="top", fill="x")
        tk.Label(modebar, text="我现在要做：", bg="#262626", fg="#bdbdbd",
                 font=("Microsoft YaHei", 11)).pack(side="left", padx=(14, 6), pady=(6, 6))
        for text, val in (("人像照", "portrait"), ("风景照", "landscape"), ("抠　图", "cutout"),
                          ("老照片修复", "restore"), ("黑白上色", "color")):
            tk.Radiobutton(modebar, text=text, value=val, variable=self.mode,
                           command=self.switch_mode, bg="#262626", fg="white",
                           selectcolor="#262626", activebackground="#262626",
                           activeforeground="#ffd479", indicatoron=True,
                           font=("Microsoft YaHei", 12)).pack(side="left", padx=10)

        self.status = tk.Label(self.root, text="点「打开照片」开始", bg="#2b2b2b",
                               fg="#9fd39f", anchor="w", font=("Microsoft YaHei", 9))
        self.status.pack(side="top", fill="x", padx=12, pady=(4, 0))

    # ---- 主体
    def _build_body(self):
        body = tk.Frame(self.root, bg="#2b2b2b")
        body.pack(side="top", fill="both", expand=True, padx=10, pady=8)

        left = tk.Frame(body, bg="#1a1a1a")
        left.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Label(left, bg="#1a1a1a")
        self.canvas.pack(fill="both", expand=True)
        self._last_box = (0, 0)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        # 画笔：左键按当前「加/减」，右键反着来（等于 PS 里按 X 换前景色）
        self.canvas.bind("<ButtonPress-1>", lambda e: self.brush_press(e))
        self.canvas.bind("<B1-Motion>", self.brush_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda e: self.brush_release())
        self.canvas.bind("<ButtonPress-3>", lambda e: self.brush_press(e, flip=True))
        self.canvas.bind("<B3-Motion>", self.brush_drag)
        self.canvas.bind("<ButtonRelease-3>", lambda e: self.brush_release())

        right = tk.Frame(body, bg="#333333", width=430)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)
        self.right = right

    # ---- 滑块区
    def _build_sliders(self):
        for w in self.right.winfo_children():
            w.destroy()
        self.vars = {}
        if self.mode.get() == "cutout":
            self._build_cutout_panel()
            return
        if self.mode.get() == "restore":
            groups = RESTORE_GROUPS
        elif self.mode.get() == "color":
            groups = COLOR_GROUPS
        elif self.mode.get() == "portrait":
            groups = PORTRAIT_GROUPS
        else:
            groups = LANDSCAPE_GROUPS

        outer = tk.Frame(self.right, bg="#333333")
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, bg="#333333", highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg="#333333")
        canvas.create_window((0, 0), window=inner, anchor="nw", width=408)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

        if self.mode.get() == "color":
            self._render_color_head(inner)
        elif self.mode.get() == "restore":
            self._render_restore_head(inner)
        self._render_groups(inner, groups)

    def _render_restore_head(self, inner):
        tk.Label(inner, text="老照片修复（纯算法，不用模型，一拉就见效）", bg="#333333",
                 fg="#ffd479", anchor="w", font=("Microsoft YaHei", 11, "bold")).pack(fill="x", padx=10, pady=(14, 4))
        tk.Label(inner, text="顺序和 PS 修老片一样：先修脏，再校色，最后加锐。\n"
                             "默认值已经能救大多数扫描件，看着画面微调就行。",
                 bg="#333333", fg="#909090", anchor="w", justify="left", wraplength=390,
                 font=("Microsoft YaHei", 9)).pack(fill="x", padx=10, pady=(0, 6))

    def _render_color_head(self, inner):
        tk.Label(inner, text="黑白上色（模型猜颜色，细节留原片）", bg="#333333", fg="#ffd479",
                 anchor="w", font=("Microsoft YaHei", 11, "bold")).pack(fill="x", padx=10, pady=(14, 4))
        tk.Label(inner, text="模型只看亮度，猜出该有什么颜色；脸上的皱纹、军装的领章这些细节，\n"
                             "还是从原片上原样接回来，不会被改花。",
                 bg="#333333", fg="#909090", anchor="w", justify="left", wraplength=390,
                 font=("Microsoft YaHei", 9)).pack(fill="x", padx=10, pady=(0, 8))
        tk.Button(inner, text="开始上色（第一次约 40 秒，之后 2~8 秒）", command=self.do_colorize, bg="#4a7c59",
                  fg="white", relief="flat", font=("Microsoft YaHei", 10)
                  ).pack(fill="x", padx=10, pady=(0, 4))
        self.color_status = tk.Label(inner, text="换照片以后要重新点一次。", bg="#333333", fg="#909090",
                                     anchor="w", justify="left", wraplength=390,
                                     font=("Microsoft YaHei", 9))
        self.color_status.pack(fill="x", padx=10, pady=(0, 6))

    def _render_groups(self, inner, groups):
        for title, items in groups:
            tk.Label(inner, text=title, bg="#333333", fg="#ffd479", anchor="w",
                     font=("Microsoft YaHei", 11, "bold")).pack(fill="x", padx=10, pady=(12, 2))
            for key, label, lo, hi, dflt, note in items:
                row = tk.Frame(inner, bg="#333333")
                row.pack(fill="x", padx=10, pady=(3, 0))
                v = tk.DoubleVar(value=dflt)
                self.vars[key] = v
                head = tk.Frame(row, bg="#333333")
                head.pack(fill="x")
                tk.Label(head, text=label, bg="#333333", fg="white", width=9, anchor="w",
                         font=("Microsoft YaHei", 10)).pack(side="left")
                val_lbl = tk.Label(head, text="%+.2f" % dflt, bg="#333333", fg="#9fd39f",
                                   width=6, anchor="e", font=("Consolas", 11))
                val_lbl.pack(side="right")
                tk.Scale(row, variable=v, from_=lo, to=hi, resolution=0.01,
                         orient="horizontal", showvalue=False, bg="#333333",
                         fg="white", troughcolor="#5b5b5b", highlightthickness=0,
                         bd=0, width=16, sliderlength=26, sliderrelief="raised",
                         activebackground="#ffd479", relief="flat",
                         command=lambda _v: self.schedule()
                         ).pack(fill="x", pady=(2, 0))
                tk.Label(row, text=note, bg="#333333", fg="#909090", anchor="w",
                         justify="left", wraplength=385,
                         font=("Microsoft YaHei", 9)).pack(fill="x")
                v.trace_add("write", lambda *_a, l=val_lbl, var=v: l.config(text="%+.2f" % var.get()))

    # ---- 抠图面板
    def _build_cutout_panel(self):
        box = tk.Frame(self.right, bg="#333333")
        box.pack(fill="both", expand=True)

        tk.Label(box, text="抠图（PS：选择主体 + 选择并遮住）", bg="#333333", fg="#ffd479",
                 anchor="w", font=("Microsoft YaHei", 11, "bold")).pack(fill="x", padx=12, pady=(14, 4))
        tk.Label(box, text="先把主体从背景里认出来，再合成到你想用的底色上。",
                 bg="#333333", fg="#909090", anchor="w", justify="left", wraplength=390,
                 font=("Microsoft YaHei", 9)).pack(fill="x", padx=12, pady=(0, 10))

        tk.Label(box, text="背景色（等于 PS 里新建一层填色垫在下面）", bg="#333333", fg="white",
                 anchor="w", font=("Microsoft YaHei", 10)).pack(fill="x", padx=12, pady=(6, 4))
        row = tk.Frame(box, bg="#333333")
        row.pack(fill="x", padx=12, pady=(0, 10))
        self.cut_bg = tk.StringVar(value="trans")
        for text, val in (("透明", "trans"), ("白色", "white"), ("蓝色", "blue"), ("红色", "red")):
            tk.Radiobutton(row, text=text, value=val, variable=self.cut_bg, command=self.schedule,
                           bg="#333333", fg="white", selectcolor="#333333",
                           activebackground="#333333", activeforeground="#ffd479",
                           font=("Microsoft YaHei", 10)).pack(side="left", padx=(0, 10))
        tk.Label(box, text="证件照要蓝底、红底，就选这里。", bg="#333333", fg="#909090",
                 anchor="w", font=("Microsoft YaHei", 9)).pack(fill="x", padx=12, pady=(0, 8))

        self.cut_vars = {}
        for key, label, lo, hi, dflt, note in (
                ("shrink", "边缘收缩", -6.0, 6.0, 0.0,
                 "往右收（去掉背景残留的一圈毛边），往左扩（补回被吃掉的一点边缘）"),
                ("feather", "边缘羽化", 0.0, 8.0, 1.2,
                 "让边缘软一点，贴到新底色上才不显生硬")):
            row2 = tk.Frame(box, bg="#333333")
            row2.pack(fill="x", padx=12, pady=(4, 0))
            v = tk.DoubleVar(value=dflt)
            self.cut_vars[key] = v
            head = tk.Frame(row2, bg="#333333")
            head.pack(fill="x")
            tk.Label(head, text=label, bg="#333333", fg="white", width=9, anchor="w",
                     font=("Microsoft YaHei", 10)).pack(side="left")
            val_lbl = tk.Label(head, text="%+.1f" % dflt, bg="#333333", fg="#9fd39f",
                               width=6, anchor="e", font=("Consolas", 11))
            val_lbl.pack(side="right")
            tk.Scale(row2, variable=v, from_=lo, to=hi, resolution=0.1, orient="horizontal",
                     showvalue=False, bg="#333333", troughcolor="#5b5b5b",
                     highlightthickness=0, bd=0, width=16, sliderlength=26,
                     sliderrelief="raised", activebackground="#ffd479", relief="flat",
                     command=lambda _v: self.schedule()).pack(fill="x", pady=(2, 0))
            tk.Label(row2, text=note, bg="#333333", fg="#909090", anchor="w", justify="left",
                     wraplength=385, font=("Microsoft YaHei", 9)).pack(fill="x")
            v.trace_add("write", lambda *_a, l=val_lbl, var=v: l.config(text="%+.1f" % var.get()))

        # ---- 手工修边：画笔加减（抠图没它就不完整）
        tk.Label(box, text="手工修边（PS：直接用画笔在蒙版上涂黑涂白）", bg="#333333",
                 fg="#ffd479", anchor="w", font=("Microsoft YaHei", 10, "bold")
                 ).pack(fill="x", padx=12, pady=(14, 4))
        tk.Label(box, text="自动认完先看一眼：多出来的地方用「减」涂掉，缺的地方用「加」补回来。\n"
                           "左键＝按下面的选择涂，右键＝反着涂。涂错了点「撤回一笔」。",
                 bg="#333333", fg="#909090", anchor="w", justify="left", wraplength=390,
                 font=("Microsoft YaHei", 9)).pack(fill="x", padx=12, pady=(0, 6))

        rowb = tk.Frame(box, bg="#333333")
        rowb.pack(fill="x", padx=12, pady=(0, 4))
        self.brush_val = tk.IntVar(value=1)
        for text, val in (("加（保留回来）", 1), ("减（去掉）", -1)):
            tk.Radiobutton(rowb, text=text, value=val, variable=self.brush_val,
                           bg="#333333", fg="white", selectcolor="#333333",
                           activebackground="#333333", activeforeground="#ffd479",
                           font=("Microsoft YaHei", 10)).pack(side="left", padx=(0, 10))

        rowp = tk.Frame(box, bg="#333333")
        rowp.pack(fill="x", padx=12, pady=(0, 2))
        head = tk.Frame(rowp, bg="#333333")
        head.pack(fill="x")
        tk.Label(head, text="笔刷大小", bg="#333333", fg="white", width=9, anchor="w",
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.brush_size = tk.DoubleVar(value=14.0)
        bval = tk.Label(head, text="14", bg="#333333", fg="#9fd39f", width=6, anchor="e",
                        font=("Consolas", 11))
        bval.pack(side="right")
        tk.Scale(rowp, variable=self.brush_size, from_=3, to=80, resolution=1,
                 orient="horizontal", showvalue=False, bg="#333333", troughcolor="#5b5b5b",
                 highlightthickness=0, bd=0, width=16, sliderlength=26,
                 sliderrelief="raised", activebackground="#ffd479", relief="flat"
                 ).pack(fill="x", pady=(2, 0))
        tk.Label(rowp, text="头发丝、手指缝这种细地方用小笔（5~10），大片空白用大笔（30 以上）",
                 bg="#333333", fg="#909090", anchor="w", justify="left", wraplength=385,
                 font=("Microsoft YaHei", 9)).pack(fill="x")
        self.brush_size.trace_add("write", lambda *_a: bval.config(text="%.0f" % self.brush_size.get()))

        rowu = tk.Frame(box, bg="#333333")
        rowu.pack(fill="x", padx=12, pady=(6, 10))
        tk.Button(rowu, text="撤回一笔", command=self.brush_undo, bg="#3a3a3a", fg="white",
                  relief="flat", font=("Microsoft YaHei", 10)).pack(side="left", expand=True, fill="x", padx=(0, 4))
        tk.Button(rowu, text="清空手改", command=self.brush_clear, bg="#3a3a3a", fg="white",
                  relief="flat", font=("Microsoft YaHei", 10)).pack(side="left", expand=True, fill="x", padx=(4, 0))

        self.show_mask = tk.BooleanVar(value=False)
        tk.Checkbutton(box, text="只看蒙版（白＝保留，黑＝去掉）", variable=self.show_mask,
                       command=self.schedule, bg="#333333", fg="white", selectcolor="#333333",
                       activebackground="#333333", activeforeground="#ffd479",
                       font=("Microsoft YaHei", 10)).pack(anchor="w", padx=12, pady=(12, 2))

        self.clean_bits = tk.BooleanVar(value=True)
        tk.Checkbutton(box, text="去掉零星碎块（推荐）", variable=self.clean_bits,
                       command=self.schedule, bg="#333333", fg="white", selectcolor="#333333",
                       activebackground="#333333", activeforeground="#ffd479",
                       font=("Microsoft YaHei", 10)).pack(anchor="w", padx=12, pady=(2, 6))

        tk.Button(box, text="重新抠图", command=self.do_cutout, bg="#4a7c59", fg="white",
                  relief="flat", font=("Microsoft YaHei", 11)).pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(box, text="换了照片、或者认错了主体，点这个重来。\n"
                           "人物、宠物、商品、汽车基本都能认；\n"
                           "风景照里没有主体就别抠了。",
                 bg="#333333", fg="#909090", anchor="w", justify="left", wraplength=390,
                 font=("Microsoft YaHei", 9)).pack(fill="x", padx=12, pady=(4, 12))

    # ---- 参数
    def params(self):
        p = P()
        for k, v in self.vars.items():
            try:
                p[k] = float(v.get())
            except Exception:
                pass
        return p

    def _load_default(self):
        """没照片时先放一张占位图，免得窗口空着。"""
        img = Image.new("RGB", (900, 620), (60, 60, 60))
        self.preview = to_f(img)
        self.render()

    # ---- 打开
    def open_file(self):
        path = filedialog.askopenfilename(
            title="选一张照片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.tif *.webp"), ("所有文件", "*.*")])
        if path:
            self.load_path(path)

    def load_path(self, path):
        try:
            img = Image.open(path).convert("RGB")
            img.load()
        except Exception as e:
            messagebox.showerror("打不开", str(e))
            return
        self.src = img
        self.src_path = path
        w, h = img.size
        s = min(1.0, 1000.0 / max(w, h))
        self._prev_scale = s
        self.mask_prev = None
        self.color_prev = None
        self.strokes = []
        self.add_layer = None
        self.sub_layer = None
        self.preview = to_f(img.resize((int(w * s), int(h * s)), Image.LANCZOS))
        self.status.config(text="%s   %d × %d" % (os.path.basename(path), w, h))
        self.render()

    # ---- 渲染
    def _on_canvas_resize(self, event):
        """窗口一大一小，预览图就重新铺满，不拉伸变形。"""
        box = (event.width, event.height)
        if abs(box[0] - self._last_box[0]) > 24 or abs(box[1] - self._last_box[1]) > 24:
            self._last_box = box
            self.schedule()

    def schedule(self):
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.after_id = self.root.after(120, self.render)

    def render(self):
        if self.preview is None:
            return
        t0 = time.time()
        if self.mode.get() == "cutout":
            self._render_cutout(t0)
            return
        if self.mode.get() == "color":
            self._render_color(t0)
            return
        if self.mode.get() == "restore":
            out = apply_restore(self.preview, self.params(), scale=0.35)
        else:
            out = apply_all(self.preview, self.params(), scale=0.35)
        self._paint(to_img(out), "预览")
        self.status.config(text="%s   预览 %s   用时 %.2f 秒" %
                           (os.path.basename(self.src_path or "—"),
                            self._size_txt(), time.time() - t0))

    # ---- 上色
    def do_colorize(self):
        if self.src is None or self.preview is None:
            self.status.config(text="先点「打开照片」选一张黑白照，再点上色。")
            return
        self.status.config(text="正在给照片上色，第一次要载模型，稍慢…")
        self.root.update()
        t0 = time.time()
        try:
            self.color_prev = colorize(self.preview, 256)
        except Exception as e:
            self.status.config(text="上色失败：" + str(e))
            return
        self.render()
        cost = time.time() - t0
        self.status.config(text="上色完成，用时 %.1f 秒。右边的滑块可以继续调浓淡。" % cost)

    def _render_color(self, t0):
        if self.src is None:
            self.status.config(text="黑白上色模式：先点左上角「打开照片」。")
            return
        if self.color_prev is None:
            self._paint(to_img(self.preview), "原片")
            self.status.config(text="这是原片。点右边绿按钮「开始上色」。")
            return
        out = apply_color(self.preview, self.color_prev, self.params(), 0.35)
        self._paint(to_img(out), "上色")
        self.status.config(text="上色预览 · %s · 用时 %.2f 秒（调滑块不会重新跑模型）"
                           % (self._size_txt(), time.time() - t0))

    # ---- 抠图渲染
    def do_cutout(self):
        if self.src is None or self.preview is None:
            self.status.config(text="先点「打开照片」选一张，再抠图。")
            return
        self.status.config(text="正在认主体，几秒钟…（第一次要载模型，稍慢）")
        self.root.update()
        t0 = time.time()
        try:
            self.mask_prev = cutout_mask(self.preview)
        except Exception as e:
            self.status.config(text="抠图失败：" + str(e))
            messagebox.showerror("抠图模型没准备好", str(e) + "\n\n检查 models 文件夹里有没有 u2net.onnx。")
            return
        # 重新认主体，手改的笔迹就没意义了，一起清掉
        self.strokes = []
        self.add_layer = None
        self.sub_layer = None
        self.render()
        self.status.config(text="抠好了，用时 %.1f 秒   主体占画面 %.0f%%   多的减、缺的加"
                           % (time.time() - t0, self.mask_prev.mean() * 100))

    # ---- 手工修边（画笔加减）
    def _cut_ready(self):
        return (self.mode.get() == "cutout" and self.mask_prev is not None
                and self.src is not None and self.preview is not None)

    def _canvas_to_preview(self, ev):
        """鼠标位置 → 预览照片坐标（画面是居中显示的，先把偏移减掉）。"""
        if self.preview is None or self._disp is None:
            return None
        s, ox, oy = self._disp
        px = (ev.x - ox) / s
        py = (ev.y - oy) / s
        h, w = self.preview.shape[:2]
        if -2 <= px <= w + 2 and -2 <= py <= h + 2:
            return min(max(px, 0), w - 1), min(max(py, 0), h - 1)
        return None

    def brush_press(self, ev, flip=False):
        if not self._cut_ready():
            return
        p = self._canvas_to_preview(ev)
        if p is None:
            return
        val = self.brush_val.get() if self.brush_val is not None else 1
        if flip:
            val = -val
        g = {"val": 1 if val >= 0 else -1,
             "r": float(self.brush_size.get() if self.brush_size is not None else 14.0),
             "pts": [p]}
        self.strokes.append(g)
        self._stamp(g, p)
        self.status.config(text="正在涂：%s（笔刷 %d）" % ("加·保留" if g["val"] > 0 else "减·去掉", g["r"]))
        self.schedule()

    def brush_drag(self, ev):
        if not self.strokes or not self._cut_ready():
            return
        p = self._canvas_to_preview(ev)
        if p is None:
            return
        g = self.strokes[-1]
        last = g["pts"][-1]
        dx, dy = p[0] - last[0], p[1] - last[1]
        d = (dx * dx + dy * dy) ** 0.5
        step = max(1.0, g["r"] * 0.35)      # 点之间别留空，不然一笔涂成虚线
        n = int(d / step)
        if n == 0:
            return
        for i in range(1, n + 1):
            t = i / float(n)
            q = (last[0] + dx * t, last[1] + dy * t)
            g["pts"].append(q)
            self._stamp(g, q)
        self.schedule()

    def brush_release(self):
        if self.strokes and self._cut_ready():
            self.render()

    def _stamp(self, g, pt):
        if self.mask_prev is None:
            return
        shape = self.mask_prev.shape[:2]
        if g["val"] > 0:
            if self.add_layer is None:
                self.add_layer = np.zeros(shape, np.float32)
            brush_dot(self.add_layer, pt[0], pt[1], g["r"])
        else:
            if self.sub_layer is None:
                self.sub_layer = np.zeros(shape, np.float32)
            brush_dot(self.sub_layer, pt[0], pt[1], g["r"])

    def _rebuild_layers(self):
        """撤回/清空之后，按剩下的笔迹重画一遍（笔迹不多，一瞬间的事）。"""
        if self.mask_prev is None:
            self.add_layer = self.sub_layer = None
            return
        if not self.strokes:
            self.add_layer = self.sub_layer = None
            return
        self.add_layer, self.sub_layer = brush_layers(self.strokes, self.mask_prev.shape[:2], 1.0)

    def brush_undo(self):
        if not self.strokes:
            self.status.config(text="没有可以撤回的笔迹。")
            return
        self.strokes.pop()
        self._rebuild_layers()
        self.render()
        self.status.config(text="撤回一笔，还剩 %d 笔手改" % len(self.strokes))

    def brush_clear(self):
        self.strokes = []
        self.add_layer = None
        self.sub_layer = None
        self.render()
        self.status.config(text="手改已清空，回到自动抠图的结果。")

    def _render_cutout(self, t0):
        if self.src is None:
            self.status.config(text="抠图模式：先点左上角「打开照片」。")
            return
        if self.mask_prev is None:
            self.do_cutout()
            return
        sc = self._prev_scale
        base = clean_mask(self.mask_prev) if self.clean_bits.get() else self.mask_prev
        alpha = refine_mask(base,
                            self.cut_vars["shrink"].get() * sc,
                            max(0.6, self.cut_vars["feather"].get() * sc))
        alpha = apply_brush(alpha, self.add_layer, self.sub_layer)
        if self.show_mask.get():
            rgb = np.repeat(alpha[..., None], 3, axis=2)
            self._paint(to_img(rgb), "蒙版")
            self.status.config(text="正在看蒙版（白＝保留，黑＝去掉）　手改 %d 笔" % len(self.strokes))
            return
        bg = self.cut_bg.get()
        rgb, _ = compose_cutout(self.preview, alpha, bg)
        self._paint(to_img(rgb), "抠图")
        name = {"trans": "透明背景", "white": "白底", "blue": "蓝底", "red": "红底"}[bg]
        self.status.config(text="抠图预览 · %s · %s · 手改 %d 笔 · 用时 %.2f 秒"
                           % (name, self._size_txt(), len(self.strokes), time.time() - t0))

    def show_original(self):
        if self.preview is None:
            return
        self._paint(to_img(self.preview), "原片")
        self.status.config(text="正在看原片（松开手就回到调好的样子）")

    def _size_txt(self):
        if self.src is None:
            return ""
        w, h = self.src.size
        return "%d × %d" % (w, h)

    def _paint(self, img, tag):
        w, h = img.size
        box_w = max(400, self.canvas.winfo_width())
        box_h = max(300, self.canvas.winfo_height())
        s = min(box_w / w, box_h / h, 1.0)
        if s < 1.0:
            img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.config(image=self.tk_img, text="")
        # 记下"显示尺寸 → 照片尺寸"的换算关系，画笔才知道鼠标落在哪儿
        ox = max(0.0, (box_w - img.size[0]) / 2.0)
        oy = max(0.0, (box_h - img.size[1]) / 2.0)
        self._disp = (img.size[0] / float(w), ox, oy)

    # ---- 保存
    def save_file(self):
        if self.src is None:
            messagebox.showinfo("还没有照片", "先点「打开照片」。")
            return
        if self.mode.get() == "cutout":
            self.save_cutout()
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg", title="存成新文件",
            initialfile=os.path.splitext(os.path.basename(self.src_path))[0] + "_调好.jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if not path:
            return
        self.status.config(text="正在按原尺寸算，稍等…")
        self.root.update()
        t0 = time.time()
        full = to_f(self.src)
        if self.mode.get() == "restore":
            out = to_img(apply_restore(full, self.params(), scale=1.0))
        elif self.mode.get() == "color":
            try:
                col = colorize(full, 256)
            except Exception as e:
                messagebox.showerror("上色失败", str(e))
                return
            out = to_img(apply_color(full, col, self.params(), scale=1.0))
        else:
            out = to_img(apply_all(full, self.params(), scale=1.0))
        if path.lower().endswith(".jpg"):
            out.save(path, quality=95, subsampling=0)
        else:
            out.save(path)
        self.status.config(text="已保存：%s   用时 %.1f 秒" % (path, time.time() - t0))
        messagebox.showinfo("好了", "已保存到：\n" + path)

    # ---- 抠图保存
    def save_cutout(self):
        if self.mask_prev is None:
            self.do_cutout()
            if self.mask_prev is None:
                return
        bg = self.cut_bg.get()
        ext = ".png"
        path = filedialog.asksaveasfilename(
            defaultextension=ext, title="存成新文件",
            initialfile=os.path.splitext(os.path.basename(self.src_path))[0] + "_抠图.png",
            filetypes=[("PNG（可保透明）", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        self.status.config(text="正在按原尺寸抠，稍等…")
        self.root.update()
        t0 = time.time()
        try:
            mask = cutout_mask(to_f(self.src))
        except Exception as e:
            messagebox.showerror("抠图失败", str(e))
            return
        alpha = refine_mask(mask if not self.clean_bits.get() else clean_mask(mask),
                            self.cut_vars["shrink"].get(),
                            max(0.5, self.cut_vars["feather"].get()))
        # 手改的笔迹按原尺寸重放一遍（笔迹存在预览坐标里，这里等比放大）
        if self.strokes:
            pw = max(1, int(round(self.src.size[0] * self._prev_scale)))
            k = float(self.src.size[0]) / pw
            add, sub = brush_layers(self.strokes, alpha.shape[:2], k)
            alpha = apply_brush(alpha, add, sub)
        rgb, al = compose_cutout(to_f(self.src), alpha, bg)
        if path.lower().endswith(".png"):
            arr = np.concatenate([np.clip(rgb, 0, 1), al[..., None]], axis=2)
            Image.fromarray((arr * 255).astype(np.uint8), "RGBA").save(path)
        else:
            if bg == "trans":     # JPEG 没有透明通道，透明的地方按白底算
                rgb, _ = compose_cutout(to_f(self.src), alpha, "white")
            to_img(rgb).save(path, quality=95, subsampling=0)
        self.status.config(text="已保存：%s   用时 %.1f 秒" % (path, time.time() - t0))
        messagebox.showinfo("好了", "已保存到：\n" + path)

    # ---- 其他
    def reset(self):
        self._build_sliders()
        self.render()

    def switch_mode(self):
        self._build_sliders()
        self.canvas.config(cursor="crosshair" if self.mode.get() == "cutout" else "")
        self.render()

    def save_preset(self):
        os.makedirs(PRESET_DIR, exist_ok=True)
        path = filedialog.asksaveasfilename(
            initialdir=PRESET_DIR, defaultextension=".json",
            initialfile=("人像-我的配方.json" if self.mode.get() == "portrait" else "风景-我的配方.json"),
            filetypes=[("配方", "*.json")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fp:
            json.dump({"mode": self.mode.get(), "params": self.params()}, fp,
                      ensure_ascii=False, indent=1)
        self.status.config(text="配方已存：" + path)

    def load_preset(self):
        path = filedialog.askopenfilename(initialdir=PRESET_DIR,
                                          filetypes=[("配方", "*.json")])
        if not path:
            return
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        self.mode.set(data.get("mode", "portrait"))
        self._build_sliders()
        for k, v in data.get("params", {}).items():
            if k in self.vars:
                self.vars[k].set(v)
        self.render()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    mode = "portrait"
    files = []
    for a in sys.argv[1:]:
        if a.lower() in ("portrait", "landscape", "cutout", "restore", "color"):
            mode = a.lower()
        elif os.path.exists(a):
            files.append(a)
    if mode != "portrait":
        app.mode.set(mode)
        app._build_sliders()
        app.render()
    for f in files[:1]:
        app.load_path(f)
    root.mainloop()