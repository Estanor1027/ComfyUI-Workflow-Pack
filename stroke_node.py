"""
暗部取色描边节点 (Auto Dark-Color Stroke)

规则与配套的 Photoshop 脚本一致：
  1. 分析每个像素的 RGB
  2. 排除 纯黑(0,0,0) / 纯白(255,255,255) / 透明 三类像素
  3. 取剩余像素中最暗的前 X%（按 R+G+B 排序），求均值
  4. R、G、B 各自减去一个偏移值，任意分量 < 0 强制为 0
  5. 用该颜色沿不透明区域生成描边（外部 / 内部 / 居中），输出描边后的图像
"""

import numpy as np
import torch
import torch.nn.functional as F


def _edt(binary_np):
    """距离变换：对每个非零像素返回到最近零像素的欧氏距离。"""
    from scipy import ndimage
    return ndimage.distance_transform_edt(binary_np)


def _stroke_coverage_scipy(fg_bool, size, position):
    """用距离变换生成带抗锯齿的描边覆盖度 (0~1)。"""
    fg = fg_bool
    bg = ~fg

    def band(d, w):
        # d 为到形状边缘的距离；+1 让整数像素宽度的描边完全覆盖，边缘自然抗锯齿
        return np.clip(w - d + 1.0, 0.0, 1.0).astype(np.float32)

    if position == "inside":
        d_in = _edt(fg)
        return np.where(fg, band(d_in, size), 0.0).astype(np.float32)
    elif position == "center":
        half = size / 2.0
        d_out = _edt(bg)
        d_in = _edt(fg)
        c_out = np.where(bg, band(d_out, half), 0.0)
        c_in = np.where(fg, band(d_in, half), 0.0)
        return np.maximum(c_out, c_in).astype(np.float32)
    else:  # outside
        d_out = _edt(bg)
        return np.where(bg, band(d_out, size), 0.0).astype(np.float32)


def _morph(mask_t, radius, dilate):
    """torch 方形形态学（scipy 不可用时的兜底，方角而非圆角）。"""
    if radius <= 0:
        return mask_t
    k = 2 * radius + 1
    if dilate:
        return F.max_pool2d(mask_t, k, stride=1, padding=radius)
    return 1.0 - F.max_pool2d(1.0 - mask_t, k, stride=1, padding=radius)


def _stroke_coverage_torch(fg_bool, size, position):
    """兜底：方角描边覆盖度（无抗锯齿）。"""
    t = torch.from_numpy(fg_bool.astype(np.float32))[None, None]
    if position == "inside":
        cov = t - _morph(t, size, dilate=False)
    elif position == "center":
        half = max(1, int(round(size / 2.0)))
        cov = _morph(t, half, dilate=True) - _morph(t, half, dilate=False)
    else:  # outside
        cov = _morph(t, size, dilate=True) - t
    return cov.clamp(0.0, 1.0)[0, 0].numpy().astype(np.float32)


def _stroke_coverage(fg_bool, size, position):
    if size <= 0:
        return np.zeros_like(fg_bool, dtype=np.float32)
    try:
        return _stroke_coverage_scipy(fg_bool, size, position)
    except Exception:
        return _stroke_coverage_torch(fg_bool, size, position)


class DarkColorStroke:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "dark_percent": ("FLOAT", {"default": 10.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                "subtract_r": ("INT", {"default": 20, "min": 0, "max": 255, "step": 1}),
                "subtract_g": ("INT", {"default": 20, "min": 0, "max": 255, "step": 1}),
                "subtract_b": ("INT", {"default": 20, "min": 0, "max": 255, "step": 1}),
                "stroke_size": ("INT", {"default": 2, "min": 0, "max": 512, "step": 1}),
                "stroke_position": (["outside", "inside", "center"], {"default": "outside"}),
                "stroke_opacity": ("FLOAT", {"default": 100.0, "min": 0.0, "max": 100.0, "step": 1.0}),
            },
            "optional": {
                "mask": ("MASK",),
                "invert_mask": ("BOOLEAN", {"default": True, "tooltip": "连接 LoadImage 的 MASK 时保持开启（其 MASK 是反相的 alpha）。"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("image", "mask", "R", "G", "B", "HEX")
    FUNCTION = "process"
    CATEGORY = "image"

    def _resolve_alpha(self, img_np, mask, invert_mask, b, H, W):
        """返回 alpha (H,W) 0~1，1=不透明。"""
        if mask is not None:
            m = mask
            idx = min(b, m.shape[0] - 1)
            a = m[idx].cpu().numpy().astype(np.float32)
            if a.shape != (H, W):
                a_t = torch.from_numpy(a)[None, None]
                a = F.interpolate(a_t, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
            if invert_mask:
                a = 1.0 - a
            return np.clip(a, 0.0, 1.0)
        if img_np.shape[2] >= 4:
            return np.clip(img_np[..., 3], 0.0, 1.0)
        return np.ones((H, W), dtype=np.float32)

    def _extract_color(self, rgb_np, alpha_np, dark_percent, sub_r, sub_g, sub_b):
        opaque = alpha_np > 0.5
        rgb255 = np.clip(np.round(rgb_np * 255.0), 0, 255).astype(np.int32)
        r, g, bch = rgb255[..., 0], rgb255[..., 1], rgb255[..., 2]
        not_black = ~((r == 0) & (g == 0) & (bch == 0))
        not_white = ~((r == 255) & (g == 255) & (bch == 255))
        valid = opaque & not_black & not_white

        pixels = rgb255[valid]
        if pixels.shape[0] == 0:
            return 0, 0, 0

        brightness = pixels.sum(axis=1)
        order = np.argsort(brightness)
        take = max(1, int(round(pixels.shape[0] * (dark_percent / 100.0))))
        sel = pixels[order[:take]]

        avg = sel.mean(axis=0)
        fr = int(max(0, min(255, round(avg[0] - sub_r))))
        fg = int(max(0, min(255, round(avg[1] - sub_g))))
        fb = int(max(0, min(255, round(avg[2] - sub_b))))
        return fr, fg, fb

    def process(self, image, dark_percent, subtract_r, subtract_g, subtract_b,
                stroke_size, stroke_position, stroke_opacity,
                mask=None, invert_mask=True):
        device = image.device
        imgs = image.cpu().numpy().astype(np.float32)
        B, H, W = imgs.shape[0], imgs.shape[1], imgs.shape[2]
        opacity = float(stroke_opacity) / 100.0

        out_images = []
        out_masks = []
        last_rgb = (0, 0, 0)

        for b in range(B):
            img_np = imgs[b]
            rgb = img_np[..., :3]
            alpha = self._resolve_alpha(img_np, mask, invert_mask, b, H, W)

            cr, cg, cb = self._extract_color(rgb, alpha, dark_percent,
                                             subtract_r, subtract_g, subtract_b)
            last_rgb = (cr, cg, cb)
            color = np.array([cr, cg, cb], dtype=np.float32) / 255.0

            fg_bool = alpha >= 0.5
            cov = _stroke_coverage(fg_bool, int(stroke_size), stroke_position)
            sA = (cov * opacity).astype(np.float32)  # 描边自身的 alpha

            # 源覆盖合成：描边在上，原图(主体)在下
            bA = alpha
            outA = sA + bA * (1.0 - sA)
            denom = np.clip(outA, 1e-6, None)[..., None]
            top = color[None, None, :] * sA[..., None]
            bottom = rgb * (bA * (1.0 - sA))[..., None]
            out_rgb = (top + bottom) / denom
            out_rgb = np.where(outA[..., None] > 0.0, out_rgb, 0.0)

            out_images.append(np.clip(out_rgb, 0.0, 1.0).astype(np.float32))
            out_masks.append(np.clip(outA, 0.0, 1.0).astype(np.float32))

        out_image = torch.from_numpy(np.stack(out_images, axis=0)).to(device)
        out_mask = torch.from_numpy(np.stack(out_masks, axis=0)).to(device)
        hex_color = "#{:02X}{:02X}{:02X}".format(*last_rgb)
        return (out_image, out_mask, last_rgb[0], last_rgb[1], last_rgb[2], hex_color)
