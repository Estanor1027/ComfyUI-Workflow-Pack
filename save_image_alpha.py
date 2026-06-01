"""
保存透明 PNG 节点 (Save Image with Alpha)

输入 IMAGE + （可选）MASK 作为透明通道，保存为带 alpha 的 RGBA PNG。
约定 mask：1 = 不透明（与本插件“暗部取色描边”节点的输出一致）。
若直接连接 ComfyUI 内置 LoadImage 的 MASK（其透明处为 1），请开启 invert_mask。
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths

try:
    from comfy.cli_args import args as comfy_args
except Exception:
    comfy_args = None


class SaveImageWithAlpha:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "要保存的图像。"}),
                "filename_prefix": ("STRING", {"default": "ComfyUI_alpha"}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "作为透明通道的 alpha；不连接则保存为不透明 PNG。"}),
                "invert_mask": ("BOOLEAN", {"default": False, "tooltip": "若连接的是 LoadImage 的 MASK（透明处为 1），请开启。"}),
            },
            "hidden": {
                "prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"
    DESCRIPTION = "把图像保存为带透明通道（alpha）的 PNG。"

    def _alpha_for(self, mask, invert_mask, batch_idx, H, W):
        if mask is None:
            return None
        idx = min(batch_idx, mask.shape[0] - 1)
        a = mask[idx].cpu().numpy().astype(np.float32)
        if a.shape != (H, W):
            a_t = torch.from_numpy(a)[None, None]
            a = F.interpolate(a_t, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
        if invert_mask:
            a = 1.0 - a
        return np.clip(a, 0.0, 1.0)

    def save_images(self, images, filename_prefix="ComfyUI_alpha",
                    mask=None, invert_mask=False, prompt=None, extra_pnginfo=None):
        full_output_folder, filename, counter, subfolder, filename_prefix = \
            folder_paths.get_save_image_path(filename_prefix, self.output_dir,
                                             images[0].shape[1], images[0].shape[0])
        results = []
        disable_metadata = bool(getattr(comfy_args, "disable_metadata", False)) if comfy_args else False

        for batch_number, image in enumerate(images):
            H, W = image.shape[0], image.shape[1]
            rgb = np.clip(255.0 * image[..., :3].cpu().numpy(), 0, 255).astype(np.uint8)

            alpha = self._alpha_for(mask, invert_mask, batch_number, H, W)
            if alpha is None and image.shape[2] >= 4:
                alpha = np.clip(image[..., 3].cpu().numpy(), 0.0, 1.0)

            if alpha is not None:
                a8 = np.clip(255.0 * alpha, 0, 255).astype(np.uint8)
                rgba = np.dstack([rgb, a8])
                img = Image.fromarray(rgba, mode="RGBA")
            else:
                img = Image.fromarray(rgb, mode="RGB")

            metadata = None
            if not disable_metadata:
                metadata = PngInfo()
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                if extra_pnginfo is not None:
                    for x in extra_pnginfo:
                        metadata.add_text(x, json.dumps(extra_pnginfo[x]))

            filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch_num}_{counter:05}_.png"
            img.save(os.path.join(full_output_folder, file),
                     pnginfo=metadata, compress_level=self.compress_level)
            results.append({"filename": file, "subfolder": subfolder, "type": self.type})
            counter += 1

        return {"ui": {"images": results}}
