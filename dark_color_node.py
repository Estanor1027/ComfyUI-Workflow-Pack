import numpy as np

class DarkColorNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "dark_percent": ("FLOAT", {
                    "default": 20.0,
                    "min": 1.0,
                    "max": 100.0,
                    "step": 1.0,
                }),
                "r_offset": ("INT", {
                    "default": 25,
                    "min": 0,
                    "max": 255,
                    "step": 1,
                }),
                "g_offset": ("INT", {
                    "default": 25,
                    "min": 0,
                    "max": 255,
                    "step": 1,
                }),
                "b_offset": ("INT", {
                    "default": 25,
                    "min": 0,
                    "max": 255,
                    "step": 1,
                }),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("R", "G", "B", "HEX")
    FUNCTION = "process"
    CATEGORY = "utils"

    def process(self, image, dark_percent, r_offset, g_offset, b_offset):
        img = image[0].cpu().numpy()
        h, w, c = img.shape

        if c == 4:
            rgb = img[..., :3]
            alpha = img[..., 3]
            mask = alpha > 0.01
        else:
            rgb = img
            mask = np.ones((h, w), dtype=bool)

        pixels = (rgb[mask] * 255).astype(np.int32)
        if pixels.shape[0] == 0:
            return (0, 0, 0, "#000000")

        brightness = pixels.sum(axis=1)
        idx = np.argsort(brightness)
        take = max(1, int(len(idx) * dark_percent / 100))
        selected = pixels[idx[:take]]

        r = int(np.round(np.mean(selected[:, 0])))
        g = int(np.round(np.mean(selected[:, 1])))
        b = int(np.round(np.mean(selected[:, 2])))

        r = max(r - r_offset, 0)
        g = max(g - g_offset, 0)
        b = max(b - b_offset, 0)

        hex_color = f"#{r:02X}{g:02X}{b:02X}"
        return (r, g, b, hex_color)