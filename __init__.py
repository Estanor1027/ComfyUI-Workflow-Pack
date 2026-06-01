"""
自定义节点插件

包含：
- 暗部取色描边 (DarkColorStroke)：输入带透明通道的图像，按规则取色后生成描边图像
- 保存透明PNG (SaveImageWithAlpha)：把图像 + alpha 保存为带透明通道的 PNG
"""

from .stroke_node import DarkColorStroke
from .save_image_alpha import SaveImageWithAlpha

NODE_CLASS_MAPPINGS = {
    "DarkColorStroke": DarkColorStroke,
    "SaveImageWithAlpha": SaveImageWithAlpha,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DarkColorStroke": "暗部取色描边",
    "SaveImageWithAlpha": "保存透明PNG",
}
