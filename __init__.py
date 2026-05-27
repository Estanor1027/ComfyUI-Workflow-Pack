"""
暗色提取 - ComfyUI 自定义节点插件

从输入图像中提取暗部区域的平均颜色，输出 R/G/B 值和 HEX 色值。
"""

from .dark_color_node import DarkColorNode

NODE_CLASS_MAPPINGS = {
    "DarkColorNode": DarkColorNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DarkColorNode": "暗色提取",
}
