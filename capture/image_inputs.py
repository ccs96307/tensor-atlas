"""Shared 16 × 16 RGB inputs for miniature vision traces."""

from PIL import Image, ImageOps
import torch

SIZE = 16


def read_image(path=None):
    if path is not None:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC).tobytes()
    return bytes(channel for y in range(SIZE) for x in range(SIZE) for channel in (
        (255, 218, 144) if (x - 10) ** 2 + (y - 4) ** 2 <= 9 else
        (108, 214, 207) if y >= 12 + (x % 5) // 2 else
        (96, 131, 221) if y >= 10 - x // 5 else (36 + y * 3, 28 + y * 2, 67 + y * 4)
    ))


def pixel_tensor(rgb):
    return (torch.tensor(list(rgb), dtype=torch.float32).reshape(SIZE, SIZE, 3).permute(2, 0, 1) / 127.5 - 1).unsqueeze(0)
