"""Bound and pad a local Pi attachment for Muse without persisting pixels."""
import sys
from PIL import Image, ImageOps


def square(source):
    with Image.open(source, formats=("PNG", "JPEG", "WEBP", "GIF")) as frame:
        if frame.width * frame.height > 32_000_000:
            raise ValueError("Oversized image")
        frame.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        image = ImageOps.exif_transpose(frame).convert("RGBA")
        side = max(image.size)
        canvas = Image.new("RGB", (side, side), "white")
        canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2), image)
        return canvas


if __name__ == "__main__":
    square(sys.stdin.buffer).save(sys.stdout.buffer, "PNG")
