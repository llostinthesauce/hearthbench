"""Muse 1.5 image prep should preserve the screenshot and its orientation."""
import io

import pytest
from PIL import Image

from scripts.muse_square import square


@pytest.mark.parametrize("size", [(25, 50), (50, 25), (50, 50), (3100, 200)])
def test_bounds_and_padding(size):
    source = io.BytesIO()
    Image.new("RGB", size, "red").save(source, "PNG")
    source.seek(0)
    result = square(source)
    side = min(1536, max(size))
    assert result.size == (side, side)
    assert result.getpixel((side // 2, side // 2)) == (255, 0, 0)
    if size[0] != size[1]:
        assert result.getpixel((0, 0)) == (255, 255, 255)
        edge = (0, side // 2) if size[0] > size[1] else (side // 2, 0)
        assert result.getpixel(edge) == (255, 0, 0)
