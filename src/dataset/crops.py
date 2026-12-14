from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

def image_path(row, root):

    local = (
        root
        / "data_2d_raw"
        / row["seq"]
        / f"image_{int(row['cam_id']):02d}"
        / "data_rect"
        / f"{int(row['frame']):010d}.png"
    )

    if local.is_file():
        return local

    path = Path(row["image_path"])

    if path.is_file():
        return path

    raise FileNotFoundError(
        f"Image missing: {local} (original: {path})"
    )

@lru_cache(maxsize=4)
def load_image(path, grayscale=False):
    with Image.open(path) as im:
        if grayscale:
            return np.asarray(ImageOps.grayscale(im)).copy()

        return np.asarray(im.convert("RGB")).copy()