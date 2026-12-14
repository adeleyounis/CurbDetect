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


def extract_crop(image, u, v, side, mirror=False):
    H, W = image.shape[:2]

    x0 = round(u - side / 2)
    y0 = round(v - side / 2)

    xx = np.clip(np.arange(x0, x0 + side), 0, W - 1)
    yy = np.clip(np.arange(y0, y0 + side), 0, H - 1)

    crop = Image.fromarray(image[np.ix_(yy, xx)])

    if mirror:
        crop = ImageOps.mirror(crop)

    return crop