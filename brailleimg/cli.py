import shutil
import typing as T
from pathlib import Path

import click
import click_pathlib
import numpy as np
from PIL import Image

from brailleimg.conversion import (
    fmt_codepoint_blocks,
    fmt_codepoint_braille,
    img_to_text,
)
from brailleimg.dither import bayer, error_diffusion, quantize, random_noise
from brailleimg.preprocess import median_threshold, otsu_threshold
from brailleimg.util import fit_inside


def try_all_algorithms(img) -> None:
    for name, func in DITHER_ALGORITHMS.items():
        if name == "all":
            continue
        dithered_img = func(img)
        print(f"{name}:")
        print(img_to_text(dithered_img))
        print()
    exit(0)


DITHER_ALGORITHMS = {
    "quantize": quantize,
    "random-noise": random_noise,
    "bayer1": lambda img: bayer(img, order=1),
    "bayer2": lambda img: bayer(img, order=2),
    "bayer3": lambda img: bayer(img, order=3),
    "floyd-steinberg": lambda img: error_diffusion(img, "floyd-steinberg"),
    "atkinson": lambda img: error_diffusion(img, "atkinson"),
    "jarvis-judice-ninke": lambda img: error_diffusion(
        img, "jarvis-judice-ninke"
    ),
    "stucki": lambda img: error_diffusion(img, "stucki"),
    "burkes": lambda img: error_diffusion(img, "burkes"),
    "sierra2": lambda img: error_diffusion(img, "sierra2"),
    "sierra3": lambda img: error_diffusion(img, "sierra3"),
    "sierra2-4a": lambda img: error_diffusion(img, "sierra-2-4a"),
    "all": try_all_algorithms,
}


@click.command()
@click.argument("path", type=click_pathlib.Path(exists=True, dir_okay=False))
@click.option(
    "--width", type=int, help="maximum output width (in terminal columns)"
)
@click.option(
    "--height", type=int, help="maximum output height (in terminal lines)"
)
@click.option(
    "--threshold",
    default="128",
    type=str,
    help="'median', 'otsu', or numeric 0..255",
)
@click.option(
    "--dither",
    type=click.Choice(DITHER_ALGORITHMS.keys()),
    default=list(DITHER_ALGORITHMS.keys())[0],
    help="algorithm to quantize",
)
@click.option(
    "--invert",
    is_flag=True,
    help="output is meant to be viewed on a dark terminal",
)
@click.option(
    "-F",
    "--full-blocks",
    is_flag=True,
    help="use solid blocks (requires a capable font)",
)
@click.option(
    "--font-ar", default=0.5, type=float, help="adjust font aspect ratio"
)
def cli(
    width: T.Optional[int],
    height: T.Optional[int],
    threshold: str,
    dither: str,
    invert: bool,
    full_blocks: bool,
    font_ar: float,
    path: Path,
) -> None:
    """Convert image to braille."""
    if width is None:
        width = shutil.get_terminal_size().columns - 1
    if height is None:
        height = shutil.get_terminal_size().lines - 1
    bbox_width = width << 1
    bbox_height = height << 2

    pil_img = Image.open(path).convert("L")
    width, height = fit_inside(
        pil_img.width * (font_ar / 0.5),  # 4:2 in Braille characters
        pil_img.height,
        bbox_width,
        bbox_height,
    )
    pil_img = pil_img.resize((width, height), resample=Image.BILINEAR)
    img = np.array(pil_img, dtype=np.float32) / 255.0

    # Compute integer threshold (0..255) via median/otsu or numeric input
    match threshold.strip().lower():
        case "median":
            arr_uint8 = (img * 255).astype(np.uint8)
            threshold_int = median_threshold(arr_uint8)
        case "otsu":
            arr_uint8 = (img * 255).astype(np.uint8)
            threshold_int = otsu_threshold(arr_uint8)
        case _:
            try:
                threshold_int = int(threshold)
            except ValueError:
                raise click.UsageError("Invalid --threshold value.")

    # Normalize and apply optional inversion
    threshold_float = threshold_int / 255.0
    if invert:
        threshold_float = 1 - threshold_float
        img = 1 - img

    # Shift image by threshold before dithering
    img = img + 0.5 - threshold_float
    img = DITHER_ALGORITHMS[dither](img)

    print(
        img_to_text(
            img,
            fmt_codepoint=fmt_codepoint_blocks
            if full_blocks
            else fmt_codepoint_braille,
        ),
        end="",
    )
