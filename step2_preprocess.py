from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFile


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results_step02_preprocess"
ImageFile.LOAD_TRUNCATED_IMAGES = True


def find_input_dir(root: Path) -> Path:
    for name in ("Data", "data"):
        candidate = root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find a Data/data directory.")


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is not None:
        return image

    with Image.open(path) as pil_image:
        if pil_image.mode == "RGBA":
            rgba = np.array(pil_image)
            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        if pil_image.mode == "RGB":
            rgb = np.array(pil_image)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if pil_image.mode in {"L", "I;16", "I"}:
            return np.array(pil_image.convert("L"))
        converted = np.array(pil_image.convert("RGBA"))
        return cv2.cvtColor(converted, cv2.COLOR_RGBA2BGRA)

    raise ValueError(f"Failed to read image: {path}")


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"Failed to encode image: {path}")
    encoded.tofile(str(path))


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_preview(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def preprocess(gray: np.ndarray) -> dict[str, np.ndarray]:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 0)

    adaptive_mean = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8,
    )
    adaptive_gaussian = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        6,
    )
    _, otsu = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    return {
        "01_gray": gray,
        "02_clahe": clahe,
        "03_blur": blur,
        "04_binary_mean_inv": adaptive_mean,
        "05_binary_gaussian_inv": adaptive_gaussian,
        "06_binary_otsu_inv": otsu,
    }


def process_image(image_path: Path, output_dir: Path) -> dict[str, str | int]:
    image = imread_unicode(image_path)
    gray = to_gray(image)
    preview = to_preview(image)
    variants = preprocess(gray)

    image_dir = output_dir / image_path.stem
    imwrite_unicode(image_dir / "00_input_preview.png", preview)
    for name, variant in variants.items():
        imwrite_unicode(image_dir / f"{name}.png", variant)

    channel_count = 1 if image.ndim == 2 else int(image.shape[2])
    height, width = gray.shape[:2]
    return {
        "file_name": image_path.name,
        "width": width,
        "height": height,
        "channels": channel_count,
        "output_subdir": image_dir.name,
    }


def main() -> None:
    input_dir = find_input_dir(ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int]] = []
    for image_path in sorted(input_dir.glob("*.png")):
        rows.append(process_image(image_path, OUTPUT_DIR))

    summary_path = OUTPUT_DIR / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["file_name", "width", "height", "channels", "output_subdir"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Processed {len(rows)} images.")
    print(f"Saved outputs to: {OUTPUT_DIR}")
    print(f"Summary file: {summary_path}")


if __name__ == "__main__":
    main()
