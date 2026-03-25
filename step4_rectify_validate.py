from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from step2_preprocess import ROOT, find_input_dir, imread_unicode, imwrite_unicode, to_gray, to_preview
from step3_localize_candidates import (
    detect_candidates,
    find_active_span,
    sample_side_lines,
    score_candidate,
    warp_from_box,
)


OUTPUT_DIR = ROOT / "results_step04_rectification"
ANALYSIS_WARP_SIZE = 320
NORMALIZED_SIZE = 256
PADDED_SIZE = 320


def warp_candidate(gray: np.ndarray, box: np.ndarray) -> np.ndarray:
    return warp_from_box(gray, box, cv2.INTER_LINEAR)


def resize_to_square(image: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)


def tighten_warp(gray_warp: np.ndarray) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    row_energy = gray_warp.astype(np.float32).std(axis=1)
    col_energy = gray_warp.astype(np.float32).std(axis=0)

    row_span = find_active_span(row_energy, alpha=0.58)
    col_span = find_active_span(col_energy, alpha=0.58)
    if row_span is None or col_span is None:
        normalized = resize_to_square(gray_warp, NORMALIZED_SIZE)
        return normalized, {
            "crop_applied": False,
            "crop_area_ratio": 1.0,
            "crop_x1": 0,
            "crop_y1": 0,
            "crop_x2": gray_warp.shape[1] - 1,
            "crop_y2": gray_warp.shape[0] - 1,
        }

    y1, y2 = row_span
    x1, x2 = col_span
    if x2 - x1 < gray_warp.shape[1] * 0.45 or y2 - y1 < gray_warp.shape[0] * 0.45:
        normalized = resize_to_square(gray_warp, NORMALIZED_SIZE)
        return normalized, {
            "crop_applied": False,
            "crop_area_ratio": 1.0,
            "crop_x1": 0,
            "crop_y1": 0,
            "crop_x2": gray_warp.shape[1] - 1,
            "crop_y2": gray_warp.shape[0] - 1,
        }

    crop = gray_warp[y1 : y2 + 1, x1 : x2 + 1]
    crop_area_ratio = crop.shape[0] * crop.shape[1] / float(gray_warp.shape[0] * gray_warp.shape[1])

    if crop_area_ratio > 0.96:
        normalized = resize_to_square(gray_warp, NORMALIZED_SIZE)
        return normalized, {
            "crop_applied": False,
            "crop_area_ratio": crop_area_ratio,
            "crop_x1": 0,
            "crop_y1": 0,
            "crop_x2": gray_warp.shape[1] - 1,
            "crop_y2": gray_warp.shape[0] - 1,
        }

    normalized = resize_to_square(crop, NORMALIZED_SIZE)
    return normalized, {
        "crop_applied": True,
        "crop_area_ratio": crop_area_ratio,
        "crop_x1": x1,
        "crop_y1": y1,
        "crop_x2": x2,
        "crop_y2": y2,
    }


def make_binary_variants(gray: np.ndarray) -> dict[str, np.ndarray]:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, dark_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, light_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), dtype=np.uint8)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
    light_mask = cv2.morphologyEx(light_mask, cv2.MORPH_OPEN, kernel)
    light_mask = cv2.morphologyEx(light_mask, cv2.MORPH_CLOSE, kernel)

    return {
        "dark_modules": dark_mask,
        "light_modules": light_mask,
    }


def validate_mask(mask: np.ndarray, polarity: str) -> dict[str, float | int | bool | str]:
    metrics = score_candidate(mask)
    fill = (mask > 0).astype(np.float32)
    overall_fill = float(np.mean(fill))

    h, w = fill.shape
    quadrants = [
        fill[: h // 2, : w // 2],
        fill[: h // 2, w // 2 :],
        fill[h // 2 :, : w // 2],
        fill[h // 2 :, w // 2 :],
    ]
    quadrant_fills = [float(np.mean(q)) for q in quadrants]
    qmin = min(quadrant_fills)
    qmax = max(quadrant_fills)

    passed = True
    passed = passed and 0.12 <= overall_fill <= 0.88
    passed = passed and qmin >= 0.06 and qmax <= 0.94
    passed = passed and float(metrics["max_side_density"]) >= 0.20

    return {
        "polarity": polarity,
        "score": float(metrics["score"]),
        "solid_pair_index": int(metrics["solid_pair_index"]),
        "overall_fill": overall_fill,
        "quadrant_min_fill": qmin,
        "quadrant_max_fill": qmax,
        "max_side_density": float(metrics["max_side_density"]),
        "passed": passed,
    }


def choose_best_polarity(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float | int | bool | str], dict[str, np.ndarray]]:
    variants = make_binary_variants(gray)
    validations = [validate_mask(mask, polarity) for polarity, mask in variants.items()]
    validations.sort(
        key=lambda item: (
            int(bool(item["passed"])),
            float(item["score"]),
            -abs(float(item["overall_fill"]) - 0.5),
        ),
        reverse=True,
    )
    best = validations[0]
    return gray, variants[str(best["polarity"])], best, variants


def smooth_signal(signal: np.ndarray) -> np.ndarray:
    kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
    kernel /= kernel.sum()
    return np.convolve(signal.astype(np.float32), kernel, mode="same")


def normalize_even_count(value: int) -> int:
    value = max(10, value)
    if value % 2 == 1:
        value += 1
    return min(144, value)


def count_modules_from_line(line: np.ndarray) -> int:
    signal = smooth_signal(line)
    binary = signal > float(np.mean(signal))
    transitions = int(np.count_nonzero(binary[1:] != binary[:-1]))
    return normalize_even_count(transitions + 1)


def estimate_count_from_projection(signal: np.ndarray, axis_size: int) -> int:
    centered = signal.astype(np.float32) - float(np.mean(signal))
    if np.max(np.abs(centered)) < 1e-3:
        return 10

    correlation = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
    correlation[:4] = 0
    upper = min(len(correlation), 48)
    lag = int(np.argmax(correlation[4:upper]) + 4)
    if lag <= 0:
        return 10

    estimated = int(round(axis_size / lag))
    return normalize_even_count(estimated)


def estimate_dimensions(gray: np.ndarray, mask: np.ndarray, solid_pair_index: int) -> dict[str, int]:
    band = max(8, mask.shape[0] // 16)
    lines, _ = sample_side_lines(mask, band)

    timing_side_indices = [((solid_pair_index + 2) % 4), ((solid_pair_index + 3) % 4)]
    top_or_bottom = [idx for idx in timing_side_indices if idx in (0, 2)]
    left_or_right = [idx for idx in timing_side_indices if idx in (1, 3)]

    if not top_or_bottom:
        top_or_bottom = [2]
    if not left_or_right:
        left_or_right = [1]

    timing_cols = count_modules_from_line(lines[top_or_bottom[0]])
    timing_rows = count_modules_from_line(lines[left_or_right[0]])

    projection_x = np.mean(np.abs(np.diff(gray.astype(np.float32), axis=1)), axis=0)
    projection_y = np.mean(np.abs(np.diff(gray.astype(np.float32), axis=0)), axis=1)
    pitch_cols = estimate_count_from_projection(projection_x, gray.shape[1])
    pitch_rows = estimate_count_from_projection(projection_y, gray.shape[0])

    rows = pitch_rows
    cols = pitch_cols
    if abs(rows - cols) <= 4:
        averaged = normalize_even_count(int(round((rows + cols) / 2)))
        rows = averaged
        cols = averaged

    if abs(timing_rows - rows) <= 2:
        rows = timing_rows
    if abs(timing_cols - cols) <= 2:
        cols = timing_cols

    return {
        "estimated_cols": cols,
        "estimated_rows": rows,
        "timing_cols": timing_cols,
        "timing_rows": timing_rows,
        "pitch_cols": pitch_cols,
        "pitch_rows": pitch_rows,
    }


def add_quiet_zone(mask: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray_padded = np.full((PADDED_SIZE, PADDED_SIZE), 255, dtype=np.uint8)
    mask_padded = np.zeros((PADDED_SIZE, PADDED_SIZE), dtype=np.uint8)

    margin = (PADDED_SIZE - NORMALIZED_SIZE) // 2
    gray_padded[margin : margin + NORMALIZED_SIZE, margin : margin + NORMALIZED_SIZE] = gray
    mask_padded[margin : margin + NORMALIZED_SIZE, margin : margin + NORMALIZED_SIZE] = mask
    return gray_padded, mask_padded


def draw_grid_overlay(gray: np.ndarray, rows: int, cols: int) -> np.ndarray:
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for idx in range(1, cols):
        x = int(round(idx * gray.shape[1] / cols))
        cv2.line(canvas, (x, 0), (x, gray.shape[0] - 1), (0, 180, 255), 1)
    for idx in range(1, rows):
        y = int(round(idx * gray.shape[0] / rows))
        cv2.line(canvas, (0, y), (gray.shape[1] - 1, y), (0, 180, 255), 1)

    return canvas


def draw_crop_overlay(gray: np.ndarray, crop_meta: dict[str, float | int | bool]) -> np.ndarray:
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if not bool(crop_meta["crop_applied"]):
        return canvas

    x1 = int(crop_meta["crop_x1"])
    y1 = int(crop_meta["crop_y1"])
    x2 = int(crop_meta["crop_x2"])
    y2 = int(crop_meta["crop_y2"])
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
    return canvas


def process_image(image_path: Path, output_dir: Path) -> dict[str, str | int | float]:
    image = imread_unicode(image_path)
    gray = to_gray(image)
    preview = to_preview(image)
    _, candidates = detect_candidates(gray)

    image_dir = output_dir / image_path.stem
    image_dir.mkdir(parents=True, exist_ok=True)
    imwrite_unicode(image_dir / "00_input_preview.png", preview)

    if not candidates:
        return {
            "file_name": image_path.name,
            "candidate_count": 0,
            "crop_applied": 0,
            "chosen_polarity": "none",
            "validation_pass": 0,
            "estimated_rows": 0,
            "estimated_cols": 0,
            "overall_fill": 0.0,
            "output_subdir": image_dir.name,
        }

    best = candidates[0]
    candidate_overlay = preview.copy()
    box = best["box"].astype(np.int32)
    cv2.polylines(candidate_overlay, [box], True, (0, 255, 255), 2)
    imwrite_unicode(image_dir / "10_best_candidate_overlay.png", candidate_overlay)

    analysis_warp = warp_candidate(gray, best["box"])
    analysis_warp = resize_to_square(analysis_warp, ANALYSIS_WARP_SIZE)
    imwrite_unicode(image_dir / "20_analysis_warp_gray.png", analysis_warp)

    tightened_gray, crop_meta = tighten_warp(analysis_warp)
    imwrite_unicode(image_dir / "21_analysis_crop_overlay.png", draw_crop_overlay(analysis_warp, crop_meta))
    imwrite_unicode(image_dir / "22_normalized_gray.png", tightened_gray)

    _, chosen_mask, validation, variants = choose_best_polarity(tightened_gray)
    imwrite_unicode(image_dir / "23_binary_dark_modules.png", variants["dark_modules"])
    imwrite_unicode(image_dir / "24_binary_light_modules.png", variants["light_modules"])
    imwrite_unicode(image_dir / "25_selected_binary.png", chosen_mask)

    dims = estimate_dimensions(tightened_gray, chosen_mask, int(validation["solid_pair_index"]))
    grid_overlay = draw_grid_overlay(tightened_gray, dims["estimated_rows"], dims["estimated_cols"])
    imwrite_unicode(image_dir / "26_grid_overlay.png", grid_overlay)

    gray_padded, mask_padded = add_quiet_zone(chosen_mask, tightened_gray)
    imwrite_unicode(image_dir / "27_padded_gray.png", gray_padded)
    imwrite_unicode(image_dir / "28_padded_binary.png", mask_padded)

    with (image_dir / "validation.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["key", "value"])
        for key, value in (
            ("chosen_polarity", validation["polarity"]),
            ("validation_pass", int(bool(validation["passed"]))),
            ("score", f"{float(validation['score']):.4f}"),
            ("solid_pair_index", int(validation["solid_pair_index"])),
            ("overall_fill", f"{float(validation['overall_fill']):.4f}"),
            ("quadrant_min_fill", f"{float(validation['quadrant_min_fill']):.4f}"),
            ("quadrant_max_fill", f"{float(validation['quadrant_max_fill']):.4f}"),
            ("max_side_density", f"{float(validation['max_side_density']):.4f}"),
            ("crop_applied", int(bool(crop_meta["crop_applied"]))),
            ("crop_area_ratio", f"{float(crop_meta['crop_area_ratio']):.4f}"),
            ("estimated_rows", int(dims["estimated_rows"])),
            ("estimated_cols", int(dims["estimated_cols"])),
            ("timing_rows", int(dims["timing_rows"])),
            ("timing_cols", int(dims["timing_cols"])),
            ("pitch_rows", int(dims["pitch_rows"])),
            ("pitch_cols", int(dims["pitch_cols"])),
        ):
            writer.writerow([key, value])

    return {
        "file_name": image_path.name,
        "candidate_count": len(candidates),
        "crop_applied": int(bool(crop_meta["crop_applied"])),
        "chosen_polarity": str(validation["polarity"]),
        "validation_pass": int(bool(validation["passed"])),
        "estimated_rows": int(dims["estimated_rows"]),
        "estimated_cols": int(dims["estimated_cols"]),
        "overall_fill": round(float(validation["overall_fill"]), 4),
        "output_subdir": image_dir.name,
    }


def main() -> None:
    input_dir = find_input_dir(ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int | float]] = []
    for image_path in sorted(input_dir.glob("*.png")):
        rows.append(process_image(image_path, OUTPUT_DIR))

    summary_path = OUTPUT_DIR / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "file_name",
                "candidate_count",
                "crop_applied",
                "chosen_polarity",
                "validation_pass",
                "estimated_rows",
                "estimated_cols",
                "overall_fill",
                "output_subdir",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Processed {len(rows)} images.")
    print(f"Saved outputs to: {OUTPUT_DIR}")
    print(f"Summary file: {summary_path}")


if __name__ == "__main__":
    main()
