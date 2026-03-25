from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from step2_preprocess import (
    ROOT,
    find_input_dir,
    imread_unicode,
    imwrite_unicode,
    preprocess,
    to_gray,
    to_preview,
)


OUTPUT_DIR = ROOT / "results_step03_localization"
WARP_SIZE = 192
TOP_CANDIDATES = 3


def order_points_clockwise(points: np.ndarray) -> np.ndarray:
    pts = points.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def warp_from_box(image: np.ndarray, box: np.ndarray, interpolation: int) -> np.ndarray:
    src = order_points_clockwise(box)
    dst = np.array(
        [
            [0, 0],
            [WARP_SIZE - 1, 0],
            [WARP_SIZE - 1, WARP_SIZE - 1],
            [0, WARP_SIZE - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, matrix, (WARP_SIZE, WARP_SIZE), flags=interpolation)


def build_warp_matrices(box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src = order_points_clockwise(box)
    dst = np.array(
        [
            [0, 0],
            [WARP_SIZE - 1, 0],
            [WARP_SIZE - 1, WARP_SIZE - 1],
            [0, WARP_SIZE - 1],
        ],
        dtype=np.float32,
    )
    forward = cv2.getPerspectiveTransform(src, dst)
    inverse = cv2.getPerspectiveTransform(dst, src)
    return forward, inverse


def prepare_masks(gray: np.ndarray) -> dict[str, np.ndarray]:
    variants = preprocess(gray)
    prepared: dict[str, np.ndarray] = {}
    close_kernel = np.ones((5, 5), dtype=np.uint8)
    dilate_kernel = np.ones((3, 3), dtype=np.uint8)

    for key in (
        "04_binary_mean_inv",
        "05_binary_gaussian_inv",
        "06_binary_otsu_inv",
    ):
        mask = variants[key]
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        mask = cv2.dilate(mask, dilate_kernel, iterations=1)
        prepared[key] = mask

    return prepared


def sample_side_lines(mask: np.ndarray, thickness: int) -> tuple[list[np.ndarray], list[float]]:
    fg = (mask > 0).astype(np.float32)
    lines = [
        np.mean(fg[:thickness, :], axis=0),
        np.mean(fg[:, -thickness:], axis=1),
        np.mean(fg[-thickness:, :], axis=0),
        np.mean(fg[:, :thickness], axis=1),
    ]
    densities = [
        float(np.mean(fg[:thickness, :])),
        float(np.mean(fg[:, -thickness:])),
        float(np.mean(fg[-thickness:, :])),
        float(np.mean(fg[:, :thickness])),
    ]
    return lines, densities


def transition_ratio(line: np.ndarray) -> float:
    binary = line > 0.5
    if binary.size < 2:
        return 0.0
    return float(np.count_nonzero(binary[1:] != binary[:-1]) / (binary.size - 1))


def longest_true_span(mask: np.ndarray) -> tuple[int, int] | None:
    best_start = -1
    best_end = -1
    start = -1
    for idx, value in enumerate(mask):
        if value and start < 0:
            start = idx
        elif not value and start >= 0:
            if idx - start > best_end - best_start:
                best_start = start
                best_end = idx - 1
            start = -1
    if start >= 0 and len(mask) - start > best_end - best_start:
        best_start = start
        best_end = len(mask) - 1
    if best_start < 0:
        return None
    return best_start, best_end


def find_active_span(energy: np.ndarray, alpha: float = 0.55) -> tuple[int, int] | None:
    if energy.size < 8:
        return None

    kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
    kernel /= kernel.sum()
    smoothed = np.convolve(energy.astype(np.float32), kernel, mode="same")

    low = float(smoothed.min())
    high = float(smoothed.max())
    if high - low < 8.0:
        return None

    threshold = low + alpha * (high - low)
    active = smoothed > threshold

    # Fill short gaps so the inner code region stays contiguous.
    active_u8 = active.astype(np.uint8)[None, :]
    active_u8 = cv2.morphologyEx(active_u8, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    span = longest_true_span(active_u8.reshape(-1).astype(bool))
    if span is None:
        return None
    return span


def refine_box_by_texture(box: np.ndarray, warped_gray: np.ndarray) -> tuple[np.ndarray | None, dict[str, float | bool]]:
    row_energy = warped_gray.astype(np.float32).std(axis=1)
    col_energy = warped_gray.astype(np.float32).std(axis=0)

    row_span = find_active_span(row_energy)
    col_span = find_active_span(col_energy)
    if row_span is None or col_span is None:
        return None, {"refined": False}

    y1, y2 = row_span
    x1, x2 = col_span
    if x2 - x1 < WARP_SIZE * 0.40 or y2 - y1 < WARP_SIZE * 0.40:
        return None, {"refined": False}

    area_ratio = ((x2 - x1 + 1) * (y2 - y1 + 1)) / float(WARP_SIZE * WARP_SIZE)
    if area_ratio >= 0.78:
        return None, {"refined": False, "refine_area_ratio": area_ratio}

    inset = min(x1, y1, WARP_SIZE - 1 - x2, WARP_SIZE - 1 - y2)
    if inset < 8:
        return None, {"refined": False, "refine_area_ratio": area_ratio}

    inner = warped_gray[y1 : y2 + 1, x1 : x2 + 1].astype(np.float32)
    outer = warped_gray.astype(np.float32).copy()
    outer[y1 : y2 + 1, x1 : x2 + 1] = np.nan

    inner_mean = float(np.mean(inner))
    outer_mean = float(np.nanmean(outer))
    inner_std = float(np.std(inner))
    outer_std = float(np.nanstd(outer))

    if outer_mean + 18.0 >= inner_mean or outer_std + 12.0 >= inner_std:
        return None, {
            "refined": False,
            "refine_area_ratio": area_ratio,
            "outer_mean": outer_mean,
            "inner_mean": inner_mean,
            "outer_std": outer_std,
            "inner_std": inner_std,
        }

    _, inverse = build_warp_matrices(box)
    refined_warp_box = np.array(
        [
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2],
        ],
        dtype=np.float32,
    )
    refined_box = cv2.perspectiveTransform(refined_warp_box[None, :, :], inverse)[0]
    return refined_box.astype(np.float32), {
        "refined": True,
        "refine_area_ratio": area_ratio,
        "outer_mean": outer_mean,
        "inner_mean": inner_mean,
        "outer_std": outer_std,
        "inner_std": inner_std,
    }


def score_candidate(mask: np.ndarray) -> dict[str, float | int]:
    band = max(6, WARP_SIZE // 16)
    lines, densities = sample_side_lines(mask, band)
    transitions = [transition_ratio(line) for line in lines]

    overall_fill = float(np.mean(mask > 0))
    inner = mask[band:-band, band:-band]
    inner_fill = float(np.mean(inner > 0)) if inner.size else overall_fill

    best_score = -1e9
    best_pair = -1
    for idx in range(4):
        solid_pair = (idx, (idx + 1) % 4)
        timing_pair = ((idx + 2) % 4, (idx + 3) % 4)

        solid_density = (densities[solid_pair[0]] + densities[solid_pair[1]]) / 2.0
        solid_transition_penalty = (
            transitions[solid_pair[0]] + transitions[solid_pair[1]]
        ) / 2.0
        timing_transition = (
            transitions[timing_pair[0]] + transitions[timing_pair[1]]
        ) / 2.0
        timing_density = (densities[timing_pair[0]] + densities[timing_pair[1]]) / 2.0

        score = 0.0
        score += solid_density * 2.0
        score += timing_transition * 1.8
        score += timing_density * 0.5
        score -= solid_transition_penalty * 1.3
        score -= abs(inner_fill - 0.28) * 0.8
        score -= abs(overall_fill - 0.22) * 0.4

        if score > best_score:
            best_score = score
            best_pair = idx

    return {
        "score": float(best_score),
        "solid_pair_index": int(best_pair),
        "overall_fill": overall_fill,
        "inner_fill": inner_fill,
        "max_side_density": float(max(densities)),
    }


def box_to_aabb(box: np.ndarray) -> tuple[float, float, float, float]:
    xs = box[:, 0]
    ys = box[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def aabb_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    if denom <= 0:
        return 0.0
    return inter_area / denom


def deduplicate_candidates(candidates: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
        overlaps = [
            aabb_iou(candidate["aabb"], existing["aabb"])
            for existing in kept
        ]
        if overlaps and max(overlaps) > 0.6:
            continue
        kept.append(candidate)
    return kept


def detect_candidates(gray: np.ndarray) -> tuple[dict[str, np.ndarray], list[dict]]:
    masks = prepare_masks(gray)
    candidates: list[dict] = []

    for variant_name, mask in masks.items():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 80:
                continue

            rect = cv2.minAreaRect(contour)
            (_, _), (width, height), _ = rect
            if min(width, height) < 12:
                continue

            aspect_ratio = max(width, height) / max(min(width, height), 1e-6)
            if aspect_ratio > 2.5:
                continue

            box = cv2.boxPoints(rect).astype(np.float32)
            bbox_area = max(width * height, 1.0)
            fill_ratio = area / bbox_area
            if fill_ratio < 0.02 or fill_ratio > 1.10:
                continue

            initial_box = box.copy()
            warped_gray_outer = warp_from_box(gray, box, cv2.INTER_LINEAR)
            refined_box, refine_meta = refine_box_by_texture(box, warped_gray_outer)
            if refined_box is not None:
                box = refined_box

            warped_mask = warp_from_box(mask, box, cv2.INTER_NEAREST)
            warped_gray = warp_from_box(gray, box, cv2.INTER_LINEAR)
            metrics = score_candidate(warped_mask)

            if metrics["max_side_density"] < 0.18:
                continue

            score = float(metrics["score"])
            score += min(0.3, area / 4000.0)
            score -= abs(aspect_ratio - 1.0) * 0.35

            candidate = {
                "variant": variant_name,
                "score": score,
                "area": area,
                "aspect_ratio": float(aspect_ratio),
                "fill_ratio": float(fill_ratio),
                "box": box,
                "initial_box": initial_box,
                "aabb": box_to_aabb(box),
                "warped_mask": warped_mask,
                "warped_gray": warped_gray,
                "outer_warped_gray": warped_gray_outer,
                "refined": bool(refine_meta.get("refined", False)),
                "refine_area_ratio": float(refine_meta.get("refine_area_ratio", 1.0)),
            }
            candidates.append(candidate)

    return masks, deduplicate_candidates(candidates)


def draw_candidates(preview: np.ndarray, candidates: list[dict], limit: int | None = None) -> np.ndarray:
    canvas = preview.copy()
    use_candidates = candidates if limit is None else candidates[:limit]

    for idx, candidate in enumerate(use_candidates, start=1):
        box = candidate["box"].astype(np.int32)
        color = (0, 255, 255) if idx == 1 else (0, 200, 0)
        cv2.polylines(canvas, [box], True, color, 2)

        anchor = tuple(box[np.argmin(box[:, 1] + box[:, 0])])
        label = f"{idx}:{candidate['score']:.2f}"
        cv2.putText(
            canvas,
            label,
            anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def draw_refinement_comparison(preview: np.ndarray, candidate: dict | None) -> np.ndarray:
    canvas = preview.copy()
    if not candidate:
        return canvas

    if candidate.get("refined"):
        initial_box = candidate["initial_box"].astype(np.int32)
        cv2.polylines(canvas, [initial_box], True, (255, 255, 0), 2)

    refined_box = candidate["box"].astype(np.int32)
    cv2.polylines(canvas, [refined_box], True, (0, 255, 255), 2)
    return canvas


def write_candidate_table(path: Path, candidates: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "rank",
                "variant",
                "score",
                "area",
                "aspect_ratio",
                "fill_ratio",
                "refined",
                "refine_area_ratio",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
        )
        for idx, candidate in enumerate(candidates, start=1):
            x1, y1, x2, y2 = candidate["aabb"]
            writer.writerow(
                [
                    idx,
                    candidate["variant"],
                    f"{candidate['score']:.4f}",
                    f"{candidate['area']:.1f}",
                    f"{candidate['aspect_ratio']:.4f}",
                    f"{candidate['fill_ratio']:.4f}",
                    int(candidate["refined"]),
                    f"{candidate['refine_area_ratio']:.4f}",
                    f"{x1:.1f}",
                    f"{y1:.1f}",
                    f"{x2:.1f}",
                    f"{y2:.1f}",
                ]
            )


def process_image(image_path: Path, output_dir: Path) -> dict[str, str | int | float]:
    image = imread_unicode(image_path)
    gray = to_gray(image)
    preview = to_preview(image)
    masks, candidates = detect_candidates(gray)

    image_dir = output_dir / image_path.stem
    image_dir.mkdir(parents=True, exist_ok=True)

    imwrite_unicode(image_dir / "00_input_preview.png", preview)
    for idx, (variant_name, mask) in enumerate(masks.items(), start=1):
        imwrite_unicode(image_dir / f"{idx:02d}_{variant_name}_morph.png", mask)

    overlay_all = draw_candidates(preview, candidates)
    overlay_best = draw_candidates(preview, candidates, limit=1)
    imwrite_unicode(image_dir / "10_candidates_all.png", overlay_all)
    imwrite_unicode(image_dir / "11_best_candidate.png", overlay_best)
    comparison = draw_refinement_comparison(preview, candidates[0] if candidates else None)
    imwrite_unicode(image_dir / "12_best_candidate_refinement.png", comparison)

    for rank, candidate in enumerate(candidates[:TOP_CANDIDATES], start=1):
        if candidate.get("refined"):
            imwrite_unicode(
                image_dir / f"19_candidate_{rank:02d}_outer_warped_gray.png",
                candidate["outer_warped_gray"],
            )
        imwrite_unicode(
            image_dir / f"20_candidate_{rank:02d}_warped_gray.png",
            candidate["warped_gray"],
        )
        imwrite_unicode(
            image_dir / f"21_candidate_{rank:02d}_warped_mask.png",
            candidate["warped_mask"],
        )

    write_candidate_table(image_dir / "candidates.csv", candidates)

    if candidates:
        best = candidates[0]
        best_variant = str(best["variant"])
        best_score = float(best["score"])
        best_refined = int(best.get("refined", False))
    else:
        best_variant = "none"
        best_score = -1.0
        best_refined = 0

    return {
        "file_name": image_path.name,
        "candidate_count": len(candidates),
        "best_variant": best_variant,
        "best_score": round(best_score, 4),
        "best_refined": best_refined,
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
                "best_variant",
                "best_score",
                "best_refined",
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
