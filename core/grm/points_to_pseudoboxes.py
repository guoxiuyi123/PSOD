"""基于严格点监督的 SAM-Point 与几何修正模块（GRM）伪框生成流水线。

严格遵循单点监督协议：
- 默认禁止输入标注包含 bbox / area / segmentation 等真实边界框几何字段；
- 完全移除任何基于 GT 面积的引导选框与缩放逻辑；
- 支持 SAM-Point 基线模式（mode="sam_point"）与完整 GRM 模式（mode="grm"），
  并提供各子阶段独立消融开关及离线计算成本元信息导出。
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from .sam_point_adapter import compute_reliability_score

FORBIDDEN_GT_GEOM_KEYS = ("bbox", "area", "segmentation", "true_bbox")


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def _extract_point_from_keypoints(keypoints: List[float]) -> Optional[Tuple[float, float]]:
    if not keypoints:
        return None
    if len(keypoints) % 3 != 0:
        if len(keypoints) >= 2:
            return float(keypoints[0]), float(keypoints[1])
        return None
    for i in range(0, len(keypoints), 3):
        x, y, v = keypoints[i], keypoints[i + 1], keypoints[i + 2]
        if v > 0:
            return float(x), float(y)
    x, y = keypoints[0], keypoints[1]
    return float(x), float(y)


def _validate_and_extract_point(
    ann: Dict[str, Any],
    strict_point_only: bool,
) -> Optional[Tuple[float, float]]:
    """校验标注是否符合严格点监督协议，并提取合法点坐标。"""
    if strict_point_only:
        leaked = [k for k in FORBIDDEN_GT_GEOM_KEYS if k in ann]
        if leaked:
            raise ValueError(
                f"检测到输入标注包含禁止的几何字段 {leaked}（ann_id={ann.get('id')}）。"
                "请先运行 `python scripts/convert_coco_to_points.py --coco-json ... --out-json ...` "
                "剥离 bbox/area/segmentation 后再生成伪框。"
            )

    if isinstance(ann.get("point"), list) and len(ann["point"]) == 2:
        return float(ann["point"][0]), float(ann["point"][1])
    if isinstance(ann.get("keypoints"), list):
        pt = _extract_point_from_keypoints(ann["keypoints"])
        if pt is not None:
            return pt

    if not strict_point_only and isinstance(ann.get("bbox"), list) and len(ann["bbox"]) == 4:
        x, y, w, h = [float(v) for v in ann["bbox"]]
        return float(x + w / 2.0), float(y + h / 2.0)

    if strict_point_only:
        raise ValueError(
            f"严格点监督模式下标注缺少合法 `point` 或 `keypoints` 字段（ann_id={ann.get('id')}）。"
        )
    return None


def _fallback_prior_bbox_xywh(
    point_xy: Tuple[float, float],
    image_wh: Tuple[int, int],
    default_box_size: float,
) -> Tuple[float, float, float, float]:
    w_img, h_img = image_wh
    cx, cy = point_xy
    half = float(default_box_size) / 2.0
    x1 = max(0.0, cx - half)
    y1 = max(0.0, cy - half)
    x2 = min(float(w_img), cx + half)
    y2 = min(float(h_img), cy + half)
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def _group_annotations_by_image_id(annotations: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        image_id = ann.get("image_id", None)
        if isinstance(image_id, int):
            groups[image_id].append(ann)
    return groups


def compute_reliability_scale(
    reliability: float,
    scale_min: float = 1.02,
    scale_max: float = 1.20,
) -> float:
    """可靠性引导的有界尺度校准（论文式 (4)）。

    低可靠性伪框获得适度上下文扩展（靠近 scale_max），高可靠性伪框保持保守调整（靠近 scale_min）。
    """
    q = float(np.clip(float(reliability), 0.0, 1.0))
    s_min = float(scale_min)
    s_max = float(scale_max)
    if s_max < s_min:
        s_min, s_max = s_max, s_min
    raw = s_min + (s_max - s_min) * (1.0 - q)
    return float(np.clip(raw, s_min, s_max))


def run_points_to_pseudoboxes(
    coco_json: Path,
    image_root: Path,
    out_dir: Path,
    weights: Optional[Path] = None,
    device: Optional[str] = None,
    default_box_size: float = 32.0,
    output_name: Optional[str] = None,
    max_images: Optional[int] = None,
    trim: bool = False,
    mode: str = "grm",
    strict_point_only: bool = True,
    use_jitter: bool = True,
    num_jitter: int = 5,
    jitter_radius: float = 3.0,
    use_multicriteria: bool = True,
    score_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
    use_iter_refine: bool = True,
    refine_steps: int = 3,
    quality_retention: float = 0.9,
    conv_eps: float = 0.02,
    use_scale_calib: bool = True,
    scale_min: float = 1.02,
    scale_max: float = 1.20,
    score_thresh: float = 0.3,
    adapter: Any = None,
) -> int:
    """运行严格点监督伪框生成流水线并写出结果 JSON 与离线耗时元信息。"""
    if mode not in {"sam_point", "grm"}:
        raise ValueError(f"不支持的模式: {mode}，仅支持 'sam_point' 或 'grm'")

    coco = _load_json(coco_json)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    # 预先执行协议校验，在加载 SAM 权重前快速失败
    for ann in annotations:
        if isinstance(ann, dict):
            _validate_and_extract_point(ann, strict_point_only=strict_point_only)

    if adapter is None:
        from .sam_point_adapter import SamPointAdapter

        adapter = SamPointAdapter(checkpoint=weights, device=device)

    image_id_to_info: Dict[int, Dict[str, Any]] = {
        int(im["id"]): im
        for im in images
        if isinstance(im, dict) and isinstance(im.get("id", None), int)
    }

    groups = _group_annotations_by_image_id(annotations)

    total_anns = 0
    failed_anns = 0
    refined_anns = 0
    processed_images = 0
    processed_image_ids: set[int] = set()
    total_images = len(groups) if max_images is None else min(len(groups), int(max_images))

    t_start = time.perf_counter()

    for image_id in tqdm(sorted(groups.keys()), total=total_images, desc=f"Generating pseudo boxes ({mode})", unit="img"):
        if max_images is not None and processed_images >= int(max_images):
            break

        anns = groups[image_id]
        im_info = image_id_to_info.get(image_id, None)
        if not im_info:
            continue

        file_name = im_info.get("file_name", None)
        if not isinstance(file_name, str) or not file_name:
            continue

        image_path = image_root / file_name
        if not image_path.exists():
            continue

        from PIL import Image

        with Image.open(str(image_path)) as im:
            im = im.convert("RGB")
            img_rgb = np.array(im)
            w_img, h_img = im.size

        adapter.set_image(img_rgb)
        for ann in anns:
            point_xy = _validate_and_extract_point(ann, strict_point_only=strict_point_only)
            if point_xy is None:
                continue
            total_anns += 1

            score = 0.0
            area_ratio = 0.0
            compactness = 0.0
            scale_rationality = 0.0
            reliability = 0.0

            try:
                if mode == "sam_point":
                    res = adapter.predict_point(point_xy, multimask_output=True)
                else:
                    eff_jitter = int(num_jitter) if use_jitter else 0
                    res = adapter.predict_point_enhanced(
                        point_xy,
                        num_jitter=eff_jitter,
                        jitter_radius=float(jitter_radius),
                        weights=score_weights,
                        use_multicriteria=use_multicriteria,
                    )

                bbox_xywh = res.bbox_xywh
                score = float(res.score)
                area_ratio = float(res.mask_area_ratio)
                compactness = float(res.compactness)
                reliability, scale_rationality = compute_reliability_score(
                    score=score,
                    compactness=compactness,
                    mask_area_ratio=area_ratio,
                    bbox_xywh=bbox_xywh,
                    anchor_xy=point_xy,
                    weights=score_weights,
                )

                # 阶段三：质量约束迭代框精修（论文式 (2)-(3)）
                if mode == "grm" and use_iter_refine and score >= float(score_thresh):
                    curr_bbox = bbox_xywh
                    curr_quality = reliability if use_multicriteria else float(np.clip(score, 0.0, 1.0))
                    did_refine = False

                    for _ in range(int(refine_steps)):
                        x0, y0, w0, h0 = curr_bbox
                        if w0 <= 0.0 or h0 <= 0.0:
                            break
                        box_xyxy = (x0, y0, x0 + w0, y0 + h0)
                        try:
                            box_res = adapter.predict_box_refine(
                                box_xyxy,
                                anchor_xy=point_xy,
                                weights=score_weights,
                            )
                        except Exception:
                            break

                        next_rel, next_rat = compute_reliability_score(
                            score=box_res.score,
                            compactness=box_res.compactness,
                            mask_area_ratio=box_res.mask_area_ratio,
                            bbox_xywh=box_res.bbox_xywh,
                            anchor_xy=point_xy,
                            weights=score_weights,
                        )
                        next_quality = next_rel if use_multicriteria else float(np.clip(box_res.score, 0.0, 1.0))

                        # 质量保持门控：Q_{t+1} >= eta * Q_t
                        if next_quality < float(quality_retention) * curr_quality:
                            break

                        new_bbox = box_res.bbox_xywh
                        prev_w, prev_h = curr_bbox[2], curr_bbox[3]
                        new_w, new_h = new_bbox[2], new_bbox[3]
                        curr_bbox = new_bbox
                        curr_quality = next_quality
                        bbox_xywh = new_bbox
                        score = float(box_res.score)
                        area_ratio = float(box_res.mask_area_ratio)
                        compactness = float(box_res.compactness)
                        scale_rationality = next_rat
                        reliability = next_rel
                        did_refine = True

                        # 收敛判定：相邻两轮宽高相对变化均低于 epsilon
                        if prev_w > 0.0 and prev_h > 0.0:
                            w_change = abs(new_w - prev_w) / prev_w
                            h_change = abs(new_h - prev_h) / prev_h
                            if w_change < float(conv_eps) and h_change < float(conv_eps):
                                break

                    if did_refine:
                        refined_anns += 1

            except Exception:
                failed_anns += 1
                bbox_xywh = _fallback_prior_bbox_xywh(
                    point_xy=point_xy,
                    image_wh=(w_img, h_img),
                    default_box_size=float(default_box_size),
                )
                score = 0.0
                area_ratio = 0.0
                compactness = 0.0
                scale_rationality = 0.0
                reliability = 0.0

            if score < float(score_thresh) or (area_ratio > 0.0 and area_ratio < 0.0005):
                failed_anns += 1
                bbox_xywh = _fallback_prior_bbox_xywh(
                    point_xy=point_xy,
                    image_wh=(w_img, h_img),
                    default_box_size=float(default_box_size),
                )
                score = 0.0
                reliability = 0.0

            x, y, w, h = [float(v) for v in bbox_xywh]

            # 阶段四：纯可靠性引导的有界尺度校准（论文式 (4)，零 GT 依赖）
            if mode == "grm" and use_scale_calib:
                scale = compute_reliability_scale(
                    reliability=reliability,
                    scale_min=scale_min,
                    scale_max=scale_max,
                )
            else:
                scale = 1.0

            cx = x + w / 2.0
            cy = y + h / 2.0
            new_w = w * scale
            new_h = h * scale

            x = max(0.0, cx - new_w / 2.0)
            y = max(0.0, cy - new_h / 2.0)
            w = max(0.0, min(float(w_img) - x, new_w))
            h = max(0.0, min(float(h_img) - y, new_h))

            ann["bbox"] = [float(x), float(y), float(w), float(h)]
            ann["area"] = float(w * h)
            ann["sam_score"] = float(score)
            ann["sam_compactness"] = float(compactness)
            ann["scale_rationality"] = float(scale_rationality)
            ann["reliability"] = float(reliability)
            ann["scale_factor"] = float(scale)

        adapter.reset_image()
        processed_images += 1
        processed_image_ids.add(int(image_id))

    elapsed_sec = time.perf_counter() - t_start

    if trim and processed_image_ids:
        coco["images"] = [im for im in images if isinstance(im, dict) and im.get("id", None) in processed_image_ids]
        coco["annotations"] = [
            ann for ann in annotations if isinstance(ann, dict) and ann.get("image_id", None) in processed_image_ids
        ]

    filtered_count = 0
    filtered_anns = []
    for ann in coco["annotations"]:
        if not isinstance(ann, dict):
            continue
        s = float(ann.get("sam_score", 0.0))
        if s < float(score_thresh):
            filtered_count += 1
            continue
        filtered_anns.append(ann)
    coco["annotations"] = filtered_anns
    coco["point_protocol"] = "pseudo_from_strict_point_v1"

    out_name = output_name if output_name is not None else f"{coco_json.stem}_pseudo.json"
    out_path = out_dir / out_name
    _save_json(out_path, coco)

    kept_count = len(filtered_anns)
    retention_rate = float(kept_count / total_anns) if total_anns > 0 else 0.0
    ms_per_img = (elapsed_sec * 1000.0 / processed_images) if processed_images > 0 else 0.0
    meta = {
        "mode": mode,
        "strict_point_only": bool(strict_point_only),
        "images": processed_images,
        "total_anns": total_anns,
        "kept_anns": kept_count,
        "filtered_anns": filtered_count,
        "failed_anns": failed_anns,
        "refined_anns": refined_anns,
        "retention_rate": retention_rate,
        "elapsed_sec": elapsed_sec,
        "ms_per_image": ms_per_img,
        "params": {
            "use_jitter": bool(use_jitter),
            "num_jitter": int(num_jitter),
            "jitter_radius": float(jitter_radius),
            "use_multicriteria": bool(use_multicriteria),
            "score_weights": [float(v) for v in score_weights],
            "use_iter_refine": bool(use_iter_refine),
            "refine_steps": int(refine_steps),
            "quality_retention": float(quality_retention),
            "conv_eps": float(conv_eps),
            "use_scale_calib": bool(use_scale_calib),
            "scale_min": float(scale_min),
            "scale_max": float(scale_max),
            "score_thresh": float(score_thresh),
        },
    }
    _save_json(out_path.with_suffix(".meta.json"), meta)

    print(str(out_path))
    print(
        f"images={processed_images} anns={total_anns} kept={kept_count} "
        f"failed={failed_anns} refined={refined_anns} filtered={filtered_count} "
        f"retention={retention_rate:.4f} elapsed={elapsed_sec:.2f}s ({ms_per_img:.1f} ms/img)",
        file=sys.stderr,
    )
    return 0
