"""SAM 点提示适配器与纯无监督几何可靠性评估模块。

本模块仅接收单点坐标作为提示，严禁使用任何真实边界框面积或尺寸信息。
主要功能包括：
1. SAM-Point 基线单点掩码预测与外接框提取；
2. 局部空间扰动点提示生成与多准则可靠性评分（置信度、掩码紧凑度、无监督尺度与定位合理性）；
3. 边界框提示精修接口，用于质量约束迭代精修。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import List, Optional, Tuple, Union
import urllib.error
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.ndimage import binary_fill_holes as _scipy_binary_fill_holes
except ImportError:
    _scipy_binary_fill_holes = None

_SCIPY_WARNED = False


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """填充二值掩码内部空洞；若当前环境缺少 scipy 则安全降级返回原布尔掩码。"""
    global _SCIPY_WARNED
    mask_bool = mask.astype(bool)
    if _scipy_binary_fill_holes is not None:
        return _scipy_binary_fill_holes(mask_bool).astype(bool)
    if not _SCIPY_WARNED:
        print(
            "[SamPointAdapter] 未检测到 scipy，掩码孔洞填充已降级为直通模式。",
            file=sys.stderr,
        )
        _SCIPY_WARNED = True
    return mask_bool


def _default_checkpoint() -> Path:
    return Path(__file__).resolve().parents[1] / "weights" / "sam_b.pt"


def _ultralytics_assets_url(filename: str) -> str:
    return f"https://github.com/ultralytics/assets/releases/download/v0.0.0/{filename}"


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    part = dst.with_suffix(dst.suffix + ".part")
    resume_pos = int(part.stat().st_size) if part.is_file() else 0
    headers = {}
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"

    req = urllib.request.Request(url, headers=headers)

    try:
        resp = urllib.request.urlopen(req, timeout=60)
        try:
            status = int(getattr(resp, "status", 200))
            if status == 200 and resume_pos > 0:
                part.unlink(missing_ok=True)
                resume_pos = 0
                resp.close()
                resp = urllib.request.urlopen(url, timeout=60)

            mode = "ab" if resume_pos > 0 else "wb"
            with part.open(mode) as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
        finally:
            resp.close()
    except (urllib.error.URLError, TimeoutError) as e:
        raise RuntimeError(f"Failed to download weights from {url}: {e}") from e

    os.replace(part, dst)


def _ensure_default_checkpoint(checkpoint_path: Path) -> None:
    default_path = _default_checkpoint().resolve()
    if checkpoint_path.resolve() != default_path:
        return
    if checkpoint_path.is_file():
        return
    url = _ultralytics_assets_url(checkpoint_path.name)
    print(f"Downloading {checkpoint_path.name} from {url} -> {checkpoint_path}", file=sys.stderr)
    _download_file(url, checkpoint_path)


def compute_reliability_score(
    score: float,
    compactness: float,
    mask_area_ratio: float,
    bbox_xywh: Tuple[float, float, float, float],
    anchor_xy: Tuple[float, float],
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> Tuple[float, float]:
    """计算纯无监督多准则候选可靠性评分 Q 与尺度合理性 R（零 GT 依赖）。

    公式定义：
        Q = lambda_s * S + lambda_c * C + lambda_r * R
    其中：
        - S = clip(score, 0, 1) 为 SAM 预测 IoU 置信度；
        - C = clip(compactness, 0, 1) 为等周比掩码紧凑度 4*pi*Area / Perimeter^2；
        - R = R_area * R_loc 为纯无监督尺度与定位合理性：
          * R_area 抑制极微碎片（area_ratio < 0.0005）与背景过扩（area_ratio > 0.5）；
          * R_loc 度量标注锚点与伪框中心的一致性及框内包含约束。

    Args:
        score: SAM 模型输出的预测质量分数。
        compactness: 掩码紧凑度。
        mask_area_ratio: 掩码像素面积占整图面积的比例。
        bbox_xywh: 候选外接框 [x, y, w, h]。
        anchor_xy: 原始人工标注锚点 (ax, ay)。
        weights: (lambda_s, lambda_c, lambda_r) 权重，内部自动归一化。

    Returns:
        (reliability, scale_rationality) 二元组，值域均为 [0.0, 1.0]。
    """
    s_norm = float(np.clip(float(score), 0.0, 1.0))
    c_norm = float(np.clip(float(compactness), 0.0, 1.0))

    area_ratio = max(0.0, float(mask_area_ratio))
    if area_ratio < 0.0005:
        r_area = area_ratio / 0.0005
    elif area_ratio > 0.5:
        r_area = max(0.0, 1.0 - (area_ratio - 0.5) * 2.0)
    else:
        r_area = 1.0

    bx, by, bw, bh = [float(v) for v in bbox_xywh]
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    if bw <= 0.0 or bh <= 0.0:
        r_loc = 0.0
    else:
        bcx = bx + bw * 0.5
        bcy = by + bh * 0.5
        norm_dx = (bcx - ax) / max(bw, 1.0)
        norm_dy = (bcy - ay) / max(bh, 1.0)
        dist_sq = norm_dx * norm_dx + norm_dy * norm_dy
        r_loc = math.exp(-dist_sq)
        # 若标注锚点完全落在候选框外部，对定位合理性施加半折惩罚
        inside = (bx <= ax <= bx + bw) and (by <= ay <= by + bh)
        if not inside:
            r_loc *= 0.5

    r_norm = float(np.clip(r_area * r_loc, 0.0, 1.0))

    ws, wc, wr = [max(0.0, float(v)) for v in weights]
    w_sum = ws + wc + wr
    if w_sum <= 0.0:
        ws, wc, wr = 0.5, 0.3, 0.2
        w_sum = 1.0
    ws, wc, wr = ws / w_sum, wc / w_sum, wr / w_sum

    reliability = float(np.clip(ws * s_norm + wc * c_norm + wr * r_norm, 0.0, 1.0))
    return reliability, r_norm


@dataclass(frozen=True)
class SamPointResult:
    """SAM 单次掩码解码及其几何质量评估结果。"""

    mask: np.ndarray
    bbox_xyxy: Tuple[float, float, float, float]
    bbox_xywh: Tuple[float, float, float, float]
    score: float
    mask_area_ratio: float = 0.0
    compactness: float = 0.0
    scale_rationality: float = 0.0
    reliability: float = 0.0


class SamPointAdapter:
    """冻结 SAM 模型的轻量推理适配器，仅接受单点或精修候选框提示。"""

    def __init__(
        self,
        checkpoint: Union[str, Path, None] = None,
        device: Optional[str] = None,
    ) -> None:
        try:
            from segment_anything import sam_model_registry

            build_sam_vit_b = lambda checkpoint: sam_model_registry["vit_b"](checkpoint=str(checkpoint))
        except ImportError as exc:
            raise ImportError(
                "未检测到 SAM 推理后端（segment_anything）。"
                "当前仓库仅公开 GRM 与 FDPN 核心实现，完整训练与嵌入式推理环境将在论文录用后公布；"
                "如需直接运行完整 SAM 推理，请先安装官方 segment-anything 或传入自定义 adapter。"
            ) from exc

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if checkpoint is None:
            checkpoint_path = _default_checkpoint()
        else:
            checkpoint_path = Path(str(checkpoint))
            if not checkpoint_path.is_absolute():
                checkpoint_path = (Path.cwd() / checkpoint_path).resolve()

        _ensure_default_checkpoint(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(str(checkpoint_path))

        self.model = build_sam_vit_b(checkpoint=checkpoint_path).to(self.device).eval()

        self._im_tensor: Optional[torch.Tensor] = None
        self._features: Optional[torch.Tensor] = None
        self._orig_hw: Optional[Tuple[int, int]] = None
        self._r: Optional[float] = None
        self._new_unpad_hw: Optional[Tuple[int, int]] = None

    def reset_image(self) -> None:
        self._im_tensor = None
        self._features = None
        self._orig_hw = None
        self._r = None
        self._new_unpad_hw = None

    def set_image(self, image: Union[str, Path, np.ndarray]) -> None:
        from PIL import Image

        if isinstance(image, (str, Path)):
            with Image.open(str(image)) as im:
                img_rgb = np.array(im.convert("RGB"))
        else:
            if not isinstance(image, np.ndarray):
                raise TypeError(type(image))
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Invalid image shape: {image.shape}")
            img_rgb = image

        h, w = img_rgb.shape[:2]
        r = min(1024.0 / h, 1024.0 / w)
        new_w, new_h = int(round(w * r)), int(round(h * r))

        img_resized = np.array(Image.fromarray(img_rgb).resize((new_w, new_h), resample=Image.BILINEAR))
        img_lb = np.zeros((1024, 1024, 3), dtype=img_resized.dtype)
        img_lb[:new_h, :new_w] = img_resized

        im = torch.from_numpy(np.ascontiguousarray(img_lb)).to(self.device)
        im = im.permute(2, 0, 1).unsqueeze(0).float()
        im = (im - self.model.pixel_mean) / self.model.pixel_std

        with torch.no_grad():
            features = self.model.image_encoder(im)

        self._im_tensor = im
        self._features = features
        self._orig_hw = (h, w)
        self._r = r
        self._new_unpad_hw = (new_h, new_w)

    @staticmethod
    def _mask_to_quality_metrics(mask: np.ndarray, img_h: int, img_w: int) -> Tuple[float, float]:
        """计算掩码的整图面积占比与等周紧凑度，使用有符号整型避免 uint8 差分下溢。"""
        mask_bool = mask.astype(bool)
        mask_area = float(mask_bool.sum())
        image_area = float(img_h * img_w)
        area_ratio = mask_area / image_area if image_area > 0 else 0.0

        if mask_area <= 0.0:
            return 0.0, 0.0

        # 显式补零外边界后用 int16 计算边界跳变，防止 uint8 发生 0 - 1 = 255 下溢
        padded = np.pad(mask_bool.astype(np.int16), pad_width=1, mode="constant", constant_values=0)
        diff_h = np.abs(np.diff(padded, axis=0))
        diff_w = np.abs(np.diff(padded, axis=1))
        perimeter = float(diff_h.sum() + diff_w.sum())
        compactness = float(np.clip((4.0 * np.pi * mask_area) / (perimeter * perimeter), 0.0, 1.0)) if perimeter > 0 else 0.0

        return area_ratio, compactness

    @staticmethod
    def _postprocess_mask(
        mask: np.ndarray,
        center_xy: Tuple[float, float],
        morph_kernel: int = 0,
    ) -> np.ndarray:
        del center_xy, morph_kernel
        return _fill_mask_holes(mask)

    def _mask_to_bbox(
        self,
        mask: np.ndarray,
        center_xy: Tuple[float, float],
    ) -> Tuple[Optional[Tuple[float, float, float, float]], np.ndarray]:
        mask_clean = self._postprocess_mask(mask, center_xy)

        ys, xs = np.where(mask_clean)
        if ys.size == 0:
            return None, mask_clean

        h, w = self._orig_hw
        x1 = max(0.0, float(xs.min()))
        y1 = max(0.0, float(ys.min()))
        x2 = min(float(w), float(xs.max() + 1))
        y2 = min(float(h), float(ys.max() + 1))

        if x2 <= x1 or y2 <= y1:
            return None, mask_clean

        return (x1, y1, x2, y2), mask_clean

    def _decode_mask_at_index(
        self,
        mask_logits: torch.Tensor,
        pred_scores: torch.Tensor,
        idx: int,
        anchor_xy: Tuple[float, float],
    ) -> Optional[SamPointResult]:
        """解码单个掩码通道，提取紧致外接框并计算无监督几何质量指标。"""
        from PIL import Image

        h, w = self._orig_hw
        new_h, new_w = self._new_unpad_hw

        m256 = mask_logits[idx].unsqueeze(0).unsqueeze(0)
        m1024 = F.interpolate(m256, (1024, 1024), mode="bilinear", align_corners=False)[0, 0]
        m_bin = (m1024 > float(self.model.mask_threshold)).to(torch.uint8).cpu().numpy()
        m_unpad = m_bin[:new_h, :new_w]
        mask_raw = (
            np.array(
                Image.fromarray(m_unpad.astype(np.uint8) * 255).resize((w, h), resample=Image.NEAREST),
                dtype=np.uint8,
            )
            > 0
        )

        bbox_result, mask = self._mask_to_bbox(mask_raw, anchor_xy)
        if bbox_result is None:
            return None

        x1, y1, x2, y2 = bbox_result
        bbox_xyxy = (x1, y1, x2, y2)
        bbox_xywh = (x1, y1, x2 - x1, y2 - y1)
        score = float(pred_scores[idx].item())
        area_ratio, compactness = self._mask_to_quality_metrics(mask, h, w)
        reliability, scale_rat = compute_reliability_score(
            score=score,
            compactness=compactness,
            mask_area_ratio=area_ratio,
            bbox_xywh=bbox_xywh,
            anchor_xy=anchor_xy,
        )
        return SamPointResult(
            mask=mask,
            bbox_xyxy=bbox_xyxy,
            bbox_xywh=bbox_xywh,
            score=score,
            mask_area_ratio=area_ratio,
            compactness=compactness,
            scale_rationality=scale_rat,
            reliability=reliability,
        )

    def predict_point_candidates(
        self,
        point_xy: Tuple[float, float],
        point_label: int = 1,
        multimask_output: bool = True,
        anchor_xy: Optional[Tuple[float, float]] = None,
    ) -> List[SamPointResult]:
        """根据单点提示返回 SAM 解码出的全部有效掩码-边界框候选列表。"""
        if (
            self._im_tensor is None
            or self._features is None
            or self._orig_hw is None
            or self._r is None
            or self._new_unpad_hw is None
        ):
            raise RuntimeError("Call set_image(...) before predict_point_candidates(...)")

        x, y = float(point_xy[0]), float(point_xy[1])
        if not np.isfinite(x) or not np.isfinite(y):
            raise ValueError(f"Invalid point: {point_xy}")

        anchor = point_xy if anchor_xy is None else anchor_xy

        points = torch.tensor([[x, y]], dtype=torch.float32, device=self.device) * float(self._r)
        labels = torch.tensor([int(point_label)], dtype=torch.int32, device=self.device)
        points_t = (points[:, None, :], labels[:, None])

        with torch.no_grad():
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(points=points_t, boxes=None, masks=None)
            pred_masks, pred_scores = self.model.mask_decoder(
                image_embeddings=self._features,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )

        pred_masks = pred_masks[0]
        pred_scores = pred_scores[0]
        results: List[SamPointResult] = []
        for idx in range(int(pred_masks.shape[0])):
            res = self._decode_mask_at_index(pred_masks, pred_scores, idx, anchor_xy=anchor)
            if res is not None:
                results.append(res)
        return results

    def predict_point(
        self,
        point_xy: Tuple[float, float],
        point_label: int = 1,
        multimask_output: bool = True,
    ) -> SamPointResult:
        """SAM-Point 基线：对单点提示选取 SAM 置信度最高的掩码并生成紧致外接框。"""
        candidates = self.predict_point_candidates(
            point_xy=point_xy,
            point_label=point_label,
            multimask_output=multimask_output,
            anchor_xy=point_xy,
        )
        if not candidates:
            raise ValueError("Empty mask after postprocessing")
        return max(candidates, key=lambda r: r.score)

    def predict(
        self,
        image: Union[str, Path, np.ndarray],
        point_xy: Tuple[float, float],
        point_label: int = 1,
        multimask_output: bool = True,
    ) -> SamPointResult:
        self.set_image(image)
        try:
            return self.predict_point(point_xy, point_label=point_label, multimask_output=multimask_output)
        finally:
            self.reset_image()

    def predict_point_enhanced(
        self,
        point_xy: Tuple[float, float],
        point_label: int = 1,
        num_jitter: int = 5,
        jitter_radius: float = 3.0,
        weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
        use_multicriteria: bool = True,
    ) -> SamPointResult:
        """GRM 第一、二阶段：局部空间扰动采样 + 多准则可靠性排序选优。

        以原始标注点为中心并按等角圆周采样 num_jitter 个局部偏移点（默认 1+5=6 个），
        汇总各点解码的全部掩码候选，通过 compute_reliability_score 进行综合排序。
        """
        if (
            self._im_tensor is None
            or self._features is None
            or self._orig_hw is None
            or self._r is None
            or self._new_unpad_hw is None
        ):
            raise RuntimeError("Call set_image(...) before predict_point_enhanced(...)")

        h, w = self._orig_hw
        cx, cy = float(point_xy[0]), float(point_xy[1])
        prompts: List[Tuple[float, float]] = [(cx, cy)]
        if int(num_jitter) > 0 and float(jitter_radius) > 0.0:
            for i in range(int(num_jitter)):
                angle = 2.0 * np.pi * i / float(num_jitter)
                jx = float(np.clip(cx + float(jitter_radius) * np.cos(angle), 0.0, float(w)))
                jy = float(np.clip(cy + float(jitter_radius) * np.sin(angle), 0.0, float(h)))
                prompts.append((jx, jy))

        best_result: Optional[SamPointResult] = None
        best_rank_score = -1.0

        for pt in prompts:
            try:
                cand_list = self.predict_point_candidates(
                    pt,
                    point_label=point_label,
                    multimask_output=True,
                    anchor_xy=(cx, cy),
                )
            except (ValueError, RuntimeError):
                continue

            for res in cand_list:
                rel, scale_rat = compute_reliability_score(
                    score=res.score,
                    compactness=res.compactness,
                    mask_area_ratio=res.mask_area_ratio,
                    bbox_xywh=res.bbox_xywh,
                    anchor_xy=(cx, cy),
                    weights=weights,
                )
                rank_val = rel if use_multicriteria else float(np.clip(res.score, 0.0, 1.0))
                if rank_val > best_rank_score:
                    best_rank_score = rank_val
                    best_result = SamPointResult(
                        mask=res.mask,
                        bbox_xyxy=res.bbox_xyxy,
                        bbox_xywh=res.bbox_xywh,
                        score=res.score,
                        mask_area_ratio=res.mask_area_ratio,
                        compactness=res.compactness,
                        scale_rationality=scale_rat,
                        reliability=rel,
                    )

        if best_result is None:
            raise ValueError("All prediction attempts failed")

        return best_result

    def predict_box_refine(
        self,
        bbox_xyxy: Tuple[float, float, float, float],
        anchor_xy: Optional[Tuple[float, float]] = None,
        weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
    ) -> SamPointResult:
        """GRM 第三阶段：使用候选框作为空间约束提示再次调用 SAM 解码精修掩码。"""
        from PIL import Image

        if (
            self._im_tensor is None
            or self._features is None
            or self._orig_hw is None
            or self._r is None
            or self._new_unpad_hw is None
        ):
            raise RuntimeError("Call set_image(...) before predict_box_refine(...)")

        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        if not all(np.isfinite([x1, y1, x2, y2])):
            raise ValueError(f"Invalid box: {bbox_xyxy}")

        h, w = self._orig_hw
        x1 = max(0.0, min(x1, float(w)))
        y1 = max(0.0, min(y1, float(h)))
        x2 = max(0.0, min(x2, float(w)))
        y2 = max(0.0, min(y2, float(h)))

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid box after clamping: ({x1},{y1},{x2},{y2})")

        box_tensor = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32, device=self.device) * float(self._r)

        with torch.no_grad():
            sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
                points=None, boxes=box_tensor, masks=None
            )
            pred_masks, pred_scores = self.model.mask_decoder(
                image_embeddings=self._features,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )

        pred_masks = pred_masks[0]
        pred_scores = pred_scores[0]
        best = int(torch.argmax(pred_scores).item())

        mask_logits_256 = pred_masks[best].unsqueeze(0).unsqueeze(0)
        mask_logits_1024 = F.interpolate(mask_logits_256, (1024, 1024), mode="bilinear", align_corners=False)[0, 0]
        mask_1024 = (mask_logits_1024 > float(self.model.mask_threshold)).to(torch.uint8).cpu().numpy()

        new_h, new_w = self._new_unpad_hw
        mask_unpad = mask_1024[:new_h, :new_w]
        mask_raw = (
            np.array(
                Image.fromarray(mask_unpad.astype(np.uint8) * 255).resize((w, h), resample=Image.NEAREST),
                dtype=np.uint8,
            )
            > 0
        )

        anchor = ((x1 + x2) / 2.0, (y1 + y2) / 2.0) if anchor_xy is None else anchor_xy
        bbox_result, mask = self._mask_to_bbox(mask_raw, anchor)
        if bbox_result is None:
            raise ValueError("Empty mask from box-prompt mask after postprocessing")

        bx1, by1, bx2, by2 = bbox_result
        bbox_xywh = (bx1, by1, bx2 - bx1, by2 - by1)
        score = float(pred_scores[best].item())
        area_ratio, compactness = self._mask_to_quality_metrics(mask, h, w)
        reliability, scale_rat = compute_reliability_score(
            score=score,
            compactness=compactness,
            mask_area_ratio=area_ratio,
            bbox_xywh=bbox_xywh,
            anchor_xy=anchor,
            weights=weights,
        )
        return SamPointResult(
            mask=mask,
            bbox_xyxy=(bx1, by1, bx2, by2),
            bbox_xywh=bbox_xywh,
            score=score,
            mask_area_ratio=area_ratio,
            compactness=compactness,
            scale_rationality=scale_rat,
            reliability=reliability,
        )

    @staticmethod
    def coco_xywh_to_center_xy(bbox_xywh: Tuple[float, float, float, float]) -> Tuple[float, float]:
        x, y, w, h = bbox_xywh
        return float(x + w / 2.0), float(y + h / 2.0)

    @staticmethod
    def xyxy_to_xywh(bbox_xyxy: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        return float(x1), float(y1), float(x2 - x1), float(y2 - y1)

    @staticmethod
    def clamp_xywh(bbox_xywh: Tuple[float, float, float, float], width: int, height: int) -> Tuple[float, float, float, float]:
        x, y, w, h = bbox_xywh
        x = max(0.0, min(float(x), float(width)))
        y = max(0.0, min(float(y), float(height)))
        w = max(0.0, min(float(w), float(width) - x))
        h = max(0.0, min(float(h), float(height) - y))
        return x, y, w, h
