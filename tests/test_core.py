"""GRFD 核心模块（GRM 与 FDPN/GFFM）独立单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import (
    FDPN,
    GFFM,
    SamPointAdapter,
    SamPointResult,
    compute_reliability_scale,
    compute_reliability_score,
    run_points_to_pseudoboxes,
)


class _MockSamAdapter:
    """用于离线验证 GRM 质量门控、收敛与尺度校准逻辑的轻量桩适配器。"""

    def __init__(self, refine_seq=None, init_score: float = 0.75) -> None:
        self.refine_seq = list(refine_seq or [])
        self.init_score = float(init_score)
        self.refine_idx = 0
        self.image_hw = (100, 100)

    def set_image(self, img_rgb: np.ndarray) -> None:
        self.image_hw = (int(img_rgb.shape[0]), int(img_rgb.shape[1]))

    def reset_image(self) -> None:
        return None

    def _make_result(self, bbox_xywh, score: float, compactness: float = 0.78) -> SamPointResult:
        x, y, w, h = bbox_xywh
        mask = np.zeros(self.image_hw, dtype=bool)
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(self.image_hw[1], int(x + w)), min(self.image_hw[0], int(y + h))
        mask[y1:y2, x1:x2] = True
        area_ratio = float(mask.sum()) / float(self.image_hw[0] * self.image_hw[1])
        return SamPointResult(
            mask=mask,
            bbox_xyxy=(x, y, x + w, y + h),
            bbox_xywh=(x, y, w, h),
            score=float(score),
            mask_area_ratio=area_ratio,
            compactness=float(compactness),
        )

    def predict_point(self, point_xy, multimask_output: bool = True) -> SamPointResult:
        del multimask_output
        cx, cy = point_xy
        return self._make_result((cx - 10.0, cy - 10.0, 20.0, 20.0), score=self.init_score)

    def predict_point_enhanced(
        self,
        point_xy,
        num_jitter: int = 5,
        jitter_radius: float = 3.0,
        weights=(0.5, 0.3, 0.2),
        use_multicriteria: bool = True,
    ) -> SamPointResult:
        del num_jitter, jitter_radius, weights, use_multicriteria
        cx, cy = point_xy
        return self._make_result((cx - 10.0, cy - 10.0, 20.0, 20.0), score=self.init_score)

    def predict_box_refine(self, bbox_xyxy, anchor_xy=None, weights=(0.5, 0.3, 0.2)) -> SamPointResult:
        del bbox_xyxy, anchor_xy, weights
        if self.refine_idx < len(self.refine_seq):
            bbox, sc, comp = self.refine_seq[self.refine_idx]
            self.refine_idx += 1
            return self._make_result(bbox, score=sc, compactness=comp)
        raise RuntimeError("精修序列已耗尽")


class TestGRFDCoreModules(unittest.TestCase):
    """验证 GRM 无监督几何修正与 FDPN/GFFM 特征聚焦扩散的核心行为。"""

    def test_01_grm_strict_point_only_guard(self) -> None:
        """验证严格点监督模式下自动拒绝包含真实边界框字段的标注。"""
        bad_coco = {
            "images": [{"id": 1, "file_name": "img1.jpg", "width": 200, "height": 200}],
            "categories": [{"id": 1, "name": "object"}],
            "annotations": [
                {
                    "id": 10,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [40.0, 60.0, 40.0, 20.0],
                    "area": 800.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bad_json = tmp / "bad.json"
            bad_json.write_text(json.dumps(bad_coco), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_points_to_pseudoboxes(
                    coco_json=bad_json,
                    image_root=tmp,
                    out_dir=tmp,
                    mode="grm",
                    strict_point_only=True,
                    adapter=_MockSamAdapter(),
                )

    def test_02_grm_reliability_and_gated_refinement(self) -> None:
        """验证掩码紧凑度、无监督可靠性评分、质量保持门控与有界尺度校准。"""
        # 60x60 正方形掩码的等周紧凑度理论值为 pi / 4 ≈ 0.7854
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:80, 20:80] = True
        area_ratio, compactness = SamPointAdapter._mask_to_quality_metrics(mask, 100, 100)
        self.assertAlmostEqual(area_ratio, 0.36, places=5)
        self.assertAlmostEqual(compactness, np.pi / 4.0, places=3)

        # 对准锚点的候选框可靠性应显著高于偏离锚点的候选框
        q_center, r_center = compute_reliability_score(
            score=0.9,
            compactness=0.785,
            mask_area_ratio=0.10,
            bbox_xywh=(40.0, 40.0, 20.0, 20.0),
            anchor_xy=(50.0, 50.0),
        )
        q_off, r_off = compute_reliability_score(
            score=0.9,
            compactness=0.785,
            mask_area_ratio=0.10,
            bbox_xywh=(40.0, 40.0, 20.0, 20.0),
            anchor_xy=(95.0, 95.0),
        )
        self.assertTrue(0.0 <= q_off < q_center <= 1.0)
        self.assertTrue(0.0 <= r_off < r_center <= 1.0)

        # 有界尺度校准边界检查 [1.02, 1.20]
        self.assertAlmostEqual(compute_reliability_scale(1.0, 1.02, 1.20), 1.02, places=6)
        self.assertAlmostEqual(compute_reliability_scale(0.0, 1.02, 1.20), 1.20, places=6)

        # 端到端 GRM 门控：第 1 轮接受更优精修，第 2 轮低质量退化被拒绝
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            Image.new("RGB", (100, 100), color=(128, 128, 128)).save(tmp / "img1.jpg")
            pt_json = tmp / "points.json"
            pt_json.write_text(
                json.dumps(
                    {
                        "images": [{"id": 1, "file_name": "img1.jpg", "width": 100, "height": 100}],
                        "categories": [{"id": 1, "name": "obj"}],
                        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "point": [50.0, 50.0]}],
                    }
                ),
                encoding="utf-8",
            )

            mock_adapter = _MockSamAdapter(
                init_score=0.70,
                refine_seq=[
                    ((38.0, 38.0, 24.0, 24.0), 0.88, 0.785),
                    ((10.0, 10.0, 80.0, 80.0), 0.15, 0.20),
                ],
            )
            ret = run_points_to_pseudoboxes(
                coco_json=pt_json,
                image_root=tmp,
                out_dir=tmp,
                output_name="pseudo.json",
                mode="grm",
                strict_point_only=True,
                adapter=mock_adapter,
            )
            self.assertEqual(ret, 0)
            out_data = json.loads((tmp / "pseudo.json").read_text(encoding="utf-8"))
            meta_data = json.loads((tmp / "pseudo.meta.json").read_text(encoding="utf-8"))

            ann = out_data["annotations"][0]
            self.assertGreaterEqual(ann["scale_factor"], 1.02)
            self.assertLessEqual(ann["scale_factor"], 1.20)
            self.assertAlmostEqual(ann["bbox"][2], 24.0 * ann["scale_factor"], places=4)
            self.assertEqual(meta_data["refined_anns"], 1)
            self.assertEqual(meta_data["kept_anns"], 1)

    def test_03_gffm_and_fdpn_forward_ablations(self) -> None:
        """验证 GFFM 三分支与 FDPN 聚焦中心/阶段数消融的独立前向传播。"""
        p3 = torch.randn(2, 128, 80, 80)
        p4 = torch.randn(2, 128, 40, 40)
        p5 = torch.randn(2, 128, 20, 20)

        gffm = GFFM(inc=[128, 128, 128], out_channels=128, e=0.375, focus_level="P4")
        gffm.eval()
        with torch.no_grad():
            focused = gffm([p3, p4, p5])
        self.assertEqual(tuple(focused.shape), (2, 128, 40, 40))

        x3 = torch.randn(2, 256, 80, 80)
        x4 = torch.randn(2, 512, 40, 40)
        x5 = torch.randn(2, 1024, 20, 20)

        variants = [
            dict(use_spatial=True, use_freq=True, use_guidance=True, focus_level="P4", num_stages=2),
            dict(use_spatial=True, use_freq=False, use_guidance=False, focus_level="P4", num_stages=2),
            dict(use_spatial=False, use_freq=True, use_guidance=False, focus_level="P4", num_stages=2),
            dict(use_spatial=False, use_freq=False, use_guidance=True, focus_level="P4", num_stages=2),
            dict(use_spatial=True, use_freq=True, use_guidance=True, focus_level="P3", num_stages=2),
            dict(use_spatial=True, use_freq=True, use_guidance=True, focus_level="P5", num_stages=2),
            dict(use_spatial=True, use_freq=True, use_guidance=True, focus_level="P4", num_stages=1),
        ]
        for kw in variants:
            neck = FDPN(
                in_channels=[256, 512, 1024],
                feat_strides=[8, 16, 32],
                hidden_dim=128,
                dim_feedforward=512,
                depth_mult=0.5,
                out_strides=[8, 16, 32],
                eval_spatial_size=[640, 640],
                **kw,
            )
            neck.eval()
            with torch.no_grad():
                outs = neck([x3, x4, x5])
            self.assertEqual(
                [tuple(o.shape) for o in outs],
                [(2, 128, 80, 80), (2, 128, 40, 40), (2, 128, 20, 20)],
            )


if __name__ == "__main__":
    unittest.main()
