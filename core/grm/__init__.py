"""几何修正模块（Geometry Rectification Module, GRM）核心实现。"""

from .points_to_pseudoboxes import (
    FORBIDDEN_GT_GEOM_KEYS,
    compute_reliability_scale,
    run_points_to_pseudoboxes,
)
from .sam_point_adapter import (
    SamPointAdapter,
    SamPointResult,
    compute_reliability_score,
)

__all__ = [
    "FORBIDDEN_GT_GEOM_KEYS",
    "SamPointAdapter",
    "SamPointResult",
    "compute_reliability_score",
    "compute_reliability_scale",
    "run_points_to_pseudoboxes",
]
