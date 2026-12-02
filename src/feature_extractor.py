# -*- coding: utf-8 -*-
"""
Module tổng hợp trích rút vector đặc trưng 82 chiều và chuẩn hóa thang đo (FeatureScaler)
cho hệ CSDL quản trị đặc trưng ảnh bông hoa (Mục 2.6 & Mục 3.5.2):

- Trích xuất 1 lần tiền xử lý chung (PreprocessingResult) rồi trích lần lượt 3 bộ đặc trưng:
    + Bộ 1 - Màu sắc (Color):    41 chiều (40 Histogram HSV tâm–cánh + 1 tương phản màu ΔE_{in-out})
    + Bộ 2 - Kết cấu (Texture):  28 chiều (20 Histogram LBP_{8,2}^{riu2} tâm–cánh + 8 chỉ số GLCM)
    + Bộ 3 - Hình dạng (Shape):  13 chiều (3 hình thái học + 10 chữ ký bán kính & Fourier)
    -> Tổng hợp: 82 chiều (F ∈ R^82).

- Chuẩn hóa trước khi lưu `feature_vec(82)` trong CSDL:
    1. Tiền biến đổi Hellinger (căn bậc hai) cho nhóm Màu sắc 41 chiều (histogram thưa)
       và chuẩn hóa Z-score từng chiều: z_j = (x̃_j - μ_j) / (max(σ_j, σ_floor) + ε),
       trong đó nhóm Màu sắc áp sàn độ lệch chuẩn σ_floor = 0.15 để chống bùng nổ nhiễu
       trên các bin màu hiếm (σ_j ≈ 0); lưu toàn bộ tham số ra `scaler.json`.
    2. Chuẩn hóa L2 riêng từng nhóm (Màu sắc 41 chiều, Kết cấu 28 chiều, Hình dạng 13 chiều)
       để cân bằng đóng góp giữa các nhóm có số chiều khác nhau.
    3. Ghép nối thành vector tổng hợp 82 chiều cân bằng phục vụ chỉ mục HNSW (vector_cosine_ops).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np

from src.color_features import COLOR_FEATURE_NAMES, extract_color_features
from src.preprocessing import PreprocessingResult, preprocess_flower_image
from src.shape_features import SHAPE_FEATURE_NAMES, extract_shape_features
from src.texture_features import TEXTURE_FEATURE_NAMES, extract_texture_features

COLOR_DIM: int = len(COLOR_FEATURE_NAMES)      # 41
TEXTURE_DIM: int = len(TEXTURE_FEATURE_NAMES)  # 28
SHAPE_DIM: int = len(SHAPE_FEATURE_NAMES)      # 13
TOTAL_DIM: int = COLOR_DIM + TEXTURE_DIM + SHAPE_DIM  # 82

GROUP_SLICES: Dict[str, Tuple[int, int]] = {
    "color": (0, COLOR_DIM),
    "texture": (COLOR_DIM, COLOR_DIM + TEXTURE_DIM),
    "shape": (COLOR_DIM + TEXTURE_DIM, TOTAL_DIM),
}

COMPOSITE_FEATURE_NAMES: List[str] = (
    list(COLOR_FEATURE_NAMES)
    + list(TEXTURE_FEATURE_NAMES)
    + list(SHAPE_FEATURE_NAMES)
)


@dataclass
class ExtractedImageFeatures:
    """Kết quả trích rút đầy đủ 3 nhóm đặc trưng gốc (41 + 28 + 13 = 82 chiều) của một ảnh."""
    width: int
    height: int
    color_vec: np.ndarray    # (41,) float64
    texture_vec: np.ndarray  # (28,) float64
    shape_vec: np.ndarray    # (13,) float64

    @property
    def raw_feature_vec(self) -> np.ndarray:
        """Ghép 3 nhóm đặc trưng gốc thành vector 82 chiều chưa chuẩn hóa."""
        return np.concatenate(
            [self.color_vec, self.texture_vec, self.shape_vec]
        ).astype(np.float64)


def extract_all_features(
    image_input: Union[str, Path, np.ndarray, PreprocessingResult],
) -> ExtractedImageFeatures:
    """
    Trích rút trọn bộ 82 đặc trưng (Color 41 + Texture 28 + Shape 13) cho một ảnh bông hoa
    với đúng 1 lần tiền xử lý chung (tách nền & phân vùng đồng tâm).
    """
    if isinstance(image_input, PreprocessingResult):
        prep = image_input
    else:
        prep = preprocess_flower_image(image_input)
    height, width = prep.image_rgb.shape[:2]

    color_res = extract_color_features(prep)
    texture_res = extract_texture_features(prep)
    shape_res = extract_shape_features(prep)

    color_vec = np.asarray(color_res.feature_vector, dtype=np.float64)
    texture_vec = np.asarray(texture_res.feature_vector, dtype=np.float64)
    shape_vec = np.asarray(shape_res.feature_vector, dtype=np.float64)

    if color_vec.shape != (COLOR_DIM,):
        raise ValueError(f"color_vec phải có {COLOR_DIM} chiều, nhận được {color_vec.shape}")
    if texture_vec.shape != (TEXTURE_DIM,):
        raise ValueError(f"texture_vec phải có {TEXTURE_DIM} chiều, nhận được {texture_vec.shape}")
    if shape_vec.shape != (SHAPE_DIM,):
        raise ValueError(f"shape_vec phải có {SHAPE_DIM} chiều, nhận được {shape_vec.shape}")

    if not (
        np.all(np.isfinite(color_vec))
        and np.all(np.isfinite(texture_vec))
        and np.all(np.isfinite(shape_vec))
    ):
        raise ValueError("Vector đặc trưng chứa giá trị NaN hoặc Inf.")

    return ExtractedImageFeatures(
        width=int(width),
        height=int(height),
        color_vec=color_vec,
        texture_vec=texture_vec,
        shape_vec=shape_vec,
    )


DEFAULT_COLOR_HELLINGER: bool = True
DEFAULT_COLOR_STD_FLOOR: float = 0.15


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Chuẩn hóa L2 theo từng hàng (hỗ trợ cả vector 1D và ma trận 2D)."""
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return mat / norm if norm > eps else np.zeros_like(mat, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    return np.where(norms > eps, mat / safe_norms, 0.0)


def _apply_pre_transform(arr: np.ndarray, color_hellinger: bool) -> np.ndarray:
    """
    Áp biến đổi căn bậc hai (Hellinger) cho nhóm Màu sắc (41 chiều đầu)
    khi `color_hellinger=True` để ổn định phương sai của histogram màu thưa.
    """
    out = np.array(arr, dtype=np.float64, copy=True)
    if not color_hellinger:
        return out
    c0, c1 = GROUP_SLICES["color"]
    if out.ndim == 1:
        out[c0:c1] = np.sqrt(np.clip(out[c0:c1], 0.0, None))
    else:
        out[:, c0:c1] = np.sqrt(np.clip(out[:, c0:c1], 0.0, None))
    return out


class FeatureScaler:
    """
    Bộ chuẩn hóa đặc trưng 2 bước theo Mục 3.5.2 (có ổn định hóa histogram màu thưa):
      1. Biến đổi Hellinger (sqrt) cho nhóm Màu sắc + chuẩn hóa Z-score từng chiều:
         z_j = (x̃_j - mean_j) / (max(std_j, std_floor_j) + eps)
         (nhóm Màu sắc áp sàn độ lệch chuẩn `color_std_floor = 0.15` để chống khuếch đại
         nhiễu ở các bin Hue cực hiếm có std ≈ 0).
      2. Chuẩn hóa L2 riêng từng nhóm (color: 41, texture: 28, shape: 13) rồi ghép nối
         thành vector 82 chiều cân bằng.
    """

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        eps: float = 1e-8,
        n_samples: int = 0,
        created_at: str | None = None,
        color_hellinger: bool = DEFAULT_COLOR_HELLINGER,
        color_std_floor: float = DEFAULT_COLOR_STD_FLOOR,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.eps = float(eps)
        self.n_samples = int(n_samples)
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()
        self.color_hellinger = bool(color_hellinger)
        self.color_std_floor = float(color_std_floor)

        if self.mean.shape != (TOTAL_DIM,) or self.std.shape != (TOTAL_DIM,):
            raise ValueError(
                f"Tham số scaler phải có kích thước ({TOTAL_DIM},), "
                f"nhận mean={self.mean.shape}, std={self.std.shape}."
            )

    def _effective_denom(self) -> np.ndarray:
        """Trả về mẫu số chuẩn hóa từng chiều (áp sàn `color_std_floor` cho nhóm Màu sắc)."""
        eff_std = self.std.copy()
        if self.color_std_floor > 0.0:
            c0, c1 = GROUP_SLICES["color"]
            eff_std[c0:c1] = np.maximum(eff_std[c0:c1], self.color_std_floor)
        return eff_std + self.eps

    @classmethod
    def fit(
        cls,
        raw_matrix: np.ndarray,
        eps: float = 1e-8,
        color_hellinger: bool = DEFAULT_COLOR_HELLINGER,
        color_std_floor: float = DEFAULT_COLOR_STD_FLOOR,
    ) -> "FeatureScaler":
        """Huấn luyện tham số Z-score (mean, std) trên ma trận đặc trưng gốc (N, 82)."""
        mat = np.asarray(raw_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != TOTAL_DIM:
            raise ValueError(f"Ma trận đầu vào phải có dạng (N, {TOTAL_DIM}), nhận {mat.shape}.")
        if mat.shape[0] == 0:
            raise ValueError("Không thể fit FeatureScaler trên tập dữ liệu rỗng.")

        prepared = _apply_pre_transform(mat, color_hellinger=color_hellinger)
        mean = np.mean(prepared, axis=0)
        std = np.std(prepared, axis=0, ddof=0)
        return cls(
            mean=mean,
            std=std,
            eps=eps,
            n_samples=int(mat.shape[0]),
            color_hellinger=color_hellinger,
            color_std_floor=color_std_floor,
        )

    def transform_raw(self, raw_vec: np.ndarray) -> np.ndarray:
        """Chuẩn hóa 1 vector 82 chiều gốc -> vector 82 chiều cân bằng."""
        x = np.asarray(raw_vec, dtype=np.float64)
        if x.shape != (TOTAL_DIM,):
            raise ValueError(f"Vector gốc phải có kích thước ({TOTAL_DIM},), nhận {x.shape}.")

        x_prep = _apply_pre_transform(x, color_hellinger=self.color_hellinger)
        z = (x_prep - self.mean) / self._effective_denom()

        c0, c1 = GROUP_SLICES["color"]
        t0, t1 = GROUP_SLICES["texture"]
        s0, s1 = GROUP_SLICES["shape"]

        z_color = _l2_normalize_rows(z[c0:c1], eps=self.eps)
        z_texture = _l2_normalize_rows(z[t0:t1], eps=self.eps)
        z_shape = _l2_normalize_rows(z[s0:s1], eps=self.eps)

        return np.concatenate([z_color, z_texture, z_shape]).astype(np.float64)

    def transform_groups(
        self,
        color_vec: np.ndarray,
        texture_vec: np.ndarray,
        shape_vec: np.ndarray,
    ) -> np.ndarray:
        """Chuẩn hóa từ 3 vector thành phần (41, 28, 13) thành feature_vec 82 chiều cân bằng."""
        raw = np.concatenate(
            [
                np.asarray(color_vec, dtype=np.float64),
                np.asarray(texture_vec, dtype=np.float64),
                np.asarray(shape_vec, dtype=np.float64),
            ]
        )
        return self.transform_raw(raw)

    def transform_matrix(self, raw_matrix: np.ndarray) -> np.ndarray:
        """Chuẩn hóa hàng loạt ma trận đặc trưng gốc (N, 82) -> ma trận chuẩn hóa (N, 82)."""
        mat = np.asarray(raw_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != TOTAL_DIM:
            raise ValueError(f"Ma trận đầu vào phải có dạng (N, {TOTAL_DIM}), nhận {mat.shape}.")

        mat_prep = _apply_pre_transform(mat, color_hellinger=self.color_hellinger)
        denom = self._effective_denom()
        z = (mat_prep - self.mean[None, :]) / denom[None, :]

        c0, c1 = GROUP_SLICES["color"]
        t0, t1 = GROUP_SLICES["texture"]
        s0, s1 = GROUP_SLICES["shape"]

        z_color = _l2_normalize_rows(z[:, c0:c1], eps=self.eps)
        z_texture = _l2_normalize_rows(z[:, t0:t1], eps=self.eps)
        z_shape = _l2_normalize_rows(z[:, s0:s1], eps=self.eps)

        return np.hstack([z_color, z_texture, z_shape]).astype(np.float64)

    def to_dict(self) -> Dict[str, object]:
        method = (
            "color_hellinger_zscore_std_floor_then_group_l2"
            if (self.color_hellinger or self.color_std_floor > 0.0)
            else "zscore_per_dim_then_group_l2"
        )
        return {
            "version": "1.1",
            "method": method,
            "n_samples": self.n_samples,
            "total_dim": TOTAL_DIM,
            "eps": self.eps,
            "color_hellinger": self.color_hellinger,
            "color_std_floor": self.color_std_floor,
            "created_at": self.created_at,
            "group_slices": {k: [v[0], v[1]] for k, v in GROUP_SLICES.items()},
            "feature_names": COMPOSITE_FEATURE_NAMES,
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Lưu tham số chuẩn hóa ra tệp JSON (`scaler.json`)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FeatureScaler":
        """Nạp tham số chuẩn hóa từ tệp JSON (`scaler.json`)."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp tham số chuẩn hóa: {in_path}")
        with in_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
            eps=float(data.get("eps", 1e-8)),
            n_samples=int(data.get("n_samples", 0)),
            created_at=data.get("created_at"),
            color_hellinger=bool(data.get("color_hellinger", False)),
            color_std_floor=float(data.get("color_std_floor", 0.0)),
        )
