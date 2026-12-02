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
    1. Tiền biến đổi ổn định hóa phân phối trước khi Z-score:
       - Nhóm Màu sắc (41 chiều): biến đổi Hellinger (căn bậc hai) và áp sàn độ lệch chuẩn
         σ_floor = 0.15 để chống bùng nổ nhiễu trên các bin màu hiếm (σ_j ≈ 0).
       - Nhóm Kết cấu (28 chiều): nén log1p cho các chỉ số GLCM lệch phải mạnh
         (Contrast, Energy trên cả vùng tâm & cánh).
       - Chuẩn hóa Z-score từng chiều và lưu toàn bộ tham số ra `scaler.json`.
    2. Chuẩn hóa L2 riêng từng nhóm (Màu sắc 41 chiều, Kết cấu 28 chiều, Hình dạng 13 chiều)
       để cân bằng đóng góp giữa các nhóm có số chiều khác nhau:
       - Nhóm Màu sắc: tách L2 theo tỷ trọng 15% vùng tâm M_in (20 chiều) và 85% vùng cánh
         M_out + ΔE (21 chiều).
       - Nhóm Kết cấu: tách L2 cân bằng 50% LBP (20 chiều) và 50% GLCM (8 chiều) để tránh
         20 bin LBP lấn át 8 chỉ số thống kê GLCM.
       - Mỗi nhóm sau ghép đều giữ chuẩn L2 = 1.0.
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


COLOR_IN_DIM: int = 20  # 12H + 4S + 4V của vùng tâm M_in
TEXTURE_LBP_DIM: int = 20  # 10 LBP_in + 10 LBP_out
# Chỉ số tuyệt đối trong vector 82 chiều của 4 đặc trưng GLCM lệch phải (Contrast & Energy tâm/cánh)
GLCM_LOG1P_INDICES: Tuple[int, ...] = (
    COLOR_DIM + 20,  # glcm_in_contrast
    COLOR_DIM + 21,  # glcm_in_energy
    COLOR_DIM + 24,  # glcm_out_contrast
    COLOR_DIM + 25,  # glcm_out_energy
)
DEFAULT_COLOR_HELLINGER: bool = True
DEFAULT_COLOR_STD_FLOOR: float = 0.15
DEFAULT_COLOR_IN_WEIGHT: float = 0.15  # 15% cho M_in (0..19), 85% còn lại cho M_out + ΔE (20..40)
DEFAULT_GLCM_LOG1P: bool = True
DEFAULT_TEXTURE_LBP_WEIGHT: float = 0.50  # 50% cho LBP (20 chiều), 50% cho GLCM (8 chiều)


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Chuẩn hóa L2 theo từng hàng (hỗ trợ cả vector 1D và ma trận 2D)."""
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return mat / norm if norm > eps else np.zeros_like(mat, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    return np.where(norms > eps, mat / safe_norms, 0.0)


def _apply_pre_transform(
    arr: np.ndarray,
    color_hellinger: bool,
    glcm_log1p: bool = False,
) -> np.ndarray:
    """
    Tiền biến đổi ổn định hóa phân phối trước khi tính Z-score:
      - `color_hellinger=True`: căn bậc hai (Hellinger) cho 41 chiều Màu sắc.
      - `glcm_log1p=True`: nén `log(1 + x)` cho 4 chỉ số GLCM lệch phải (Contrast, Energy).
    """
    out = np.array(arr, dtype=np.float64, copy=True)
    if color_hellinger:
        c0, c1 = GROUP_SLICES["color"]
        if out.ndim == 1:
            out[c0:c1] = np.sqrt(np.clip(out[c0:c1], 0.0, None))
        else:
            out[:, c0:c1] = np.sqrt(np.clip(out[:, c0:c1], 0.0, None))
    if glcm_log1p:
        idx = list(GLCM_LOG1P_INDICES)
        if out.ndim == 1:
            out[idx] = np.log1p(np.clip(out[idx], 0.0, None))
        else:
            out[:, idx] = np.log1p(np.clip(out[:, idx], 0.0, None))
    return out


class FeatureScaler:
    """
    Bộ chuẩn hóa đặc trưng 2 bước theo Mục 3.5.2 (có ổn định hóa histogram màu thưa,
    cân bằng tỷ trọng vùng tâm–cánh và cân bằng LBP–GLCM):
      1. Tiền biến đổi Hellinger (sqrt) cho Màu sắc + log1p cho GLCM Contrast/Energy,
         sau đó chuẩn hóa Z-score từng chiều (áp sàn `color_std_floor = 0.15` cho Màu sắc).
      2. Chuẩn hóa L2 riêng từng nhóm (color: 41, texture: 28, shape: 13) sao cho chuẩn L2
         mỗi nhóm = 1.0:
         - Màu sắc: 15% vùng tâm M_in (20 chiều) + 85% vùng cánh M_out & ΔE (21 chiều).
         - Kết cấu: 50% LBP (20 chiều) + 50% GLCM (8 chiều).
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
        color_in_weight: float | None = DEFAULT_COLOR_IN_WEIGHT,
        glcm_log1p: bool = DEFAULT_GLCM_LOG1P,
        texture_lbp_weight: float | None = DEFAULT_TEXTURE_LBP_WEIGHT,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.eps = float(eps)
        self.n_samples = int(n_samples)
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()
        self.color_hellinger = bool(color_hellinger)
        self.color_std_floor = float(color_std_floor)
        self.glcm_log1p = bool(glcm_log1p)
        if color_in_weight is not None:
            w_in = float(color_in_weight)
            if not (0.0 <= w_in <= 1.0):
                raise ValueError(f"color_in_weight phải thuộc [0, 1], nhận {w_in}.")
            self.color_in_weight: float | None = w_in
        else:
            self.color_in_weight = None

        if texture_lbp_weight is not None:
            w_lbp = float(texture_lbp_weight)
            if not (0.0 <= w_lbp <= 1.0):
                raise ValueError(f"texture_lbp_weight phải thuộc [0, 1], nhận {w_lbp}.")
            self.texture_lbp_weight: float | None = w_lbp
        else:
            self.texture_lbp_weight = None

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

    def _normalize_color_group(self, z_color_raw: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa L2 nhóm Màu sắc (41 chiều):
        - Nếu `color_in_weight` được cấu hình (mặc định 0.15): tách L2 riêng vùng tâm M_in
          (20 chiều, trọng số w_in) và vùng cánh M_out + ΔE (21 chiều, trọng số 1 - w_in),
          giúp độ tương đồng Màu sắc đóng góp đúng tỷ lệ w_in : (1 - w_in) và vẫn giữ chuẩn L2 = 1.0.
        - Nếu `color_in_weight is None`: chuẩn hóa L2 phẳng trên toàn bộ 41 chiều.
        """
        if self.color_in_weight is None:
            return _l2_normalize_rows(z_color_raw, eps=self.eps)

        w_in = float(np.sqrt(self.color_in_weight))
        w_out = float(np.sqrt(1.0 - self.color_in_weight))
        if z_color_raw.ndim == 1:
            z_in = _l2_normalize_rows(z_color_raw[:COLOR_IN_DIM], eps=self.eps) * w_in
            z_out = _l2_normalize_rows(z_color_raw[COLOR_IN_DIM:], eps=self.eps) * w_out
            combined = np.concatenate([z_in, z_out])
        else:
            z_in = _l2_normalize_rows(z_color_raw[:, :COLOR_IN_DIM], eps=self.eps) * w_in
            z_out = _l2_normalize_rows(z_color_raw[:, COLOR_IN_DIM:], eps=self.eps) * w_out
            combined = np.hstack([z_in, z_out])
        return _l2_normalize_rows(combined, eps=self.eps)

    def _normalize_texture_group(self, z_texture_raw: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa L2 nhóm Kết cấu (28 chiều):
        - Nếu `texture_lbp_weight` được cấu hình (mặc định 0.50): tách L2 riêng khối LBP
          (20 chiều, trọng số w_lbp) và khối GLCM (8 chiều, trọng số 1 - w_lbp),
          tránh việc 20 chiều LBP lấn át 8 chỉ số thống kê GLCM, đồng thời giữ chuẩn L2 = 1.0.
        - Nếu `texture_lbp_weight is None`: chuẩn hóa L2 phẳng trên toàn bộ 28 chiều.
        """
        if self.texture_lbp_weight is None:
            return _l2_normalize_rows(z_texture_raw, eps=self.eps)

        w_lbp = float(np.sqrt(self.texture_lbp_weight))
        w_glcm = float(np.sqrt(1.0 - self.texture_lbp_weight))
        if z_texture_raw.ndim == 1:
            z_lbp = _l2_normalize_rows(z_texture_raw[:TEXTURE_LBP_DIM], eps=self.eps) * w_lbp
            z_glcm = _l2_normalize_rows(z_texture_raw[TEXTURE_LBP_DIM:], eps=self.eps) * w_glcm
            combined = np.concatenate([z_lbp, z_glcm])
        else:
            z_lbp = _l2_normalize_rows(z_texture_raw[:, :TEXTURE_LBP_DIM], eps=self.eps) * w_lbp
            z_glcm = _l2_normalize_rows(z_texture_raw[:, TEXTURE_LBP_DIM:], eps=self.eps) * w_glcm
            combined = np.hstack([z_lbp, z_glcm])
        return _l2_normalize_rows(combined, eps=self.eps)

    @classmethod
    def fit(
        cls,
        raw_matrix: np.ndarray,
        eps: float = 1e-8,
        color_hellinger: bool = DEFAULT_COLOR_HELLINGER,
        color_std_floor: float = DEFAULT_COLOR_STD_FLOOR,
        color_in_weight: float | None = DEFAULT_COLOR_IN_WEIGHT,
        glcm_log1p: bool = DEFAULT_GLCM_LOG1P,
        texture_lbp_weight: float | None = DEFAULT_TEXTURE_LBP_WEIGHT,
    ) -> "FeatureScaler":
        """Huấn luyện tham số Z-score (mean, std) trên ma trận đặc trưng gốc (N, 82)."""
        mat = np.asarray(raw_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != TOTAL_DIM:
            raise ValueError(f"Ma trận đầu vào phải có dạng (N, {TOTAL_DIM}), nhận {mat.shape}.")
        if mat.shape[0] == 0:
            raise ValueError("Không thể fit FeatureScaler trên tập dữ liệu rỗng.")

        prepared = _apply_pre_transform(
            mat, color_hellinger=color_hellinger, glcm_log1p=glcm_log1p
        )
        mean = np.mean(prepared, axis=0)
        std = np.std(prepared, axis=0, ddof=0)
        return cls(
            mean=mean,
            std=std,
            eps=eps,
            n_samples=int(mat.shape[0]),
            color_hellinger=color_hellinger,
            color_std_floor=color_std_floor,
            color_in_weight=color_in_weight,
            glcm_log1p=glcm_log1p,
            texture_lbp_weight=texture_lbp_weight,
        )

    def transform_raw(self, raw_vec: np.ndarray) -> np.ndarray:
        """Chuẩn hóa 1 vector 82 chiều gốc -> vector 82 chiều cân bằng."""
        x = np.asarray(raw_vec, dtype=np.float64)
        if x.shape != (TOTAL_DIM,):
            raise ValueError(f"Vector gốc phải có kích thước ({TOTAL_DIM},), nhận {x.shape}.")

        x_prep = _apply_pre_transform(
            x, color_hellinger=self.color_hellinger, glcm_log1p=self.glcm_log1p
        )
        z = (x_prep - self.mean) / self._effective_denom()

        c0, c1 = GROUP_SLICES["color"]
        t0, t1 = GROUP_SLICES["texture"]
        s0, s1 = GROUP_SLICES["shape"]

        z_color = self._normalize_color_group(z[c0:c1])
        z_texture = self._normalize_texture_group(z[t0:t1])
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

        mat_prep = _apply_pre_transform(
            mat, color_hellinger=self.color_hellinger, glcm_log1p=self.glcm_log1p
        )
        denom = self._effective_denom()
        z = (mat_prep - self.mean[None, :]) / denom[None, :]

        c0, c1 = GROUP_SLICES["color"]
        t0, t1 = GROUP_SLICES["texture"]
        s0, s1 = GROUP_SLICES["shape"]

        z_color = self._normalize_color_group(z[:, c0:c1])
        z_texture = self._normalize_texture_group(z[:, t0:t1])
        z_shape = _l2_normalize_rows(z[:, s0:s1], eps=self.eps)

        return np.hstack([z_color, z_texture, z_shape]).astype(np.float64)

    def to_dict(self) -> Dict[str, object]:
        if self.glcm_log1p or self.texture_lbp_weight is not None:
            method = "color_hellinger_region_weighted_texture_log_glcm_balanced_l2"
            version = "1.3"
        elif self.color_in_weight is not None:
            method = "color_hellinger_zscore_std_floor_region_weighted_l2"
            version = "1.2"
        elif self.color_hellinger or self.color_std_floor > 0.0:
            method = "color_hellinger_zscore_std_floor_then_group_l2"
            version = "1.1"
        else:
            method = "zscore_per_dim_then_group_l2"
            version = "1.0"
        return {
            "version": version,
            "method": method,
            "n_samples": self.n_samples,
            "total_dim": TOTAL_DIM,
            "eps": self.eps,
            "color_hellinger": self.color_hellinger,
            "color_std_floor": self.color_std_floor,
            "color_in_weight": self.color_in_weight,
            "color_out_weight": (
                round(1.0 - self.color_in_weight, 6)
                if self.color_in_weight is not None
                else None
            ),
            "glcm_log1p": self.glcm_log1p,
            "texture_lbp_weight": self.texture_lbp_weight,
            "texture_glcm_weight": (
                round(1.0 - self.texture_lbp_weight, 6)
                if self.texture_lbp_weight is not None
                else None
            ),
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
        raw_in_w = data.get("color_in_weight", None)
        raw_lbp_w = data.get("texture_lbp_weight", None)
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
            eps=float(data.get("eps", 1e-8)),
            n_samples=int(data.get("n_samples", 0)),
            created_at=data.get("created_at"),
            color_hellinger=bool(data.get("color_hellinger", False)),
            color_std_floor=float(data.get("color_std_floor", 0.0)),
            color_in_weight=float(raw_in_w) if raw_in_w is not None else None,
            glcm_log1p=bool(data.get("glcm_log1p", False)),
            texture_lbp_weight=float(raw_lbp_w) if raw_lbp_w is not None else None,
        )
