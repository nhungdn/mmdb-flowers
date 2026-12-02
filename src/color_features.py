# -*- coding: utf-8 -*-
"""
Module trích rút Bộ đặc trưng 1: Đặc trưng Màu sắc (Color Features - 41 chiều)
theo đúng thiết kế tại Mục 2.3 của Báo cáo đợt 1:

- Chuyển đổi ảnh RGB sang không gian màu hình trụ HSV:
    + H (Hue) ∈ [0°, 360°): góc sắc độ thuần khiết
    + S (Saturation) ∈ [0, 1]: độ bão hòa màu
    + V (Value) ∈ [0, 1]: độ sáng/cường độ màu
- Đặc trưng 1A (40 chiều = 20 chiều vùng tâm M_in + 20 chiều vùng cánh M_out):
    Histogram màu HSV phân vùng đồng tâm (Center-Petal Partitioning), lượng tử hóa
    độc lập trên từng kênh:
    + Kênh H: 12 bin đều (30°/bin), dịch pha khởi đầu -15° sao cho bin 0 bao trọn
      màu Đỏ [-15°, 15°), tránh xé đôi vùng Đỏ tại biên gián đoạn 0°/360°.
      Các pixel vô sắc (S < 0.1 hoặc V < 0.1) chỉ được cộng vào histogram S và V,
      KHÔNG cộng vào histogram H nhằm tránh nhiễu sắc độ trên cánh trắng/nhụy đen.
    + Kênh S: 4 bin (vô sắc trắng/xám, bão hòa thấp, bão hòa trung bình, bão hòa cao).
    + Kênh V: 4 bin (rất tối/đen, tối mờ, sáng trung bình, rất sáng).
    + Chuẩn hóa từng bin theo tổng số pixel của vùng tương ứng:
      H_k^{region} = count(bin k trong M_region) / |M_region|.
- Đặc trưng 1B (1 chiều):
    Độ tương phản màu tâm–cánh (Center-Petal Color Contrast ΔE_{in-out}):
    Khoảng cách Euclid trong không gian hình trụ HSV giữa vector màu trung bình
    vùng tâm μ_in và vùng cánh μ_out:
      ΔE_{in-out} = sqrt( (S_in*cos(H_in) - S_out*cos(H_out))^2
                        + (S_in*sin(H_in) - S_out*sin(H_out))^2
                        + (V_in - V_out)^2 )
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np

from src.preprocessing import PreprocessingResult, preprocess_flower_image


# Nhãn mô tả chuẩn cho các bin lượng tử hóa H (12), S (4), V (4)
HUE_BIN_LABELS: List[str] = [
    "Red",           # Bin 0:  [-15°,  15°)
    "Orange",        # Bin 1:  [ 15°,  45°)
    "Yellow",        # Bin 2:  [ 45°,  75°)
    "Yellow-Green",  # Bin 3:  [ 75°, 105°)
    "Green",         # Bin 4:  [105°, 135°)
    "Spring-Green",  # Bin 5:  [135°, 165°)
    "Cyan",          # Bin 6:  [165°, 195°)
    "Azure",         # Bin 7:  [195°, 225°)
    "Blue",          # Bin 8:  [225°, 255°)
    "Violet",        # Bin 9:  [255°, 285°)
    "Magenta",       # Bin 10: [285°, 315°)
    "Rose",          # Bin 11: [315°, 345°)
]

SAT_BIN_LABELS: List[str] = [
    "Achromatic",    # Bin 0: [0.00, 0.25)
    "Low Sat",       # Bin 1: [0.25, 0.50)
    "Med Sat",       # Bin 2: [0.50, 0.75)
    "High Sat",      # Bin 3: [0.75, 1.00]
]

VAL_BIN_LABELS: List[str] = [
    "Very Dark",     # Bin 0: [0.00, 0.25)
    "Dim",           # Bin 1: [0.25, 0.50)
    "Med Bright",    # Bin 2: [0.50, 0.75)
    "Very Bright",   # Bin 3: [0.75, 1.00]
]

# Tên chuẩn của 41 chiều đặc trưng Màu sắc (dùng cho CSDL, CSV và Báo cáo)
COLOR_FEATURE_NAMES: List[str] = (
    [f"hsv_in_h_bin_{k}" for k in range(12)]
    + [f"hsv_in_s_bin_{k}" for k in range(4)]
    + [f"hsv_in_v_bin_{k}" for k in range(4)]
    + [f"hsv_out_h_bin_{k}" for k in range(12)]
    + [f"hsv_out_s_bin_{k}" for k in range(4)]
    + [f"hsv_out_v_bin_{k}" for k in range(4)]
    + ["color_contrast_in_out"]
)


@dataclass
class RegionalHSVHistogram:
    """Histogram màu HSV 20 chiều (12H + 4S + 4V) trích rút trên một vùng M_region."""
    h_hist: np.ndarray        # (12,) Tỷ lệ diện tích 12 cung sắc độ H (đã lọc pixel vô sắc)
    s_hist: np.ndarray        # (4,)  Tỷ lệ diện tích 4 mức độ bão hòa S
    v_hist: np.ndarray        # (4,)  Tỷ lệ diện tích 4 mức độ sáng V
    chromatic_ratio: float    # Tỷ lệ pixel hữu sắc (S >= 0.1 và V >= 0.1) trong vùng

    def to_vector(self) -> np.ndarray:
        """Ghép thành vector 20 chiều [H(12), S(4), V(4)]."""
        return np.concatenate([self.h_hist, self.s_hist, self.v_hist]).astype(np.float64)


@dataclass
class CylindricalHSVMean:
    """Vector màu trung bình của một vùng trong không gian hình trụ HSV."""
    x: float       # Trung bình S * cos(H)
    y: float       # Trung bình S * sin(H)
    v: float       # Trung bình V
    h_deg: float   # Góc sắc độ đại diện H_reg ∈ [0°, 360°) = atan2(y, x) mod 360°
    s: float       # Độ bão hòa đại diện S_reg = sqrt(x^2 + y^2) ∈ [0, 1]

    def to_cartesian(self) -> np.ndarray:
        """Tọa độ Descartes 3D (S*cos(H), S*sin(H), V) trong hình trụ HSV."""
        return np.array([self.x, self.y, self.v], dtype=np.float64)


@dataclass
class ColorFeatureResult:
    """Kết quả trích rút trọn bộ 41 đặc trưng Màu sắc kèm dữ liệu trung gian minh họa."""
    # Vector đặc trưng thành phần và tổng hợp
    hist_in: RegionalHSVHistogram    # 20 chiều Histogram HSV vùng tâm M_in
    hist_out: RegionalHSVHistogram   # 20 chiều Histogram HSV vùng cánh M_out
    mean_in: CylindricalHSVMean      # Vector màu trung bình μ_in trong hình trụ HSV
    mean_out: CylindricalHSVMean     # Vector màu trung bình μ_out trong hình trụ HSV
    contrast_in_out: float           # 1 chiều Độ tương phản màu tâm–cánh ΔE_{in-out}
    feature_vector: np.ndarray       # (41,) Vector đặc trưng Màu sắc F_color

    # Dữ liệu trung gian phục vụ minh họa Bước 3 và Bước 4
    image_hsv: np.ndarray            # Ảnh HSV chuẩn (H, W, 3) float64: H∈[0,360), S,V∈[0,1]
    h_bin_map: np.ndarray            # Bản đồ bin kênh H ∈ {0..11} (-1 cho pixel vô sắc)
    s_bin_map: np.ndarray            # Bản đồ bin kênh S ∈ {0..3}
    v_bin_map: np.ndarray            # Bản đồ bin kênh V ∈ {0..3}
    chromatic_mask: np.ndarray       # Mặt nạ pixel hữu sắc (S >= 0.1 và V >= 0.1), bool
    preprocessing: PreprocessingResult

    def to_dict(self) -> Dict[str, float]:
        """Xuất 41 đặc trưng dưới dạng từ điển {tên_đặc_trưng: giá_trị}."""
        return {
            name: float(val)
            for name, val in zip(COLOR_FEATURE_NAMES, self.feature_vector)
        }


def rgb_to_hsv(image_rgb: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi ảnh RGB 8-bit [0, 255] (hoặc float [0, 1]) sang không gian màu
    hình trụ HSV độ chính xác cao (float64) theo công thức chuẩn Gonzalez & Woods [2]:
    - H (Hue) ∈ [0°, 360°)
    - S (Saturation) ∈ [0, 1]
    - V (Value) ∈ [0, 1]
    """
    rgb = image_rgb.astype(np.float64)
    if np.issubdtype(image_rgb.dtype, np.integer) or float(np.max(rgb)) > 1.0:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = c_max - c_min

    # Kênh V (Value) = max(R, G, B)
    v = c_max

    # Kênh S (Saturation) = delta / c_max (bằng 0 khi c_max == 0)
    s = np.zeros_like(c_max)
    nonzero_v = c_max > 0.0
    s[nonzero_v] = delta[nonzero_v] / c_max[nonzero_v]

    # Kênh H (Hue) ∈ [0°, 360°)
    h = np.zeros_like(c_max)
    nonzero_delta = delta > 0.0

    r_max_mask = nonzero_delta & (c_max == r)
    g_max_mask = nonzero_delta & (c_max == g) & (~r_max_mask)
    b_max_mask = nonzero_delta & (~r_max_mask) & (~g_max_mask)

    h[r_max_mask] = 60.0 * (((g[r_max_mask] - b[r_max_mask]) / delta[r_max_mask]) % 6.0)
    h[g_max_mask] = 60.0 * (((b[g_max_mask] - r[g_max_mask]) / delta[g_max_mask]) + 2.0)
    h[b_max_mask] = 60.0 * (((r[b_max_mask] - g[b_max_mask]) / delta[b_max_mask]) + 4.0)
    h = np.mod(h, 360.0)

    return np.stack([h, s, v], axis=-1)


def quantize_hsv_channels(
    image_hsv: np.ndarray,
    h_bins: int = 12,
    s_bins: int = 4,
    v_bins: int = 4,
    hue_offset_deg: float = -15.0,
    achromatic_s_thresh: float = 0.1,
    achromatic_v_thresh: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Lượng tử hóa độc lập 3 kênh H, S, V theo đúng Mục 2.3.1:
    - Kênh H: 12 bin đều (30°/bin), dịch pha khởi đầu hue_offset_deg = -15°
      để bin 0 trải trên [-15°, 15°) (trọn vùng Đỏ).
      Các pixel vô sắc (S < 0.1 hoặc V < 0.1) được gán nhãn -1 để loại khỏi histogram H.
    - Kênh S: 4 bin đều trên [0, 1] -> {0, 1, 2, 3}.
    - Kênh V: 4 bin đều trên [0, 1] -> {0, 1, 2, 3}.
    """
    h = image_hsv[:, :, 0]
    s = image_hsv[:, :, 1]
    v = image_hsv[:, :, 2]

    # Mặt nạ pixel hữu sắc (loại bỏ pixel trắng/xám S < 0.1 và pixel tối đen V < 0.1)
    chromatic_mask = (s >= achromatic_s_thresh) & (v >= achromatic_v_thresh)

    # Kênh H: dịch pha -15° (tức cộng +15° mod 360° trước khi chia 30°)
    bin_width_deg = 360.0 / float(h_bins)
    h_shifted = np.mod(h - hue_offset_deg, 360.0)
    h_bin_map = np.floor(h_shifted / bin_width_deg).astype(np.int32)
    h_bin_map = np.clip(h_bin_map, 0, h_bins - 1)
    h_bin_map = np.where(chromatic_mask, h_bin_map, -1)

    # Kênh S và Kênh V: lượng tử hóa đều về 4 mức {0, 1, 2, 3}
    s_bin_map = np.floor(np.clip(s, 0.0, 1.0) * s_bins).astype(np.int32)
    s_bin_map = np.clip(s_bin_map, 0, s_bins - 1)

    v_bin_map = np.floor(np.clip(v, 0.0, 1.0) * v_bins).astype(np.int32)
    v_bin_map = np.clip(v_bin_map, 0, v_bins - 1)

    return h_bin_map, s_bin_map, v_bin_map, chromatic_mask


def compute_regional_hsv_histogram(
    h_bin_map: np.ndarray,
    s_bin_map: np.ndarray,
    v_bin_map: np.ndarray,
    chromatic_mask: np.ndarray,
    region_mask: np.ndarray,
    h_bins: int = 12,
    s_bins: int = 4,
    v_bins: int = 4,
) -> RegionalHSVHistogram:
    """
    Tính histogram màu HSV chuẩn hóa 20 chiều (12H + 4S + 4V) trên vùng M_region:
      H_k^{region} = (Số pixel thuộc M_region rơi vào bin k) / |M_region|
    - Pixel vô sắc (chromatic_mask == False) bị loại khỏi histogram H nhưng vẫn
      được tích lũy đầy đủ vào histogram S và V.
    - Nhờ chuẩn hóa theo tổng diện tích vùng |M_region|, đặc trưng bất biến
      tuyệt đối với kích thước bông hoa và phép xoay 2D trong mặt phẳng ảnh.
    """
    total_pixels = int(np.count_nonzero(region_mask))
    if total_pixels == 0:
        return RegionalHSVHistogram(
            h_hist=np.zeros(h_bins, dtype=np.float64),
            s_hist=np.zeros(s_bins, dtype=np.float64),
            v_hist=np.zeros(v_bins, dtype=np.float64),
            chromatic_ratio=0.0,
        )

    total_f = float(total_pixels)

    # Kênh H: chỉ tích lũy pixel hữu sắc nằm trong M_region
    valid_h_mask = region_mask & chromatic_mask
    h_vals = h_bin_map[valid_h_mask]
    h_counts = np.bincount(h_vals, minlength=h_bins)[:h_bins].astype(np.float64)
    h_hist = h_counts / total_f
    chromatic_ratio = float(h_vals.size) / total_f

    # Kênh S và V: tích lũy toàn bộ pixel nằm trong M_region
    s_vals = s_bin_map[region_mask]
    s_counts = np.bincount(s_vals, minlength=s_bins)[:s_bins].astype(np.float64)
    s_hist = s_counts / total_f

    v_vals = v_bin_map[region_mask]
    v_counts = np.bincount(v_vals, minlength=v_bins)[:v_bins].astype(np.float64)
    v_hist = v_counts / total_f

    return RegionalHSVHistogram(
        h_hist=h_hist,
        s_hist=s_hist,
        v_hist=v_hist,
        chromatic_ratio=chromatic_ratio,
    )


def compute_cylindrical_hsv_mean(
    image_hsv: np.ndarray, region_mask: np.ndarray
) -> CylindricalHSVMean:
    """
    Tính vector màu trung bình μ_region trong không gian hình trụ HSV trên vùng M_region:
      x_bar = mean(S * cos(H)),  y_bar = mean(S * sin(H)),  v_bar = mean(V)
    Cách biểu diễn hình trụ trực tiếp này xử lý chính xác tính tuần hoàn góc 0°/360°
    của Hue và tự động giảm trọng số nhiễu sắc độ của các pixel vô sắc (S ≈ 0).
    """
    if not np.any(region_mask):
        return CylindricalHSVMean(x=0.0, y=0.0, v=0.0, h_deg=0.0, s=0.0)

    h_rad = np.deg2rad(image_hsv[:, :, 0][region_mask])
    s_vals = image_hsv[:, :, 1][region_mask]
    v_vals = image_hsv[:, :, 2][region_mask]

    x_mean = float(np.mean(s_vals * np.cos(h_rad)))
    y_mean = float(np.mean(s_vals * np.sin(h_rad)))
    v_mean = float(np.mean(v_vals))

    s_rep = float(np.hypot(x_mean, y_mean))
    h_rep_deg = float(np.rad2deg(np.arctan2(y_mean, x_mean)) % 360.0) if s_rep > 1e-12 else 0.0

    return CylindricalHSVMean(
        x=x_mean,
        y=y_mean,
        v=v_mean,
        h_deg=h_rep_deg,
        s=s_rep,
    )


def compute_center_petal_color_contrast(
    image_hsv: np.ndarray,
    mask_in: np.ndarray,
    mask_out: np.ndarray,
) -> Tuple[float, CylindricalHSVMean, CylindricalHSVMean]:
    """
    Tính Đặc trưng 1B: Độ tương phản màu tâm–cánh ΔE_{in-out} (1 chiều) theo Mục 2.3.2:
      ΔE_{in-out} = sqrt( (S_in*cos(H_in) - S_out*cos(H_out))^2
                        + (S_in*sin(H_in) - S_out*sin(H_out))^2
                        + (V_in - V_out)^2 )
    """
    mean_in = compute_cylindrical_hsv_mean(image_hsv, mask_in)
    mean_out = compute_cylindrical_hsv_mean(image_hsv, mask_out)

    diff = mean_in.to_cartesian() - mean_out.to_cartesian()
    delta_e = float(np.linalg.norm(diff))
    return delta_e, mean_in, mean_out


def extract_color_features(
    image_input: Union[str, Path, np.ndarray, PreprocessingResult],
    h_bins: int = 12,
    s_bins: int = 4,
    v_bins: int = 4,
    hue_offset_deg: float = -15.0,
    achromatic_s_thresh: float = 0.1,
    achromatic_v_thresh: float = 0.1,
) -> ColorFeatureResult:
    """
    Hàm chính trích rút trọn bộ 41 chiều Đặc trưng Màu sắc (Feature Set 1: Color)
    từ đường dẫn ảnh, mảng RGB, hoặc kết quả tiền xử lý PreprocessingResult sẵn có:
    - 20 chiều: Histogram HSV (12H + 4S + 4V) trên vùng tâm/nhụy hoa (M_in)
    - 20 chiều: Histogram HSV (12H + 4S + 4V) trên vùng tràng cánh hoa (M_out)
    -  1 chiều: Độ tương phản màu tâm–cánh ΔE_{in-out} trong không gian hình trụ HSV
    """
    if isinstance(image_input, PreprocessingResult):
        prep = image_input
    else:
        prep = preprocess_flower_image(image_input)

    # Bước 1: Chuyển đổi RGB -> không gian màu hình trụ HSV
    image_hsv = rgb_to_hsv(prep.image_rgb)

    # Bước 2 (Đặc trưng 1A): Lượng tử hóa H (12), S (4), V (4) và tính histogram theo vùng
    h_bin_map, s_bin_map, v_bin_map, chromatic_mask = quantize_hsv_channels(
        image_hsv,
        h_bins=h_bins,
        s_bins=s_bins,
        v_bins=v_bins,
        hue_offset_deg=hue_offset_deg,
        achromatic_s_thresh=achromatic_s_thresh,
        achromatic_v_thresh=achromatic_v_thresh,
    )
    hist_in = compute_regional_hsv_histogram(
        h_bin_map,
        s_bin_map,
        v_bin_map,
        chromatic_mask,
        prep.mask_in,
        h_bins=h_bins,
        s_bins=s_bins,
        v_bins=v_bins,
    )
    hist_out = compute_regional_hsv_histogram(
        h_bin_map,
        s_bin_map,
        v_bin_map,
        chromatic_mask,
        prep.mask_out,
        h_bins=h_bins,
        s_bins=s_bins,
        v_bins=v_bins,
    )

    # Bước 3 (Đặc trưng 1B): Tính độ tương phản màu tâm–cánh ΔE_{in-out}
    contrast_in_out, mean_in, mean_out = compute_center_petal_color_contrast(
        image_hsv,
        prep.mask_in,
        prep.mask_out,
    )

    # Ghép thành vector đặc trưng màu sắc 41 chiều F_color
    feature_vector = np.concatenate(
        [
            hist_in.to_vector(),                                 # 20 chiều (chỉ số 0..19)
            hist_out.to_vector(),                                # 20 chiều (chỉ số 20..39)
            np.array([contrast_in_out], dtype=np.float64),       #  1 chiều (chỉ số 40)
        ]
    )

    return ColorFeatureResult(
        hist_in=hist_in,
        hist_out=hist_out,
        mean_in=mean_in,
        mean_out=mean_out,
        contrast_in_out=contrast_in_out,
        feature_vector=feature_vector,
        image_hsv=image_hsv,
        h_bin_map=h_bin_map,
        s_bin_map=s_bin_map,
        v_bin_map=v_bin_map,
        chromatic_mask=chromatic_mask,
        preprocessing=prep,
    )
