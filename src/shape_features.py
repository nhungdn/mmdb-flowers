# -*- coding: utf-8 -*-
"""
Module trích rút Bộ đặc trưng 3: Đặc trưng Hình dạng (Shape Features - 13 chiều)
theo đúng thiết kế tại Mục 2.5 của Báo cáo đợt 1:

Trích xuất từ mặt nạ nhị phân tiền cảnh bông hoa M(x,y) và đường bao ngoài
C = {(x_k, y_k)}_{k=1}^L thu được sau bước tiền xử lý chung:

- Đặc trưng 3A (3 chiều): Ba chỉ số hình thái học cơ bản (Morphological Shape Descriptors):
    1. Độ tròn / Độ gọn đường bao (Circularity C ∈ (0, 1]):
         C = (4 * π * A) / P^2
       (A: diện tích bông hoa theo pixel; P: chu vi đường bao ngoài).
    2. Độ đặc / Tỷ lệ lấp đầy bao lồi (Solidity S_shape ∈ (0, 1]):
         S_shape = A / A_convex
       (A_convex: diện tích bao lồi nhỏ nhất bao quanh toàn bộ đỉnh cánh hoa;
        phần khuyết bao lồi A_convex - A phản ánh tổng diện tích các khe chữ V giữa các cánh).
    3. Độ lệch tâm elip tương đương (Equivalent Ellipse Eccentricity e ∈ [0, 1)):
         e = sqrt(1 - (b / a)^2)
       (a, b: bán trục lớn và bán trục nhỏ của elip tương đương có cùng mô-men trung tâm
        bậc hai với vùng bông hoa M(x,y)).

- Đặc trưng 3B (10 chiều = 1 + 1 + 8): Chữ ký khoảng cách bán kính & Hệ số biên độ Fourier
  (Radial Distance Signature & Fourier Descriptors):
    Bắn tia từ trọng tâm (x_c, y_c) ra đường bao ngoài theo K = 360 hướng góc cách đều
    θ_k = k * 2π / 360, chuẩn hóa theo bán kính cực đại R_max:
      d(θ_k) = (1 / R_max) * max_{(x,y) ∈ ray θ_k, M(x,y)=1} sqrt((x - x_c)^2 + (y - y_c)^2)
    Từ tín hiệu tuần hoàn d(θ_k), trích rút:
    1. Số đỉnh cánh hoa / Cực đại cục bộ (N_peaks - 1 chiều):
       Đếm số cực đại cục bộ tuần hoàn của d(θ) sau khi làm mịn nhẹ bằng bộ lọc Gauss vòng.
    2. Biên độ dao động bán kính (σ_d - 1 chiều):
       Độ lệch chuẩn của d(θ), đo độ sâu tương đối của các khe xẻ giữa cánh hoa.
    3. 8 hệ số biên độ biến đổi Fourier rời rạc (DFT) bậc thấp (|F_1|, ..., |F_8| - 8 chiều):
         |F_m| = (1 / K) * | sum_{k=0}^{K-1} d(θ_k) * exp(-j * 2π * m * k / K) |,  m = 1..8
       Lấy mô-đun phức giúp triệt tiêu góc pha, đạt bất biến tuyệt đối với phép xoay 2D
       và đo trực tiếp năng lượng đối xứng xoay bậc m (số cánh = m).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from src.preprocessing import PreprocessingResult, preprocess_flower_image


# Tên chuẩn của 13 chiều đặc trưng Hình dạng (dùng cho CSDL, CSV và Báo cáo)
SHAPE_FEATURE_NAMES: List[str] = [
    "shape_circularity",
    "shape_solidity",
    "shape_eccentricity",
    "shape_petal_peaks",
    "shape_radial_std",
    "shape_fourier_1",
    "shape_fourier_2",
    "shape_fourier_3",
    "shape_fourier_4",
    "shape_fourier_5",
    "shape_fourier_6",
    "shape_fourier_7",
    "shape_fourier_8",
]


@dataclass
class MorphologicalShapeStats:
    """Ba chỉ số hình thái học cơ bản (Feature 3A - 3 chiều) kèm hình học trung gian."""
    circularity: float           # C = 4*pi*A / P^2 ∈ (0, 1]
    solidity: float              # S_shape = A / A_convex ∈ (0, 1]
    eccentricity: float          # e = sqrt(1 - (b/a)^2) ∈ [0, 1)

    # Các đại lượng hình học trung gian phục vụ kiểm định & trực quan hóa
    area: float                  # Diện tích bông hoa A (pixel)
    perimeter: float             # Chu vi đường bao ngoài P (pixel)
    convex_area: float           # Diện tích bao lồi A_convex (pixel)
    semi_major_axis: float       # Bán trục lớn a của elip tương đương (pixel)
    semi_minor_axis: float       # Bán trục nhỏ b của elip tương đương (pixel)
    orientation_rad: float       # Góc nghiêng trục lớn elip tương đương (radian)
    contour: np.ndarray          # (L, 2) tọa độ (x, y) các điểm trên đường bao ngoài C
    convex_hull: np.ndarray      # (H_pts, 2) tọa độ (x, y) các đỉnh bao lồi
    convex_hull_mask: np.ndarray # (H, W) mặt nạ nhị phân vùng bao lồi, bool

    def to_vector(self) -> np.ndarray:
        """Xuất vector 3 chiều [Circularity, Solidity, Eccentricity]."""
        return np.array(
            [self.circularity, self.solidity, self.eccentricity],
            dtype=np.float64,
        )


@dataclass
class RadialFourierStats:
    """Chữ ký khoảng cách bán kính & Hệ số Fourier (Feature 3B - 10 chiều) kèm tín hiệu trung gian."""
    petal_peaks: int                 # N_peaks: Số cực đại cục bộ của d(θ) sau làm mịn nhẹ (1 chiều)
    radial_std: float                # σ_d: Độ lệch chuẩn của d(θ) (1 chiều)
    fourier_magnitudes: np.ndarray   # (8,) |F_1|, |F_2|, ..., |F_8| (8 chiều)

    # Tín hiệu trung gian phục vụ minh họa
    angles_rad: np.ndarray           # (K,) Góc bắn tia θ_k ∈ [0, 2π)
    radial_signature: np.ndarray     # (K,) Chữ ký bán kính chuẩn hóa d(θ_k) ∈ [0, 1]
    smoothed_signature: np.ndarray   # (K,) Tín hiệu d(θ_k) sau làm mịn Gauss tuần hoàn
    peak_indices: np.ndarray         # Chỉ số k ∈ {0..K-1} của các đỉnh cánh hoa phát hiện được
    ray_endpoints: np.ndarray        # (K, 2) Tọa độ (x, y) điểm giao xa nhất trên từng tia

    def to_vector(self) -> np.ndarray:
        """Xuất vector 10 chiều [N_peaks, σ_d, |F_1|..|F_8|]."""
        return np.concatenate(
            [
                np.array([float(self.petal_peaks), self.radial_std], dtype=np.float64),
                self.fourier_magnitudes.astype(np.float64),
            ]
        )


@dataclass
class ShapeFeatureResult:
    """Kết quả trích rút trọn bộ 13 đặc trưng Hình dạng kèm dữ liệu trung gian minh họa."""
    morphological: MorphologicalShapeStats  # 3 chiều Đặc trưng 3A
    radial_fourier: RadialFourierStats      # 10 chiều Đặc trưng 3B
    feature_vector: np.ndarray              # (13,) Vector đặc trưng Hình dạng F_shape
    preprocessing: PreprocessingResult

    def to_dict(self) -> Dict[str, float]:
        """Xuất 13 đặc trưng dưới dạng từ điển {tên_đặc_trưng: giá_trị}."""
        return {
            name: float(val)
            for name, val in zip(SHAPE_FEATURE_NAMES, self.feature_vector)
        }


def extract_outer_contour(mask: np.ndarray) -> np.ndarray:
    """
    Trích xuất đường bao ngoài lớn nhất C = {(x_k, y_k)}_{k=1}^L từ mặt nạ nhị phân M(x,y)
    với tất cả điểm biên liên tiếp (CHAIN_APPROX_NONE).
    Trả về mảng OpenCV contour shape (L, 1, 2) kiểu int32.
    """
    mask_u8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Không tìm thấy đường bao ngoài trong mặt nạ bông hoa.")
    return max(contours, key=cv2.contourArea)


def compute_equivalent_ellipse(
    mask: np.ndarray,
    centroid: Tuple[float, float],
) -> Tuple[float, float, float, float]:
    """
    Tính bán trục lớn a, bán trục nhỏ b, góc nghiêng φ và độ lệch tâm e
    của elip tương đương có cùng mô-men trung tâm bậc hai với mặt nạ M(x,y):
      μ_20 = mean((x - x_c)^2),  μ_02 = mean((y - y_c)^2),  μ_11 = mean((x - x_c)(y - y_c))
      λ_1, λ_2 = 0.5 * ((μ_20 + μ_02) ± sqrt((μ_20 - μ_02)^2 + 4 * μ_11^2))
      a = 2 * sqrt(λ_1),  b = 2 * sqrt(λ_2),  e = sqrt(1 - (b / a)^2) ∈ [0, 1)
    """
    y_idx, x_idx = np.nonzero(mask)
    if x_idx.size == 0:
        return 0.0, 0.0, 0.0, 0.0

    x_c, y_c = centroid
    dx = x_idx.astype(np.float64) - x_c
    dy = y_idx.astype(np.float64) - y_c

    mu_20 = float(np.mean(dx * dx))
    mu_02 = float(np.mean(dy * dy))
    mu_11 = float(np.mean(dx * dy))

    common = np.hypot(mu_20 - mu_02, 2.0 * mu_11)
    lambda_1 = max(0.0, 0.5 * (mu_20 + mu_02 + common))
    lambda_2 = max(0.0, 0.5 * (mu_20 + mu_02 - common))

    semi_major = 2.0 * float(np.sqrt(lambda_1))
    semi_minor = 2.0 * float(np.sqrt(lambda_2))
    orientation_rad = 0.5 * float(np.arctan2(2.0 * mu_11, mu_20 - mu_02))

    if lambda_1 <= 1e-12:
        eccentricity = 0.0
    else:
        ratio_sq = np.clip(lambda_2 / lambda_1, 0.0, 1.0)
        eccentricity = float(np.sqrt(1.0 - ratio_sq))

    return semi_major, semi_minor, orientation_rad, eccentricity


def compute_morphological_shape_descriptors(
    mask: np.ndarray,
    centroid: Tuple[float, float],
) -> MorphologicalShapeStats:
    """
    Tính Đặc trưng 3A: Ba chỉ số hình thái học cơ bản theo Mục 2.5.1:
      - Circularity C = 4 * π * A / P^2 ∈ (0, 1]
      - Solidity S_shape = A / A_convex ∈ (0, 1]
      - Eccentricity e = sqrt(1 - (b / a)^2) ∈ [0, 1)
    """
    contour_cv = extract_outer_contour(mask)
    hull_cv = cv2.convexHull(contour_cv)

    # Diện tích A tính theo đúng số pixel tiền cảnh (đồng nhất Mục 2.2.1)
    area = float(np.count_nonzero(mask))
    perimeter = float(cv2.arcLength(contour_cv, closed=True))

    # Diện tích bao lồi A_convex trên cùng lưới pixel (đảm bảo M ⊆ M_convex và S_shape ∈ (0, 1])
    hull_mask_u8 = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(hull_mask_u8, [hull_cv], contourIdx=-1, color=1, thickness=-1)
    convex_hull_mask = (hull_mask_u8 > 0) | (mask > 0)
    convex_area = float(np.count_nonzero(convex_hull_mask))

    if perimeter > 1e-12:
        circularity = float(np.clip((4.0 * np.pi * area) / (perimeter * perimeter), 0.0, 1.0))
    else:
        circularity = 0.0

    solidity = float(np.clip(area / convex_area, 0.0, 1.0)) if convex_area > 0.0 else 0.0

    semi_major, semi_minor, orientation_rad, eccentricity = compute_equivalent_ellipse(
        mask, centroid
    )

    return MorphologicalShapeStats(
        circularity=circularity,
        solidity=solidity,
        eccentricity=eccentricity,
        area=area,
        perimeter=perimeter,
        convex_area=convex_area,
        semi_major_axis=semi_major,
        semi_minor_axis=semi_minor,
        orientation_rad=orientation_rad,
        contour=contour_cv.reshape(-1, 2),
        convex_hull=hull_cv.reshape(-1, 2),
        convex_hull_mask=convex_hull_mask,
    )


def compute_radial_distance_signature(
    mask: np.ndarray,
    centroid: Tuple[float, float],
    r_max: float,
    num_angles: int = 360,
    radial_step: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tính chữ ký khoảng cách bán kính 1D chuẩn hóa d(θ_k) ∈ (0, 1] theo Mục 2.5.2:
      θ_k = k * 2π / K,   k = 0, 1, ..., K - 1  (K = 360)
      d(θ_k) = (1 / R_max) * max_{(x,y) ∈ ray θ_k, M(x,y)=1} sqrt((x - x_c)^2 + (y - y_c)^2)

    Bắn tia với bước nhảy mảnh radial_step = 0.5 px dọc theo [0, R_max] đảm bảo không
    bỏ sót đầu cánh hoa mảnh và xác định đúng giao điểm biên xa nhất trên mỗi hướng góc.
    """
    h, w = mask.shape
    x_c, y_c = centroid
    r_max_safe = float(r_max) if r_max > 1e-12 else 1.0

    angles_rad = np.linspace(0.0, 2.0 * np.pi, num=num_angles, endpoint=False, dtype=np.float64)
    cos_t = np.cos(angles_rad)
    sin_t = np.sin(angles_rad)

    num_steps = max(2, int(np.ceil(r_max_safe / radial_step)) + 1)
    r_samples = np.linspace(0.0, r_max_safe, num=num_steps, dtype=np.float64)

    # Tọa độ lưới điểm dọc theo tất cả K tia: shape (K, num_steps)
    xs = np.rint(x_c + np.outer(cos_t, r_samples)).astype(np.int32)
    ys = np.rint(y_c + np.outer(sin_t, r_samples)).astype(np.int32)

    in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    hits = np.zeros_like(in_bounds, dtype=bool)
    hits[in_bounds] = mask[ys[in_bounds], xs[in_bounds]]

    # Tìm chỉ số bán kính lớn nhất có M(y, x) = 1 trên từng tia
    has_hit = np.any(hits, axis=1)
    rev_first = np.argmax(hits[:, ::-1], axis=1)
    max_s_idx = (num_steps - 1) - rev_first

    row_idx = np.arange(num_angles)
    end_x = np.where(has_hit, xs[row_idx, max_s_idx].astype(np.float64), x_c)
    end_y = np.where(has_hit, ys[row_idx, max_s_idx].astype(np.float64), y_c)

    raw_dist = np.where(has_hit, np.hypot(end_x - x_c, end_y - y_c), 0.0)
    radial_signature = np.clip(raw_dist / r_max_safe, 0.0, 1.0)
    ray_endpoints = np.stack([end_x, end_y], axis=-1)

    return angles_rad, radial_signature, ray_endpoints


def detect_circular_radial_peaks(
    radial_signature: np.ndarray,
    smooth_sigma: float = 2.0,
    min_peak_distance: int = 6,
    min_peak_prominence: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Làm mịn tuần hoàn (circular Gaussian smoothing) tín hiệu chữ ký bán kính d(θ_k)
    và đếm các cực đại cục bộ (đỉnh cánh hoa N_peaks) đảm bảo bất biến xoay hoàn toàn
    tại điểm nối chu kỳ 0°/360°.
    """
    k_len = int(radial_signature.size)
    if k_len == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.int32)

    # Làm mịn nhẹ tuần hoàn bằng Gaussian filter (mode='wrap')
    if smooth_sigma > 0.0:
        smoothed = gaussian_filter1d(radial_signature, sigma=smooth_sigma, mode="wrap")
    else:
        smoothed = radial_signature.astype(np.float64).copy()

    # Mở rộng tín hiệu tuần hoàn hai đầu để find_peaks xử lý chính xác đỉnh nằm sát 0°/360°
    pad = k_len // 2
    extended = np.concatenate([smoothed[-pad:], smoothed, smoothed[:pad]])

    peaks_ext, _ = find_peaks(
        extended,
        distance=max(1, int(min_peak_distance)),
        prominence=float(min_peak_prominence),
    )

    # Lọc lại các đỉnh nằm trong chu kỳ gốc [pad, pad + K)
    valid = (peaks_ext >= pad) & (peaks_ext < pad + k_len)
    peak_indices = np.sort((peaks_ext[valid] - pad).astype(np.int32))
    return smoothed, peak_indices


def compute_radial_fourier_descriptors(
    mask: np.ndarray,
    centroid: Tuple[float, float],
    r_max: float,
    num_angles: int = 360,
    radial_step: float = 0.5,
    smooth_sigma: float = 2.0,
    min_peak_distance: int = 6,
    min_peak_prominence: float = 0.015,
    num_fourier_coeffs: int = 8,
) -> RadialFourierStats:
    """
    Tính Đặc trưng 3B: Chữ ký khoảng cách bán kính & Hệ số Fourier (10 chiều) theo Mục 2.5.2:
      - N_peaks (1 chiều): Số đỉnh cánh hoa (cực đại cục bộ của d(θ) sau làm mịn nhẹ)
      - σ_d (1 chiều): Độ lệch chuẩn của d(θ)
      - |F_1|, ..., |F_8| (8 chiều): 8 hệ số biên độ DFT đầu tiên:
            |F_m| = (1 / K) * | sum_{k=0}^{K-1} d(θ_k) * exp(-j 2π m k / K) |
    """
    angles_rad, radial_signature, ray_endpoints = compute_radial_distance_signature(
        mask=mask,
        centroid=centroid,
        r_max=r_max,
        num_angles=num_angles,
        radial_step=radial_step,
    )

    smoothed_signature, peak_indices = detect_circular_radial_peaks(
        radial_signature=radial_signature,
        smooth_sigma=smooth_sigma,
        min_peak_distance=min_peak_distance,
        min_peak_prominence=min_peak_prominence,
    )
    petal_peaks = int(peak_indices.size)
    radial_std = float(np.std(radial_signature))

    # Biến đổi Fourier rời rạc (DFT) và lấy mô-đun 8 bậc hài đầu tiên m = 1..8
    dft_coeffs = np.fft.fft(radial_signature)
    fourier_magnitudes = (
        np.abs(dft_coeffs[1 : num_fourier_coeffs + 1]) / float(num_angles)
    ).astype(np.float64)

    return RadialFourierStats(
        petal_peaks=petal_peaks,
        radial_std=radial_std,
        fourier_magnitudes=fourier_magnitudes,
        angles_rad=angles_rad,
        radial_signature=radial_signature,
        smoothed_signature=smoothed_signature,
        peak_indices=peak_indices,
        ray_endpoints=ray_endpoints,
    )


def extract_shape_features(
    image_input: Union[str, Path, np.ndarray, PreprocessingResult],
    num_angles: int = 360,
    radial_step: float = 0.5,
    smooth_sigma: float = 2.0,
    min_peak_distance: int = 6,
    min_peak_prominence: float = 0.015,
    num_fourier_coeffs: int = 8,
) -> ShapeFeatureResult:
    """
    Hàm chính trích rút trọn bộ 13 chiều Đặc trưng Hình dạng (Feature Set 3: Shape)
    từ đường dẫn ảnh, mảng RGB, hoặc kết quả tiền xử lý PreprocessingResult sẵn có:
    -  3 chiều (3A): Circularity C, Solidity S_shape, Eccentricity e
    - 10 chiều (3B): Petal Peak Count N_peaks (1), Radial Std σ_d (1),
                     8 hệ số biên độ Fourier |F_1|..|F_8| (8)
    """
    if isinstance(image_input, PreprocessingResult):
        prep = image_input
    else:
        prep = preprocess_flower_image(image_input)

    # Bước 1 (Đặc trưng 3A): Ba chỉ số hình thái học từ mặt nạ M(x,y) và đường bao ngoài C
    morphological = compute_morphological_shape_descriptors(
        mask=prep.mask,
        centroid=prep.centroid,
    )

    # Bước 2 (Đặc trưng 3B): Chữ ký bán kính K = 360 góc, đếm đỉnh cánh, độ lệch chuẩn và 8 hệ số DFT
    radial_fourier = compute_radial_fourier_descriptors(
        mask=prep.mask,
        centroid=prep.centroid,
        r_max=prep.r_max,
        num_angles=num_angles,
        radial_step=radial_step,
        smooth_sigma=smooth_sigma,
        min_peak_distance=min_peak_distance,
        min_peak_prominence=min_peak_prominence,
        num_fourier_coeffs=num_fourier_coeffs,
    )

    # Ghép thành vector đặc trưng hình dạng 13 chiều F_shape
    feature_vector = np.concatenate(
        [
            morphological.to_vector(),   # 3 chiều  (chỉ số 0..2)
            radial_fourier.to_vector(),  # 10 chiều (chỉ số 3..12)
        ]
    )

    return ShapeFeatureResult(
        morphological=morphological,
        radial_fourier=radial_fourier,
        feature_vector=feature_vector,
        preprocessing=prep,
    )
