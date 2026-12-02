# -*- coding: utf-8 -*-
"""
Module trích rút Bộ đặc trưng 2: Đặc trưng Kết cấu bề mặt (Texture Features - 28 chiều)
theo đúng thiết kế tại Mục 2.4 của Báo cáo đợt 1:

- Chuyển đổi ảnh xám độ chói (Luminance Grayscale):
    I_gray(x,y) = 0.299 * R(x,y) + 0.587 * G(x,y) + 0.114 * B(x,y)
- Đặc trưng 2A (20 chiều = 10 bin vùng tâm M_in + 10 bin vùng cánh M_out):
    Histogram mẫu nhị phân cục bộ đồng nhất bất biến xoay LBP_{8,2}^{riu2} (P = 8, R = 2 px).
- Đặc trưng 2B (8 chiều = 4 chỉ số vùng tâm M_in + 4 chỉ số vùng cánh M_out):
    4 chỉ số thống kê Haralick từ Ma trận đồng xuất hiện mức xám GLCM P(i,j)
    (lượng tử hóa N_g = 32 mức xám, khoảng cách d = 2 px, trung bình trên 4 hướng
    0°, 45°, 90°, 135°, chỉ tích lũy các cặp pixel cùng nằm trong M_region):
    1. Contrast (Độ tương phản cục bộ)
    2. Energy / ASM (Năng lượng / Độ đồng đều bề mặt)
    3. Homogeneity (Độ đồng nhất / Độ mượt chuyển sắc)
    4. Entropy (Độ phức tạp / Độ hỗn loạn kết cấu)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from src.preprocessing import PreprocessingResult, preprocess_flower_image


# Tên chuẩn của 28 chiều đặc trưng Texture (dùng cho CSDL, CSV và Báo cáo)
TEXTURE_FEATURE_NAMES: List[str] = (
    [f"lbp_in_bin_{k}" for k in range(10)]
    + [f"lbp_out_bin_{k}" for k in range(10)]
    + [
        "glcm_in_contrast",
        "glcm_in_energy",
        "glcm_in_homogeneity",
        "glcm_in_entropy",
        "glcm_out_contrast",
        "glcm_out_energy",
        "glcm_out_homogeneity",
        "glcm_out_entropy",
    ]
)

@dataclass
class GLCMStats:
    """Bốn chỉ số thống kê Haralick trích rút từ ma trận GLCM chuẩn hóa P(i,j)."""
    contrast: float
    energy: float
    homogeneity: float
    entropy: float
    matrix_p: np.ndarray  # Ma trận đồng xuất hiện chuẩn hóa P(i,j) kích thước (N_g, N_g)

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.contrast, self.energy, self.homogeneity, self.entropy],
            dtype=np.float64,
        )


@dataclass
class TextureFeatureResult:
    """Kết quả trích rút trọn bộ 28 đặc trưng Texture kèm dữ liệu trung gian minh họa."""
    # Vector đặc trưng thành phần và tổng hợp
    lbp_hist_in: np.ndarray          # (10,) Histogram LBP vùng tâm M_in
    lbp_hist_out: np.ndarray         # (10,) Histogram LBP vùng cánh M_out
    glcm_in: GLCMStats               # 4 chỉ số GLCM + ma trận P_in vùng tâm M_in
    glcm_out: GLCMStats              # 4 chỉ số GLCM + ma trận P_out vùng cánh M_out
    feature_vector: np.ndarray       # (28,) Vector đặc trưng Texture F_texture

    # Dữ liệu trung gian phục vụ minh họa Bước 3 và Bước 4b
    image_gray: np.ndarray           # Ảnh đa mức xám độ chói I_gray(x,y) ∈ [0, 255]
    quantized_gray: np.ndarray       # Ảnh lượng tử hóa N_g = 32 mức xám ∈ {0..31}
    lbp_code_map: np.ndarray         # Bản đồ mã LBP_{8,2}^{riu2}(x,y) ∈ {0..9}
    preprocessing: PreprocessingResult

    def to_dict(self) -> Dict[str, float]:
        """Xuất 28 đặc trưng dưới dạng từ điển {tên_đặc_trưng: giá_trị}."""
        return {
            name: float(val)
            for name, val in zip(TEXTURE_FEATURE_NAMES, self.feature_vector)
        }

def _build_lbp_riu2_lookup_table() -> np.ndarray:
    """
    Khởi tạo bảng tra cứu (Lookup Table) 256 phần tử cho toán tử LBP_{8,R}^{riu2}:
    - Với mỗi mẫu nhị phân 8-bit b ∈ [0, 255]:
      Đếm số lần chuyển bit 0 <-> 1 vòng quanh 8 lân cận:
        U(b) = |b_7 - b_0| + sum_{p=1..7} |b_p - b_{p-1}|
    - Nếu U(b) <= 2 (mẫu đồng nhất - uniform): mã = tổng số bit 1 (từ 0 đến 8).
    - Nếu U(b) > 2 (mẫu không đồng nhất - non-uniform): mã = 9.
    """
    lut = np.zeros(256, dtype=np.uint8)
    for pattern in range(256):
        bits = [(pattern >> p) & 1 for p in range(8)]
        transitions = abs(bits[7] - bits[0]) + sum(
            abs(bits[p] - bits[p - 1]) for p in range(1, 8)
        )
        if transitions <= 2:
            lut[pattern] = sum(bits)
        else:
            lut[pattern] = 9
    return lut


# Bảng tra cứu tĩnh được tính 1 lần duy nhất khi nạp module
LBP_8_RIU2_LUT: np.ndarray = _build_lbp_riu2_lookup_table()

# chuyen RGB sang Gray
def rgb_to_luminance_gray(image_rgb: np.ndarray) -> np.ndarray:
    r = image_rgb[:, :, 0].astype(np.float64) # quét qua tất cả các hàng và các cột, tại mỗi pixel, lấy ra giá trị cường độ của màu Đỏ
    g = image_rgb[:, :, 1].astype(np.float64)
    b = image_rgb[:, :, 2].astype(np.float64)
    return 0.299 * r + 0.587 * g + 0.114 * b


def compute_lbp_riu2_map(image_gray: np.ndarray, radius: float = 2.0) -> np.ndarray:
    """
    Tính bản đồ mã mẫu nhị phân cục bộ đồng nhất bất biến xoay LBP_{8,2}^{riu2}(x,y)
    với P = 8 điểm lân cận cách tâm bán kính R = 2.0 pixel:
    - Các điểm lân cận nằm trên trục tọa độ (p = 0, 2, 4, 6) được lấy trực tiếp trên lưới pixel.
    - Các điểm lân cận chéo (p = 1, 3, 5, 7) được nội suy song tuyến (bilinear interpolation)
      chính xác theo công thức chuẩn của Ojala et al. [4].
    """
    h, w = image_gray.shape
    pad = int(np.ceil(radius)) + 1
    padded = np.pad(image_gray, pad_width=pad, mode="edge")

    y0, y1 = pad, pad + h
    x0, x1 = pad, pad + w
    g_c = padded[y0:y1, x0:x1]

    pattern = np.zeros((h, w), dtype=np.uint8)
    # Sai số nhỏ tránh nhiễu dấu phẩy động trên vùng phẳng hoàn toàn (g_p == g_c)
    eps = 1e-9

    for p in range(8):
        angle = 2.0 * np.pi * p / 8.0
        dx = radius * np.cos(angle)
        dy = -radius * np.sin(angle)

        # Kiểm tra nếu tọa độ lân cận rơi sát nút lưới nguyên
        if abs(dx - round(dx)) < 1e-6 and abs(dy - round(dy)) < 1e-6:
            ix = int(round(dx))
            iy = int(round(dy))
            g_p = padded[y0 + iy : y1 + iy, x0 + ix : x1 + ix]
        else:
            # Nội suy song tuyến (Bilinear Interpolation) cho điểm lân cận chéo
            fx = int(np.floor(dx))
            fy = int(np.floor(dy))
            cx = fx + 1
            cy = fy + 1
            tx = dx - fx
            ty = dy - fy

            g00 = padded[y0 + fy : y1 + fy, x0 + fx : x1 + fx]
            g01 = padded[y0 + fy : y1 + fy, x0 + cx : x1 + cx]
            g10 = padded[y0 + cy : y1 + cy, x0 + fx : x1 + fx]
            g11 = padded[y0 + cy : y1 + cy, x0 + cx : x1 + cx]

            g_p = (
                (1.0 - tx) * (1.0 - ty) * g00
                + tx * (1.0 - ty) * g01
                + (1.0 - tx) * ty * g10
                + tx * ty * g11
            )

        bit = (g_p - g_c >= -eps).astype(np.uint8)
        pattern |= bit << p

    return LBP_8_RIU2_LUT[pattern]


def compute_regional_lbp_histogram(
    lbp_code_map: np.ndarray, region_mask: np.ndarray
) -> np.ndarray:
    """
    Tính histogram chuẩn hóa 10 bin (mã 0..9) của LBP_{8,2}^{riu2} trên vùng M_region.
    Tổng tần suất 10 bin bằng 1.0, đảm bảo bất biến với tỷ lệ kích thước và góc xoay 2D.
    """
    region_codes = lbp_code_map[region_mask]
    if region_codes.size == 0:
        return np.zeros(10, dtype=np.float64)

    counts = np.bincount(region_codes, minlength=10)[:10].astype(np.float64)
    total = float(region_codes.size)
    return counts / total


def quantize_gray_levels(image_gray: np.ndarray, num_levels: int = 32) -> np.ndarray:
    """
    Lượng tử hóa ảnh xám [0, 255] về N_g = 32 mức xám {0, 1, ..., 31} theo Mục 2.4.2.
    """
    clipped = np.clip(image_gray, 0.0, 255.0)
    quantized = np.floor(clipped / 256.0 * num_levels).astype(np.int32)
    return np.clip(quantized, 0, num_levels - 1)


def compute_masked_glcm_stats(
    quantized_gray: np.ndarray,
    region_mask: np.ndarray,
    num_levels: int = 32,
    distance: int = 2,
) -> GLCMStats:
    """
    Xây dựng Ma trận đồng xuất hiện mức xám chuẩn hóa P(i,j) trên vùng M_region
    theo đúng quy định tại Mục 2.4.2:
    - Số mức xám lượng tử hóa: N_g = 32
    - Khoảng cách cặp pixel: d = 2 px
    - Trung bình trên 4 hướng chuẩn: 0° (0, d), 45° (-d, d), 90° (-d, 0), 135° (-d, -d)
    - Ràng buộc vùng: Chỉ tích lũy các cặp pixel mà CẢ HAI pixel đều thuộc M_region
      (loại bỏ hoàn toàn các cặp pixel vắt qua biên ra vùng nền đen hoặc sang vùng khác).
    - Tính 4 chỉ số thống kê Haralick: Contrast, Energy (ASM), Homogeneity, Entropy.
    """
    h, w = quantized_gray.shape
    d = int(distance)

    # 4 vector dịch chuyển (dy, dx) ứng với 0°, 45°, 90°, 135°
    offsets: List[Tuple[int, int]] = [
        (0, d),     # 0°
        (-d, d),    # 45°
        (-d, 0),    # 90°
        (-d, -d),   # 135°
    ]

    p_matrices: List[np.ndarray] = []

    for dy, dx in offsets:
        # Xác định miền giao cắt hợp lệ của ảnh khi dịch chuyển (dy, dx)
        y1_start = max(0, -dy)
        y1_end = min(h, h - dy)
        x1_start = max(0, -dx)
        x1_end = min(w, w - dx)

        y2_start = y1_start + dy
        y2_end = y1_end + dy
        x2_start = x1_start + dx
        x2_end = x1_end + dx

        m1 = region_mask[y1_start:y1_end, x1_start:x1_end]
        m2 = region_mask[y2_start:y2_end, x2_start:x2_end]

        # Chỉ giữ các cặp pixel mà cả 2 đầu mút đều nằm trong M_region
        valid_pairs = m1 & m2
        if not np.any(valid_pairs):
            continue

        q1 = quantized_gray[y1_start:y1_end, x1_start:x1_end][valid_pairs]
        q2 = quantized_gray[y2_start:y2_end, x2_start:x2_end][valid_pairs]

        # Tích lũy đối xứng (i, j) và (j, i) theo định nghĩa Haralick
        flat_indices_forward = q1 * num_levels + q2
        flat_indices_backward = q2 * num_levels + q1

        counts = np.bincount(
            flat_indices_forward, minlength=num_levels * num_levels
        ) + np.bincount(
            flat_indices_backward, minlength=num_levels * num_levels
        )
        c_theta = counts.reshape((num_levels, num_levels)).astype(np.float64)
        total_pairs = float(np.sum(c_theta))
        if total_pairs > 0:
            p_matrices.append(c_theta / total_pairs)

    if not p_matrices:
        empty_p = np.zeros((num_levels, num_levels), dtype=np.float64)
        return GLCMStats(0.0, 0.0, 0.0, 0.0, empty_p)

    # Trung bình ma trận chuẩn hóa P(i,j) qua 4 hướng để đạt bất biến xoay
    p_avg = np.mean(p_matrices, axis=0)
    # Chuẩn hóa lại để đảm bảo tổng xác suất = 1.0 tuyệt đối
    p_sum = float(np.sum(p_avg))
    if p_sum > 0:
        p_avg = p_avg / p_sum

    # Lưới chỉ số (i, j) để tính 4 đại lượng Haralick bằng phép toán ma trận
    ii, jj = np.meshgrid(
        np.arange(num_levels, dtype=np.float64),
        np.arange(num_levels, dtype=np.float64),
        indexing="ij",
    )
    diff = np.abs(ii - jj)

    # 1. Local Contrast: sum_{i,j} (i - j)^2 * P(i,j)
    contrast = float(np.sum((diff ** 2) * p_avg))

    # 2. Energy / Angular Second Moment (ASM): sum_{i,j} P(i,j)^2
    energy = float(np.sum(p_avg ** 2))

    # 3. Homogeneity (Inverse Difference Moment): sum_{i,j} P(i,j) / (1 + |i - j|)
    homogeneity = float(np.sum(p_avg / (1.0 + diff)))

    # 4. Texture Entropy: -sum_{i,j} P(i,j) * log2(P(i,j)) (với P(i,j) > 0)
    nonzero_mask = p_avg > 0
    entropy = float(-np.sum(p_avg[nonzero_mask] * np.log2(p_avg[nonzero_mask])))

    return GLCMStats(
        contrast=contrast,
        energy=energy,
        homogeneity=homogeneity,
        entropy=entropy,
        matrix_p=p_avg,
    )


def extract_texture_features(
    image_input: Union[str, Path, np.ndarray, PreprocessingResult],
    lbp_radius: float = 2.0,
    glcm_levels: int = 32,
    glcm_distance: int = 2,
) -> TextureFeatureResult:
    """
    Hàm chính trích rút trọn bộ 28 chiều Đặc trưng Kết cấu (Feature Set 2: Texture)
    từ đường dẫn ảnh, mảng RGB, hoặc kết quả tiền xử lý PreprocessingResult sẵn có:
    - 10 chiều: LBP_{8,2}^{riu2} histogram trên vùng nhụy/tâm hoa (M_in)
    - 10 chiều: LBP_{8,2}^{riu2} histogram trên vùng cánh hoa (M_out)
    - 4 chiều: GLCM Haralick (Contrast, Energy, Homogeneity, Entropy) trên M_in
    - 4 chiều: GLCM Haralick (Contrast, Energy, Homogeneity, Entropy) trên M_out
    """
    if isinstance(image_input, PreprocessingResult):
        prep = image_input
    else:
        prep = preprocess_flower_image(image_input)

    # Bước 1: Chuyển đổi sang ảnh đa mức xám độ chói I_gray(x,y)
    image_gray = rgb_to_luminance_gray(prep.image_rgb)

    # Bước 2 (Đặc trưng 2A): Tính bản đồ LBP_{8,2}^{riu2} và histogram 10 bin cho M_in, M_out
    lbp_code_map = compute_lbp_riu2_map(image_gray, radius=lbp_radius)
    lbp_hist_in = compute_regional_lbp_histogram(lbp_code_map, prep.mask_in)
    lbp_hist_out = compute_regional_lbp_histogram(lbp_code_map, prep.mask_out)

    # Bước 3 (Đặc trưng 2B): Lượng tử hóa 32 mức xám và tính 4 chỉ số GLCM cho M_in, M_out
    quantized_gray = quantize_gray_levels(image_gray, num_levels=glcm_levels)
    glcm_in = compute_masked_glcm_stats(
        quantized_gray,
        prep.mask_in,
        num_levels=glcm_levels,
        distance=glcm_distance,
    )
    glcm_out = compute_masked_glcm_stats(
        quantized_gray,
        prep.mask_out,
        num_levels=glcm_levels,
        distance=glcm_distance,
    )

    # Ghép thành vector đặc trưng kết cấu 28 chiều F_texture
    feature_vector = np.concatenate(
        [
            lbp_hist_in,           # 10 chiều (chỉ số 0..9)
            lbp_hist_out,          # 10 chiều (chỉ số 10..19)
            glcm_in.to_vector(),   # 4 chiều  (chỉ số 20..23)
            glcm_out.to_vector(),  # 4 chiều  (chỉ số 24..27)
        ]
    )

    return TextureFeatureResult(
        lbp_hist_in=lbp_hist_in,
        lbp_hist_out=lbp_hist_out,
        glcm_in=glcm_in,
        glcm_out=glcm_out,
        feature_vector=feature_vector,
        image_gray=image_gray,
        quantized_gray=quantized_gray,
        lbp_code_map=lbp_code_map,
        preprocessing=prep,
    )
