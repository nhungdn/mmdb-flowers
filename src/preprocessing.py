# -*- coding: utf-8 -*-
"""
Module tiền xử lý ảnh chung (Bước 2.2 - General Preprocessing).
Thực hiện:
1. Đọc ảnh hỗ trợ đường dẫn tiếng Việt (Unicode) và chuyển sang không gian màu RGB.
2. Tách nền tạo mặt nạ nhị phân bông hoa M(x,y) với ngưỡng nền đen tau = 10,
   kết hợp phép đóng hình thái học (Morphological Closing) và lấp lỗ (Hole Filling).
3. Tính trọng tâm bông hoa (x_c, y_c) và bán kính cực đại R_max.
4. Phân hoạch bông hoa thành 2 vùng đồng tâm:
   - Vùng nhụy/tâm hoa M_in: r(x,y) <= 0.35 * R_max
   - Vùng tràng cánh hoa M_out: 0.35 * R_max < r(x,y) <= R_max
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes


@dataclass
class PreprocessingResult:
    """Kết quả trung gian và đầu ra của bước tiền xử lý ảnh bông hoa."""
    image_rgb: np.ndarray          # Ảnh RGB gốc (H, W, 3), uint8
    mask: np.ndarray               # Mặt nạ nhị phân toàn bộ bông hoa M(x,y) ∈ {0, 1}, bool
    mask_in: np.ndarray            # Mặt nạ vùng tâm/nhụy hoa M_in(x,y), bool
    mask_out: np.ndarray           # Mặt nạ vùng cánh hoa M_out(x,y), bool
    area: int                      # Tổng số pixel thuộc bông hoa A
    centroid: Tuple[float, float]  # Trọng tâm (x_c, y_c)
    r_max: float                   # Bán kính cực đại R_max (pixel)
    radial_dist: np.ndarray        # Bản đồ khoảng cách Euclid r(x,y) từ trọng tâm


def load_image_rgb(image_path: Union[str, Path]) -> np.ndarray:
    """
    Đọc ảnh từ đường dẫn (hỗ trợ tên thư mục/file tiếng Việt có dấu trên Windows)
    và chuyển về hệ màu RGB chuẩn 8-bit.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {path}")

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Không thể giải mã file ảnh: {path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def generate_flower_mask(
    image_rgb: np.ndarray,
    threshold_tau: int = 10,
    closing_kernel_size: int = 5,
    keep_largest_component: bool = True,
) -> np.ndarray:
    """
    Tạo mặt nạ tiền cảnh bông hoa M(x,y) theo Mục 2.2.1:
    - Ngưỡng cường độ kênh cực đại: max(R, G, B) > tau (tau = 10)
    - Phép đóng hình thái học (Morphological Closing) để nối liền biên cánh hoa
    - Lấp lỗ hình thái học (Morphological Hole Filling) để giữ trọn vùng nhụy tối màu
    """
    # 1. Phân ngưỡng theo giá trị lớn nhất của 3 kênh R, G, B
    max_channel = np.max(image_rgb, axis=2)
    initial_mask = (max_channel > threshold_tau).astype(np.uint8)

    # 2. Phép đóng hình thái học (Morphological Closing)
    if closing_kernel_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (closing_kernel_size, closing_kernel_size)
        )
        closed_mask = cv2.morphologyEx(initial_mask, cv2.MORPH_CLOSE, kernel)
    else:
        closed_mask = initial_mask

    # 3. Giữ lại thành phần liên thông lớn nhất (loại bỏ nhiễu rời rạc ngoài nền nếu có)
    if keep_largest_component:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            closed_mask, connectivity=8
        )
        if num_labels > 1:
            # Nhãn 0 là nền đen; tìm nhãn >= 1 có diện tích lớn nhất
            largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            closed_mask = (labels == largest_label).astype(np.uint8)

    # 4. Lấp lỗ hình thái học (Region / Hole Filling) bảo toàn vùng nhụy đen bên trong
    filled_mask = binary_fill_holes(closed_mask > 0)
    return filled_mask.astype(bool)


def preprocess_flower_image(
    image_input: Union[str, Path, np.ndarray],
    threshold_tau: int = 10,
    inner_radius_ratio: float = 0.35,
    closing_kernel_size: int = 5,
) -> PreprocessingResult:
    """
    Thực hiện toàn bộ quy trình tiền xử lý Mục 2.2:
    - Tạo mặt nạ M(x,y)
    - Xác định diện tích A, trọng tâm (x_c, y_c), bán kính cực đại R_max
    - Phân hoạch thành 2 vùng đồng tâm M_in (r <= 0.35 * R_max) và M_out (0.35 * R_max < r <= R_max)
    """
    if isinstance(image_input, (str, Path)):
        image_rgb = load_image_rgb(image_input)
    elif isinstance(image_input, np.ndarray):
        image_rgb = image_input
    else:
        raise TypeError("image_input phải là đường dẫn file hoặc mảng numpy RGB.")

    mask = generate_flower_mask(
        image_rgb,
        threshold_tau=threshold_tau,
        closing_kernel_size=closing_kernel_size,
    )

    area = int(np.count_nonzero(mask))
    if area == 0:
        raise ValueError("Mặt nạ bông hoa rỗng (không có pixel nào vượt ngưỡng nền đen).")

    # Tọa độ lưới pixel (x là cột, y là hàng)
    height, width = mask.shape
    y_indices, x_indices = np.nonzero(mask)

    # Trọng tâm (x_c, y_c) theo công thức Mục 2.2.2
    x_c = float(np.mean(x_indices))
    y_c = float(np.mean(y_indices))

    # Khoảng cách Euclid r(x,y) từ mỗi pixel tới trọng tâm (x_c, y_c)
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    radial_dist = np.sqrt((xx - x_c) ** 2 + (yy - y_c) ** 2)

    # Bán kính cực đại R_max trên tập pixel thuộc bông hoa M(x,y) = 1
    r_max = float(np.max(radial_dist[mask]))
    if r_max <= 0:
        r_max = 1.0

    # Phân hoạch 2 vùng đồng tâm M_in và M_out (Mục 2.2.3)
    r_threshold = inner_radius_ratio * r_max
    mask_in = mask & (radial_dist <= r_threshold)
    mask_out = mask & (radial_dist > r_threshold)

    # Trường hợp hiếm gặp nếu một trong hai vùng rỗng thì fallback về mask chung
    if not np.any(mask_in):
        mask_in = mask
    if not np.any(mask_out):
        mask_out = mask

    return PreprocessingResult(
        image_rgb=image_rgb,
        mask=mask,
        mask_in=mask_in,
        mask_out=mask_out,
        area=area,
        centroid=(x_c, y_c),
        r_max=r_max,
        radial_dist=radial_dist,
    )
