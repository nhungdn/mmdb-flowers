# -*- coding: utf-8 -*-
"""
Script kiểm thử và minh họa trực quan Đặc trưng 3A:
Ba chỉ số hình thái học cơ bản (Circularity C, Solidity S_shape, Eccentricity e - 3 chiều)
đồng bộ bố cục với f1a_hsv_hist.py, f2a_lpb.py và f2b_glcm.py (Form 1 & Form 3).
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import PreprocessingResult, preprocess_flower_image
from src.shape_features import extract_shape_features


def _ellipse_points(
    centroid: Tuple[float, float],
    semi_major: float,
    semi_minor: float,
    orientation_rad: float,
    n_pts: int = 240,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sinh tọa độ đường elip tương đương (x, y) để vẽ đè lên ảnh."""
    t = np.linspace(0.0, 2.0 * np.pi, n_pts)
    cos_p = np.cos(orientation_rad)
    sin_p = np.sin(orientation_rad)
    x_local = semi_major * np.cos(t)
    y_local = semi_minor * np.sin(t)
    x = centroid[0] + x_local * cos_p - y_local * sin_p
    y = centroid[1] + x_local * sin_p + y_local * cos_p
    return x, y


def _plot_ellipse_axes(
    ax: plt.Axes,
    centroid: Tuple[float, float],
    semi_major: float,
    semi_minor: float,
    orientation_rad: float,
) -> None:
    """Vẽ trục lớn (a) và trục nhỏ (b) của elip tương đương."""
    xc, yc = centroid
    cos_p = np.cos(orientation_rad)
    sin_p = np.sin(orientation_rad)

    ax.plot(
        [xc - semi_major * cos_p, xc + semi_major * cos_p],
        [yc - semi_major * sin_p, yc + semi_major * sin_p],
        color="#ff4757",
        linewidth=1.7,
        label=f"Major axis $2a$",
    )
    ax.plot(
        [xc + semi_minor * sin_p, xc - semi_minor * sin_p],
        [yc - semi_minor * cos_p, yc + semi_minor * cos_p],
        color="#1e90ff",
        linewidth=1.7,
        label=f"Minor axis $2b$",
    )


def visualize_shape3a_form1_pipeline(
    prep: PreprocessingResult,
    flower_name: str = "Balloon Flower",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    FORM 1: Minh họa quy trình trích xuất Đặc trưng 3A (Morphological Shape Descriptors)
    trên 1 ảnh mẫu. Gồm 4 khung hình:
      (a) Mặt nạ nhị phân M(x,y) & đường bao ngoài C (minh họa diện tích A, chu vi P, Circularity C).
      (b) Bao lồi (Convex Hull) & phần khuyết bao lồi A_convex - A (minh họa Solidity S_shape).
      (c) Elip tương đương cùng mô-men bậc hai (trục a, b và độ lệch tâm Eccentricity e).
      (d) Biểu đồ cột 3 chỉ số hình thái học (C, S_shape, e).
    """
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "outputs" / "figures" / "shape_3a_form1_pipeline.png"

    res = extract_shape_features(prep)
    m = res.morphological
    xc, yc = prep.centroid

    fig, axes = plt.subplots(1, 4, figsize=(19.2, 4.4))

    # (a) Đường bao ngoài C trên mặt nạ nhị phân
    mask_rgb = np.zeros_like(prep.image_rgb)
    mask_rgb[prep.mask] = [230, 235, 240]
    axes[0].imshow(mask_rgb)
    contour_closed = np.vstack([m.contour, m.contour[0]])
    axes[0].plot(contour_closed[:, 0], contour_closed[:, 1], color="#00b894", linewidth=2.0)
    axes[0].plot(xc, yc, "ro", markersize=5)
    axes[0].set_title(
        f"(a) Outer Contour $C$ & Circularity\n"
        f"{flower_name}: $A={int(m.area):,}$, $P={m.perimeter:.1f}$, $C={m.circularity:.3f}$",
        fontsize=9.6,
        fontweight="bold",
    )
    axes[0].axis("off")

    # (b) Bao lồi & phần khuyết bao lồi (khe xẻ chữ V giữa cánh hoa)
    hull_vis = np.zeros_like(prep.image_rgb)
    deficiency = m.convex_hull_mask & (~prep.mask)
    hull_vis[deficiency] = [231, 76, 60]     # Đỏ san hô: phần khuyết bao lồi
    hull_vis[prep.mask] = [235, 240, 245]    # Trắng xám: vùng bông hoa
    axes[1].imshow(hull_vis)
    hull_closed = np.vstack([m.convex_hull, m.convex_hull[0]])
    axes[1].plot(hull_closed[:, 0], hull_closed[:, 1], color="#f1c40f", linewidth=2.0, linestyle="--")
    axes[1].set_title(
        f"(b) Convex Hull & Deficiency ($A_{{conv}}-A$)\n"
        f"$A_{{conv}}={int(m.convex_area):,}$, Solidity $S_{{shape}}={m.solidity:.3f}$",
        fontsize=9.6,
        fontweight="bold",
    )
    axes[1].axis("off")

    # (c) Elip tương đương & trục chính (a, b)
    fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)
    axes[2].imshow(fg_rgb)
    ex, ey = _ellipse_points(prep.centroid, m.semi_major_axis, m.semi_minor_axis, m.orientation_rad)
    axes[2].plot(ex, ey, color="#ffdd59", linewidth=2.0, linestyle="--")
    _plot_ellipse_axes(axes[2], prep.centroid, m.semi_major_axis, m.semi_minor_axis, m.orientation_rad)
    axes[2].plot(xc, yc, "wo", markersize=5)
    axes[2].set_xlim(0, prep.image_rgb.shape[1])
    axes[2].set_ylim(prep.image_rgb.shape[0], 0)
    axes[2].set_title(
        f"(c) Equivalent Ellipse & Eccentricity\n"
        f"$a={m.semi_major_axis:.1f}$, $b={m.semi_minor_axis:.1f}$, $e={m.eccentricity:.3f}$",
        fontsize=9.6,
        fontweight="bold",
    )
    axes[2].legend(fontsize=7.8, loc="lower right", framealpha=0.85)
    axes[2].axis("off")

    # (d) Biểu đồ cột 3 chỉ số hình thái học
    labels = ["Circularity\n($C$)", "Solidity\n($S_{shape}$)", "Eccentricity\n($e$)"]
    vals = [m.circularity, m.solidity, m.eccentricity]
    colors = ["#00b894", "#e67e22", "#3498db"]
    x = np.arange(3)
    bars = axes[3].bar(x, vals, width=0.52, color=colors, edgecolor="black", alpha=0.88)
    for bar, v in zip(bars, vals):
        axes[3].text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.025,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, fontsize=9, fontweight="bold")
    axes[3].set_ylabel("Normalized Score [0, 1]", fontsize=9, fontweight="bold")
    axes[3].set_ylim(0, 1.12)
    axes[3].set_title(
        "(d) Feature 3A Vector (3D)\nMorphological Shape Descriptors",
        fontsize=9.6,
        fontweight="bold",
    )
    axes[3].grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Shape 3A Form 1 image to: {save_path}")


def visualize_shape3a_form3_discrimination(
    samples: List[Tuple[str, PreprocessingResult]],
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    FORM 3: Đối sánh Đặc trưng 3A (Circularity C, Solidity S_shape, Eccentricity e)
    giữa các loài hoa đại diện cho các dạng hình thái tương phản.
    Mỗi loài (1 hàng) gồm 4 cột:
      - Cột 1: Ảnh tiền cảnh & đường bao ngoài C (Circularity).
      - Cột 2: Bao lồi & phần khuyết bao lồi màu đỏ (Solidity).
      - Cột 3: Elip tương đương & trục chính (Eccentricity).
      - Cột 4: Biểu đồ cột 3 chỉ số (C, S_shape, e).
    """
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "outputs" / "figures" / "shape_3a_form3_discrimination.png"

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(17.0, 3.4 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    bar_colors = ["#00b894", "#e67e22", "#3498db"]
    bar_labels = ["Circularity\n($C$)", "Solidity\n($S_{shape}$)", "Eccentricity\n($e$)"]

    for row_idx, (name, prep) in enumerate(samples):
        res = extract_shape_features(prep)
        m = res.morphological
        fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)

        # Cột 1: Ảnh tiền cảnh + đường bao ngoài
        axes[row_idx, 0].imshow(fg_rgb)
        contour_closed = np.vstack([m.contour, m.contour[0]])
        axes[row_idx, 0].plot(contour_closed[:, 0], contour_closed[:, 1], color="#00e676", linewidth=1.6)
        axes[row_idx, 0].set_title(f"{name}\n($C = {m.circularity:.3f}$)", fontsize=9.8, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # Cột 2: Bao lồi & phần khuyết
        hull_vis = np.zeros_like(prep.image_rgb)
        deficiency = m.convex_hull_mask & (~prep.mask)
        hull_vis[deficiency] = [231, 76, 60]
        hull_vis[prep.mask] = [235, 240, 245]
        axes[row_idx, 1].imshow(hull_vis)
        hull_closed = np.vstack([m.convex_hull, m.convex_hull[0]])
        axes[row_idx, 1].plot(hull_closed[:, 0], hull_closed[:, 1], color="#f1c40f", linewidth=1.6, linestyle="--")
        axes[row_idx, 1].set_title(
            f"Convex Hull & Clefts\n($S_{{shape}} = {m.solidity:.3f}$)",
            fontsize=9.5,
        )
        axes[row_idx, 1].axis("off")

        # Cột 3: Elip tương đương
        axes[row_idx, 2].imshow(fg_rgb)
        ex, ey = _ellipse_points(prep.centroid, m.semi_major_axis, m.semi_minor_axis, m.orientation_rad)
        axes[row_idx, 2].plot(ex, ey, color="#ffdd59", linewidth=1.8, linestyle="--")
        _plot_ellipse_axes(axes[row_idx, 2], prep.centroid, m.semi_major_axis, m.semi_minor_axis, m.orientation_rad)
        axes[row_idx, 2].set_xlim(0, prep.image_rgb.shape[1])
        axes[row_idx, 2].set_ylim(prep.image_rgb.shape[0], 0)
        axes[row_idx, 2].set_title(
            f"Equivalent Ellipse\n($e = {m.eccentricity:.3f}$, $b/a = {m.semi_minor_axis / max(m.semi_major_axis, 1e-9):.2f}$)",
            fontsize=9.5,
        )
        axes[row_idx, 2].axis("off")

        # Cột 4: Biểu đồ 3 chỉ số
        vals = [m.circularity, m.solidity, m.eccentricity]
        x = np.arange(3)
        bars = axes[row_idx, 3].bar(x, vals, width=0.52, color=bar_colors, edgecolor="black", alpha=0.88)
        for bar, v in zip(bars, vals):
            axes[row_idx, 3].text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.025,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        axes[row_idx, 3].set_xticks(x)
        axes[row_idx, 3].set_xticklabels(bar_labels, fontsize=8.5, fontweight="bold")
        axes[row_idx, 3].set_ylim(0, 1.12)
        axes[row_idx, 3].set_title(f"Feature 3A - {name.split(' (')[0]}", fontsize=9.5)
        axes[row_idx, 3].grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle(
        "Comparison of Morphological Shape Descriptors (Circularity, Solidity, Eccentricity) Among Flower Species",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Shape 3A Form 3 image to: {save_path}")


if __name__ == "__main__":
    dataset_dir = PROJECT_ROOT / "dataset"
    out_dir = Path(__file__).resolve().parent / "outputs" / "figures"

    prep_morning = preprocess_flower_image(dataset_dir / "Hoa bìm bìm" / "hoa_bim_bim_001.jpg")
    prep_balloon = preprocess_flower_image(dataset_dir / "Hoa cát cánh" / "hoa_cat_canh_001.jpg")
    prep_orchid = preprocess_flower_image(dataset_dir / "Hoa lan hài mốc hồng" / "hoa_lan_hai_moc_hong_001.jpg")
    prep_coltsfoot = preprocess_flower_image(dataset_dir / "Khoản đông hoa" / "khoan_dong_hoa_001.jpg")

    visualize_shape3a_form1_pipeline(
        prep=prep_balloon,
        flower_name="Balloon Flower",
        save_path=out_dir / "shape_3a_form1_pipeline.png",
    )

    samples = [
        ("Morning Glory (Fused circular funnel)", prep_morning),
        ("Balloon Flower (5-pointed star)", prep_balloon),
        ("Lady's Slipper Orchid (Bilateral pouch)", prep_orchid),
        ("Coltsfoot (Needle-like ray petals)", prep_coltsfoot),
    ]
    visualize_shape3a_form3_discrimination(
        samples=samples,
        save_path=out_dir / "shape_3a_form3_discrimination.png",
    )
