# -*- coding: utf-8 -*-
"""
Script kiểm thử và minh họa trực quan Đặc trưng 1A:
Histogram màu HSV phân vùng đồng tâm (Center-Petal Partitioning - 40 chiều)
đồng bộ hoàn toàn về bố cục với f2a_lpb.py và f2b_glcm.py (Form 1 & Form 3).
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, hsv_to_rgb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.color_features import (
    HUE_BIN_LABELS,
    SAT_BIN_LABELS,
    VAL_BIN_LABELS,
    extract_color_features,
)
from src.preprocessing import PreprocessingResult, preprocess_flower_image


def _build_hue_bin_colormap() -> ListedColormap:
    """Tạo bảng màu 12 sắc độ đại diện đúng tâm từng bin H (0°, 30°, ..., 330°)."""
    colors = []
    for k in range(12):
        h_center = (k * 30.0) / 360.0
        colors.append(hsv_to_rgb([h_center, 0.88, 0.95]))
    return ListedColormap(colors)


HUE_12_CMAP = _build_hue_bin_colormap()
HUE_12_COLORS = [HUE_12_CMAP(k) for k in range(12)]


def visualize_hsv_form1_pipeline(
    prep: PreprocessingResult,
    flower_name: str = "Anemone",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    FORM 1: Minh họa quy trình trích xuất đặc trưng 1A (Regional HSV Color Histogram)
    trên 1 ảnh mẫu. Gồm 4 khung hình:
      (a) Ảnh RGB tách nền kèm đường ranh giới phân vùng đồng tâm M_in / M_out.
      (b) Bản đồ lượng tử hóa 12 cung sắc độ H (dịch pha -15°, pixel vô sắc hiển thị màu xám).
      (c) Histogram 12 bin kênh H so sánh vùng tâm M_in và vùng cánh M_out.
      (d) Histogram 4 bin kênh S và 4 bin kênh V so sánh vùng tâm M_in và vùng cánh M_out.
    """
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "outputs" / "figures" / "hsv_form1_pipeline.png"

    res = extract_color_features(prep)
    theta = np.linspace(0, 2 * np.pi, 200)
    r_in = 0.35 * prep.r_max

    fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)

    # Tạo ảnh minh họa bản đồ H lượng tử hóa (pixel vô sắc trong bông hoa tô xám trung tính)
    h_map_rgb = np.zeros((*prep.mask.shape, 3), dtype=np.float64)
    achrom_fg = prep.mask & (~res.chromatic_mask)
    h_map_rgb[achrom_fg] = np.array([0.55, 0.55, 0.55])
    chrom_fg = prep.mask & res.chromatic_mask
    if np.any(chrom_fg):
        bins_fg = res.h_bin_map[chrom_fg]
        lut_rgb = np.array([HUE_12_COLORS[k][:3] for k in range(12)])
        h_map_rgb[chrom_fg] = lut_rgb[bins_fg]

    fig, axes = plt.subplots(1, 4, figsize=(19.5, 4.4))

    # (a) Ảnh tiền cảnh & ranh giới đồng tâm
    axes[0].imshow(fg_rgb)
    axes[0].plot(
        prep.centroid[0] + r_in * np.cos(theta),
        prep.centroid[1] + r_in * np.sin(theta),
        color="#ff3333",
        linestyle="--",
        linewidth=1.7,
    )
    axes[0].plot(prep.centroid[0], prep.centroid[1], "wo", markersize=5)
    axes[0].set_title(
        f"(a) Foreground & Concentric Regions\n{flower_name} ($R_{{\\max}}={prep.r_max:.1f}$ px)",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].axis("off")

    # (b) Bản đồ lượng tử hóa H (12 bin + vô sắc)
    axes[1].imshow(h_map_rgb)
    axes[1].plot(
        prep.centroid[0] + r_in * np.cos(theta),
        prep.centroid[1] + r_in * np.sin(theta),
        color="white",
        linestyle="--",
        linewidth=1.3,
    )
    axes[1].set_title(
        f"(b) Quantized Hue Map (12 Bins, $-15^\\circ$ shift)\n"
        f"Chromatic: $M_{{in}}$={res.hist_in.chromatic_ratio:.1%}, $M_{{out}}$={res.hist_out.chromatic_ratio:.1%}",
        fontsize=9.8,
        fontweight="bold",
    )
    axes[1].axis("off")

    # (c) Histogram 12 bin kênh H (M_in vs M_out)
    h_idx = np.arange(12)
    w_bar = 0.38
    axes[2].bar(
        h_idx - w_bar / 2,
        res.hist_in.h_hist,
        w_bar,
        label="Center ($M_{in}$)",
        color="#e74c3c",
        edgecolor="black",
        alpha=0.88,
    )
    axes[2].bar(
        h_idx + w_bar / 2,
        res.hist_out.h_hist,
        w_bar,
        label="Petals ($M_{out}$)",
        color="#2ecc71",
        edgecolor="black",
        alpha=0.88,
    )
    axes[2].set_xticks(h_idx)
    axes[2].set_xticklabels([f"H{k}" for k in range(12)], fontsize=8, fontweight="bold")
    axes[2].set_xlabel("Hue Bin (0: Red ... 11: Rose)", fontsize=9, fontweight="bold")
    axes[2].set_ylabel("Area Proportion", fontsize=9, fontweight="bold")
    axes[2].set_title(
        "(c) Regional Hue Histogram (12 bins)\n(Achromatic $S<0.1$ or $V<0.1$ excluded)",
        fontsize=9.8,
        fontweight="bold",
    )
    max_h = max(0.35, float(np.max([res.hist_in.h_hist, res.hist_out.h_hist])) * 1.2)
    axes[2].set_ylim(0, min(1.05, max_h))
    axes[2].grid(axis="y", linestyle="--", alpha=0.45)
    axes[2].legend(fontsize=8, loc="upper right")

    # (d) Histogram 4S + 4V (M_in vs M_out)
    sv_labels = [f"S{i}" for i in range(4)] + [f"V{i}" for i in range(4)]
    sv_in = np.concatenate([res.hist_in.s_hist, res.hist_in.v_hist])
    sv_out = np.concatenate([res.hist_out.s_hist, res.hist_out.v_hist])
    sv_idx = np.arange(8)
    axes[3].bar(
        sv_idx - w_bar / 2,
        sv_in,
        w_bar,
        label="Center ($M_{in}$)",
        color="#e74c3c",
        edgecolor="black",
        alpha=0.88,
    )
    axes[3].bar(
        sv_idx + w_bar / 2,
        sv_out,
        w_bar,
        label="Petals ($M_{out}$)",
        color="#2ecc71",
        edgecolor="black",
        alpha=0.88,
    )
    axes[3].axvline(3.5, color="gray", linestyle=":", linewidth=1.2)
    axes[3].set_xticks(sv_idx)
    axes[3].set_xticklabels(sv_labels, fontsize=8.5, fontweight="bold")
    axes[3].set_xlabel("Saturation (S0..S3) & Value (V0..V3)", fontsize=9, fontweight="bold")
    axes[3].set_ylabel("Area Proportion", fontsize=9, fontweight="bold")
    axes[3].set_title(
        "(d) Regional S & V Histograms (4 + 4 bins)\nTotal Feature 1A = 20D $M_{in}$ + 20D $M_{out}$",
        fontsize=9.8,
        fontweight="bold",
    )
    axes[3].set_ylim(0, 1.05)
    axes[3].grid(axis="y", linestyle="--", alpha=0.45)
    axes[3].legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported HSV Form 1 image to: {save_path}")


def visualize_hsv_form3_discrimination(
    samples: List[Tuple[str, PreprocessingResult]],
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    FORM 3: Đối sánh phân bố Histogram HSV (12H + 4S + 4V) trên vùng tâm và cánh
    giữa các loài hoa đại diện. Mỗi loài (1 hàng) gồm 4 cột:
      - Cột 1: Ảnh tách nền kèm ranh giới đồng tâm M_in / M_out.
      - Cột 2: Histogram 12 bin Hue (M_out vs M_in).
      - Cột 3: Histogram 4 bin Saturation (M_out vs M_in).
      - Cột 4: Histogram 4 bin Value (M_out vs M_in).
    """
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "outputs" / "figures" / "hsv_form3_discrimination.png"

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(17.5, 3.4 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    theta = np.linspace(0, 2 * np.pi, 180)
    w_bar = 0.38

    for row_idx, (name, prep) in enumerate(samples):
        res = extract_color_features(prep)
        fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)
        r_in = 0.35 * prep.r_max

        # Cột 1: Ảnh tách nền
        axes[row_idx, 0].imshow(fg_rgb)
        axes[row_idx, 0].plot(
            prep.centroid[0] + r_in * np.cos(theta),
            prep.centroid[1] + r_in * np.sin(theta),
            color="#ff3333",
            linestyle="--",
            linewidth=1.5,
        )
        axes[row_idx, 0].set_title(f"{name}\n($\\Delta E_{{in-out}} = {res.contrast_in_out:.3f}$)", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # Cột 2: Histogram 12 bin Hue
        h_idx = np.arange(12)
        axes[row_idx, 1].bar(h_idx - w_bar / 2, res.hist_out.h_hist, w_bar, label="Petals ($M_{out}$)", color="#2ecc71", edgecolor="black", alpha=0.88)
        axes[row_idx, 1].bar(h_idx + w_bar / 2, res.hist_in.h_hist, w_bar, label="Center ($M_{in}$)", color="#e74c3c", edgecolor="black", alpha=0.88)
        axes[row_idx, 1].set_xticks(h_idx)
        axes[row_idx, 1].set_xticklabels([f"H{k}" for k in range(12)], fontsize=7.5)
        axes[row_idx, 1].set_ylim(0, 1.05)
        axes[row_idx, 1].set_title(f"Hue (12 bins) - {name.split(' (')[0]}", fontsize=9)
        axes[row_idx, 1].grid(axis="y", linestyle="--", alpha=0.4)
        axes[row_idx, 1].legend(fontsize=7.5, loc="upper right")

        # Cột 3: Histogram 4 bin Saturation
        s_idx = np.arange(4)
        axes[row_idx, 2].bar(s_idx - w_bar / 2, res.hist_out.s_hist, w_bar, label="Petals ($M_{out}$)", color="#2ecc71", edgecolor="black", alpha=0.88)
        axes[row_idx, 2].bar(s_idx + w_bar / 2, res.hist_in.s_hist, w_bar, label="Center ($M_{in}$)", color="#e74c3c", edgecolor="black", alpha=0.88)
        axes[row_idx, 2].set_xticks(s_idx)
        axes[row_idx, 2].set_xticklabels(SAT_BIN_LABELS, fontsize=7.8)
        axes[row_idx, 2].set_ylim(0, 1.05)
        axes[row_idx, 2].set_title(f"Saturation (4 bins) - {name.split(' (')[0]}", fontsize=9)
        axes[row_idx, 2].grid(axis="y", linestyle="--", alpha=0.4)
        axes[row_idx, 2].legend(fontsize=7.5, loc="upper right")

        # Cột 4: Histogram 4 bin Value
        v_idx = np.arange(4)
        axes[row_idx, 3].bar(v_idx - w_bar / 2, res.hist_out.v_hist, w_bar, label="Petals ($M_{out}$)", color="#2ecc71", edgecolor="black", alpha=0.88)
        axes[row_idx, 3].bar(v_idx + w_bar / 2, res.hist_in.v_hist, w_bar, label="Center ($M_{in}$)", color="#e74c3c", edgecolor="black", alpha=0.88)
        axes[row_idx, 3].set_xticks(v_idx)
        axes[row_idx, 3].set_xticklabels(VAL_BIN_LABELS, fontsize=7.8)
        axes[row_idx, 3].set_ylim(0, 1.05)
        axes[row_idx, 3].set_title(f"Value (4 bins) - {name.split(' (')[0]}", fontsize=9)
        axes[row_idx, 3].grid(axis="y", linestyle="--", alpha=0.4)
        axes[row_idx, 3].legend(fontsize=7.5, loc="upper right")

    plt.suptitle(
        "Comparison of Regional HSV Color Histogram (12H + 4S + 4V) Among Flower Species",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported HSV Form 3 image to: {save_path}")


if __name__ == "__main__":
    dataset_dir = PROJECT_ROOT / "dataset"
    out_dir = Path(__file__).resolve().parent / "outputs" / "figures"

    prep_sunflower = preprocess_flower_image(dataset_dir / "Hoa hướng dương" / "hoa_huong_duong_001.jpg")
    prep_anemone = preprocess_flower_image(dataset_dir / "Hoa hải quỳ" / "hoa_hai_quy_001.jpg")
    prep_rose = preprocess_flower_image(dataset_dir / "Hoa hồng" / "hoa_hong_001.jpg")
    prep_frangipani = preprocess_flower_image(dataset_dir / "Hoa sứ" / "hoa_su_001.jpg")

    visualize_hsv_form1_pipeline(
        prep=prep_anemone,
        flower_name="Anemone",
        save_path=out_dir / "hsv_form1_pipeline.png",
    )

    samples = [
        ("Sunflower (Yellow petals, dark disc)", prep_sunflower),
        ("Anemone (Vivid petals, black center)", prep_anemone),
        ("Rose (Concolorous red center & petals)", prep_rose),
        ("Frangipani (White petals, yellow throat)", prep_frangipani),
    ]
    visualize_hsv_form3_discrimination(
        samples=samples,
        save_path=out_dir / "hsv_form3_discrimination.png",
    )
