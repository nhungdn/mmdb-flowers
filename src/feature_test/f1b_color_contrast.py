# -*- coding: utf-8 -*-
"""
Script kiểm thử và minh họa trực quan Đặc trưng 1B:
Độ tương phản màu tâm–cánh ΔE_{in-out} trong không gian hình trụ HSV (1 chiều),
đối sánh các loài hoa đồng màu tâm–cánh (Rose, Carnation) với các loài có
độ tương phản tâm–cánh mạnh (Sunflower, Anemone, Frangipani).
"""

import sys
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.color_features import extract_color_features
from src.preprocessing import PreprocessingResult, preprocess_flower_image


def _mean_to_swatch_rgb(h_deg: float, s: float, v: float) -> np.ndarray:
    """Chuyển vector màu đại diện (H_deg, S, V) sang RGB [0, 1] để hiển thị mẫu màu."""
    return hsv_to_rgb([h_deg / 360.0, np.clip(s, 0.0, 1.0), np.clip(v, 0.0, 1.0)])


def visualize_contrast_form3_comparison(
    samples: List[Tuple[str, PreprocessingResult]],
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    Minh họa đối sánh Đặc trưng 1B (ΔE_{in-out}) giữa các loài hoa:
      - Hàng trên: Ảnh tách nền kèm ranh giới M_in / M_out và ô mẫu màu trung bình (μ_in vs μ_out).
      - Hàng dưới trái: Hình chiếu mặt phẳng cực (S cos H, S sin H) của μ_in -> μ_out.
      - Hàng dưới phải: Biểu đồ cột so sánh giá trị ΔE_{in-out} giữa các loài.
    """
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "outputs" / "figures" / "color_contrast_comparison.png"

    n = len(samples)
    results = [(name, prep, extract_color_features(prep)) for name, prep in samples]

    fig = plt.figure(figsize=(3.6 * n, 8.2))
    gs = fig.add_gridspec(2, n, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.25)
    theta = np.linspace(0, 2 * np.pi, 180)

    # Hàng 1: Ảnh bông hoa + mẫu màu đại diện μ_in và μ_out
    for idx, (name, prep, res) in enumerate(results):
        ax = fig.add_subplot(gs[0, idx])
        fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)
        r_in = 0.35 * prep.r_max
        ax.imshow(fg_rgb)
        ax.plot(
            prep.centroid[0] + r_in * np.cos(theta),
            prep.centroid[1] + r_in * np.sin(theta),
            color="#ff3333",
            linestyle="--",
            linewidth=1.5,
        )
        # Vẽ 2 ô mẫu màu nhỏ góc dưới (trái: μ_in, phải: μ_out)
        swatch_in = _mean_to_swatch_rgb(res.mean_in.h_deg, res.mean_in.s, res.mean_in.v)
        swatch_out = _mean_to_swatch_rgb(res.mean_out.h_deg, res.mean_out.s, res.mean_out.v)
        h_img, w_img = fg_rgb.shape[:2]
        rect_w, rect_h = w_img * 0.22, h_img * 0.11
        ax.add_patch(plt.Rectangle((12, h_img - rect_h - 12), rect_w, rect_h, facecolor=swatch_in, edgecolor="white", linewidth=1.3))
        ax.text(12 + rect_w / 2, h_img - rect_h - 20, r"$\mu_{in}$", color="white", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.add_patch(plt.Rectangle((w_img - rect_w - 12, h_img - rect_h - 12), rect_w, rect_h, facecolor=swatch_out, edgecolor="white", linewidth=1.3))
        ax.text(w_img - rect_w / 2 - 12, h_img - rect_h - 20, r"$\mu_{out}$", color="white", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.set_title(
            f"{name}\n$\\Delta E_{{in-out}} = {res.contrast_in_out:.3f}$",
            fontsize=10,
            fontweight="bold",
        )
        ax.axis("off")

    # Hàng 2 trái: Biểu đồ mặt phẳng sắc độ (S cos H, S sin H)
    mid = max(1, n // 2)
    ax_polar = fig.add_subplot(gs[1, :mid])
    circle_t = np.linspace(0, 2 * np.pi, 300)
    ax_polar.plot(np.cos(circle_t), np.sin(circle_t), color="gray", linestyle="--", linewidth=1.0, alpha=0.6)
    ax_polar.plot(0.5 * np.cos(circle_t), 0.5 * np.sin(circle_t), color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
    ax_polar.axhline(0, color="gray", linewidth=0.6, alpha=0.4)
    ax_polar.axvline(0, color="gray", linewidth=0.6, alpha=0.4)

    palette = plt.cm.tab10(np.linspace(0, 1, max(n, 5)))
    for idx, (name, _, res) in enumerate(results):
        short_name = name.split(" (")[0]
        c = palette[idx]
        ax_polar.scatter(res.mean_in.x, res.mean_in.y, color=c, marker="o", s=70, edgecolor="black", zorder=4)
        ax_polar.scatter(res.mean_out.x, res.mean_out.y, color=c, marker="^", s=80, edgecolor="black", zorder=4)
        ax_polar.annotate(
            "",
            xy=(res.mean_out.x, res.mean_out.y),
            xytext=(res.mean_in.x, res.mean_in.y),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.8),
        )
        ax_polar.text(
            res.mean_out.x + 0.04,
            res.mean_out.y + 0.04,
            short_name,
            fontsize=8.5,
            fontweight="bold",
            color=c,
        )
    ax_polar.set_xlim(-1.15, 1.15)
    ax_polar.set_ylim(-1.15, 1.15)
    ax_polar.set_aspect("equal")
    ax_polar.set_xlabel(r"$S \cos(H)$", fontsize=9.5, fontweight="bold")
    ax_polar.set_ylabel(r"$S \sin(H)$", fontsize=9.5, fontweight="bold")
    ax_polar.set_title(
        r"Chromatic Shift $\mu_{in} (\circ) \rightarrow \mu_{out} (\triangle)$ in HSV Cylinder",
        fontsize=10,
        fontweight="bold",
    )

    # Hàng 2 phải: Biểu đồ cột so sánh ΔE_{in-out}
    ax_bar = fig.add_subplot(gs[1, mid:])
    labels = [name.split(" (")[0] for name, _, _ in results]
    vals = [res.contrast_in_out for _, _, res in results]
    x = np.arange(n)
    bars = ax_bar.bar(x, vals, width=0.52, color=[palette[i] for i in range(n)], edgecolor="black", alpha=0.88)
    for bar, v in zip(bars, vals):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.025,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax_bar.set_ylabel(r"$\Delta E_{in-out}$ (Cylindrical HSV Distance)", fontsize=9.5, fontweight="bold")
    ax_bar.set_ylim(0, max(1.2, max(vals) * 1.22))
    ax_bar.set_title(
        r"Feature 1B: Center-Petal Color Contrast ($\Delta E_{in-out}$)",
        fontsize=10,
        fontweight="bold",
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.45)

    plt.suptitle(
        r"Comparison of Center-Petal Color Contrast ($\Delta E_{in-out}$) Across Flower Species",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Color Contrast comparison image to: {save_path}")


if __name__ == "__main__":
    dataset_dir = PROJECT_ROOT / "dataset"
    out_dir = Path(__file__).resolve().parent / "outputs" / "figures"

    samples = [
        ("Rose", preprocess_flower_image(dataset_dir / "Hoa hồng" / "hoa_hong_001.jpg")),
        ("Carnation", preprocess_flower_image(dataset_dir / "hoa_cam_chuong" / "hoa_cam_chuong_001.jpg")),
        ("Frangipani", preprocess_flower_image(dataset_dir / "hoa_su" / "hoa_su_001.jpg")),
        ("Sunflower", preprocess_flower_image(dataset_dir / "hoa_huong_duong" / "hoa_huong_duong_001.jpg")),
        ("Anemone", preprocess_flower_image(dataset_dir / "Hoa hải quỳ" / "hoa_hai_quy_001.jpg")),
    ]
    visualize_contrast_form3_comparison(
        samples=samples,
        save_path=out_dir / "color_contrast_comparison.png",
    )
