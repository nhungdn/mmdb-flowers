# -*- coding: utf-8 -*-
"""
Script kiểm thử và minh họa trực quan Đặc trưng 3B:
Chữ ký khoảng cách bán kính, số đỉnh cánh hoa & 8 hệ số biên độ Fourier
(Radial Distance Signature & Fourier Descriptors - 10 chiều)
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


def visualize_shape3b_form1_pipeline(
    prep: PreprocessingResult,
    flower_name: str = "Balloon Flower",
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    FORM 1: Minh họa quy trình trích xuất Đặc trưng 3B (Radial Signature & Fourier Descriptors)
    trên 1 ảnh mẫu. Gồm 4 khung hình:
      (a) Bắn tia bán kính từ trọng tâm (x_c, y_c) ra biên ngoài theo K = 360 hướng & các đỉnh cánh hoa.
      (b) Tín hiệu chữ ký khoảng cách bán kính chuẩn hóa d(θ_k) gốc, đường làm mịn & các đỉnh N_peaks.
      (c) Biểu diễn cực (polar) của chữ ký d(θ_k) đối chiếu các cực đại cục bộ.
      (d) 8 hệ số biên độ DFT đầu tiên |F_1|..|F_8| làm nổi bật bậc đối xứng xoay chủ đạo.
    """
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "outputs" / "figures" / "shape_3b_form1_pipeline.png"

    res = extract_shape_features(prep)
    rf = res.radial_fourier
    xc, yc = prep.centroid
    angles_deg = np.rad2deg(rf.angles_rad)

    fig = plt.figure(figsize=(19.5, 4.4))
    ax0 = fig.add_subplot(1, 4, 1)
    ax1 = fig.add_subplot(1, 4, 2)
    ax2 = fig.add_subplot(1, 4, 3, projection="polar")
    ax3 = fig.add_subplot(1, 4, 4)

    # (a) Bắn tia bán kính (hiển thị 36 tia cách đều 10° cho rõ ràng + đánh dấu các đỉnh cánh hoa)
    fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)
    ax0.imshow(fg_rgb)
    for k in range(0, len(rf.ray_endpoints), 10):
        ex, ey = rf.ray_endpoints[k]
        ax0.plot([xc, ex], [yc, ey], color="#00d8d6", linewidth=0.7, alpha=0.65)
    for pk in rf.peak_indices:
        px, py = rf.ray_endpoints[pk]
        ax0.plot([xc, px], [yc, py], color="#ffdd59", linewidth=1.6, alpha=0.95)
        ax0.plot(px, py, "ro", markersize=6, markeredgecolor="white", markeredgewidth=1.0)
    ax0.plot(xc, yc, "wo", markersize=5)
    ax0.set_title(
        f"(a) Radial Ray Casting ($K=360$)\n"
        f"{flower_name}: $N_{{peaks}}={rf.petal_peaks}$, $R_{{max}}={prep.r_max:.1f}$ px",
        fontsize=9.6,
        fontweight="bold",
    )
    ax0.axis("off")

    # (b) Tín hiệu chữ ký bán kính 1D d(θ_k) & phát hiện đỉnh
    mean_d = float(np.mean(rf.radial_signature))
    ax1.plot(angles_deg, rf.radial_signature, color="#7f8c8d", linewidth=1.0, alpha=0.65, label="Raw $d(\\theta_k)$")
    ax1.plot(angles_deg, rf.smoothed_signature, color="#2980b9", linewidth=1.9, label="Smoothed $d(\\theta_k)$")
    ax1.fill_between(
        angles_deg,
        mean_d - rf.radial_std,
        mean_d + rf.radial_std,
        color="#f39c12",
        alpha=0.16,
        label=f"$\\bar{{d}} \\pm \\sigma_d$ ($\\sigma_d={rf.radial_std:.3f}$)",
    )
    if rf.peak_indices.size > 0:
        ax1.scatter(
            angles_deg[rf.peak_indices],
            rf.smoothed_signature[rf.peak_indices],
            color="#e74c3c",
            s=48,
            zorder=5,
            edgecolor="black",
            label=f"Peaks ($N_{{peaks}}={rf.petal_peaks}$)",
        )
    ax1.set_xlim(0, 360)
    ax1.set_ylim(0, 1.08)
    ax1.set_xticks([0, 90, 180, 270, 360])
    ax1.set_xlabel("Angle $\\theta$ (degrees)", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Normalized Distance $d(\\theta)$", fontsize=9, fontweight="bold")
    ax1.set_title(
        f"(b) 1D Radial Distance Signature\n$N_{{peaks}}={rf.petal_peaks}$, $\\sigma_d={rf.radial_std:.3f}$",
        fontsize=9.6,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=7.5, loc="lower right")

    # (c) Biểu đồ tọa độ cực của chữ ký bán kính (chiều kim đồng hồ khớp hệ tọa độ ảnh +y hướng xuống)
    ax2.set_theta_direction(-1)
    ang_closed = np.append(rf.angles_rad, rf.angles_rad[0])
    sig_closed = np.append(rf.smoothed_signature, rf.smoothed_signature[0])
    ax2.plot(ang_closed, sig_closed, color="#2980b9", linewidth=1.9)
    ax2.fill(ang_closed, sig_closed, color="#3498db", alpha=0.18)
    if rf.peak_indices.size > 0:
        ax2.scatter(
            rf.angles_rad[rf.peak_indices],
            rf.smoothed_signature[rf.peak_indices],
            color="#e74c3c",
            s=45,
            zorder=5,
            edgecolor="black",
        )
    ax2.set_ylim(0, 1.08)
    ax2.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax2.tick_params(labelsize=7.5)
    ax2.set_title("(c) Polar Signature $d(\\theta)$\n& Detected Petal Tips", fontsize=9.6, fontweight="bold", pad=12)

    # (d) Phổ biên độ 8 hệ số Fourier đầu tiên |F_1|..|F_8|
    harmonics = np.arange(1, len(rf.fourier_magnitudes) + 1)
    dom_idx = int(np.argmax(rf.fourier_magnitudes))
    colors = ["#e74c3c" if i == dom_idx else "#2ecc71" for i in range(len(harmonics))]
    bars = ax3.bar(harmonics, rf.fourier_magnitudes, width=0.58, color=colors, edgecolor="black", alpha=0.88)
    for bar, v in zip(bars, rf.fourier_magnitudes):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.0025,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax3.set_xticks(harmonics)
    ax3.set_xticklabels([f"$|F_{m}|$" for m in harmonics], fontsize=8.5, fontweight="bold")
    ax3.set_xlabel("Harmonic Order $m$ ($m$-fold Symmetry)", fontsize=9, fontweight="bold")
    ax3.set_ylabel("DFT Magnitude $|F_m|$", fontsize=9, fontweight="bold")
    ax3.set_ylim(0, max(0.11, float(np.max(rf.fourier_magnitudes)) * 1.25))
    ax3.set_title(
        f"(d) First 8 DFT Magnitudes (8D)\nDominant Harmonic: $m={dom_idx + 1}$ ($|F_{dom_idx + 1}|={rf.fourier_magnitudes[dom_idx]:.3f}$)",
        fontsize=9.6,
        fontweight="bold",
    )
    ax3.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Shape 3B Form 1 image to: {save_path}")


def visualize_shape3b_form3_discrimination(
    samples: List[Tuple[str, PreprocessingResult]],
    save_path: Optional[Union[str, Path]] = None,
) -> None:
    """
    FORM 3: Đối sánh Đặc trưng 3B (Radial Signature, N_peaks, σ_d và |F_1|..|F_8|)
    giữa các loài hoa đại diện cho các bậc đối xứng cánh hoa khác nhau (2, 4, 5, 8 cánh...).
    Mỗi loài (1 hàng) gồm 3 cột:
      - Cột 1: Ảnh tiền cảnh & đánh dấu các đỉnh cánh hoa phát hiện được.
      - Cột 2: Đường cong chữ ký bán kính d(θ) & các cực đại cục bộ (N_peaks, σ_d).
      - Cột 3: Phổ biên độ 8 hệ số Fourier |F_1|..|F_8| (tô đỏ hài bậc m chủ đạo).
    """
    if save_path is None:
        save_path = Path(__file__).resolve().parent / "outputs" / "figures" / "shape_3b_form3_discrimination.png"

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16.5, 3.35 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (name, prep) in enumerate(samples):
        res = extract_shape_features(prep)
        rf = res.radial_fourier
        xc, yc = prep.centroid
        angles_deg = np.rad2deg(rf.angles_rad)
        fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)

        # Cột 1: Ảnh tiền cảnh & các đỉnh cánh hoa
        axes[row_idx, 0].imshow(fg_rgb)
        for pk in rf.peak_indices:
            px, py = rf.ray_endpoints[pk]
            axes[row_idx, 0].plot([xc, px], [yc, py], color="#ffdd59", linewidth=1.3, alpha=0.85)
            axes[row_idx, 0].plot(px, py, "ro", markersize=5.5, markeredgecolor="white", markeredgewidth=0.9)
        axes[row_idx, 0].plot(xc, yc, "wo", markersize=4.5)
        axes[row_idx, 0].set_title(
            f"{name}\n($N_{{peaks}} = {rf.petal_peaks}$, $\\sigma_d = {rf.radial_std:.3f}$)",
            fontsize=9.8,
            fontweight="bold",
        )
        axes[row_idx, 0].axis("off")

        # Cột 2: Tín hiệu chữ ký bán kính d(θ)
        axes[row_idx, 1].plot(angles_deg, rf.radial_signature, color="#95a5a6", linewidth=0.9, alpha=0.65)
        axes[row_idx, 1].plot(angles_deg, rf.smoothed_signature, color="#2980b9", linewidth=1.8)
        if rf.peak_indices.size > 0:
            axes[row_idx, 1].scatter(
                angles_deg[rf.peak_indices],
                rf.smoothed_signature[rf.peak_indices],
                color="#e74c3c",
                s=38,
                zorder=5,
                edgecolor="black",
            )
        axes[row_idx, 1].set_xlim(0, 360)
        axes[row_idx, 1].set_ylim(0, 1.08)
        axes[row_idx, 1].set_xticks([0, 90, 180, 270, 360])
        axes[row_idx, 1].set_xlabel("Angle $\\theta$ (deg)", fontsize=8.5)
        axes[row_idx, 1].set_ylabel("$d(\\theta)$", fontsize=8.5)
        axes[row_idx, 1].set_title(
            f"Radial Signature - {name.split(' (')[0]} ($N_{{peaks}}={rf.petal_peaks}$, $\\sigma_d={rf.radial_std:.3f}$)",
            fontsize=9.2,
        )
        axes[row_idx, 1].grid(True, linestyle="--", alpha=0.4)

        # Cột 3: 8 hệ số biên độ Fourier |F_1|..|F_8|
        harmonics = np.arange(1, len(rf.fourier_magnitudes) + 1)
        dom_idx = int(np.argmax(rf.fourier_magnitudes))
        colors = ["#e74c3c" if i == dom_idx else "#2ecc71" for i in range(len(harmonics))]
        bars = axes[row_idx, 2].bar(harmonics, rf.fourier_magnitudes, width=0.58, color=colors, edgecolor="black", alpha=0.88)
        for bar, v in zip(bars, rf.fourier_magnitudes):
            axes[row_idx, 2].text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.002,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )
        axes[row_idx, 2].set_xticks(harmonics)
        axes[row_idx, 2].set_xticklabels([f"$|F_{m}|$" for m in harmonics], fontsize=8.2)
        axes[row_idx, 2].set_ylim(0, max(0.105, float(np.max(rf.fourier_magnitudes)) * 1.25))
        axes[row_idx, 2].set_title(
            f"DFT Spectrum - Dominant $m={dom_idx + 1}$ ($|F_{dom_idx + 1}|={rf.fourier_magnitudes[dom_idx]:.3f}$)",
            fontsize=9.2,
        )
        axes[row_idx, 2].grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle(
        "Comparison of Radial Distance Signature & First 8 Fourier Magnitude Coefficients Among Flower Species",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Shape 3B Form 3 image to: {save_path}")


if __name__ == "__main__":
    dataset_dir = PROJECT_ROOT / "dataset"
    out_dir = Path(__file__).resolve().parent / "outputs" / "figures"

    prep_poppy = preprocess_flower_image(dataset_dir / "Hoa anh túc California" / "hoa_anh_tuc_california_001.jpg")
    prep_balloon = preprocess_flower_image(dataset_dir / "hoa_cat_canh" / "hoa_cat_canh_001.jpg")
    prep_cosmos = preprocess_flower_image(dataset_dir / "Hoa sao nhái" / "hoa_sao_nhai_001.jpg")
    prep_orchid = preprocess_flower_image(dataset_dir / "Hoa lan hài mốc hồng" / "hoa_lan_hai_moc_hong_001.jpg")

    visualize_shape3b_form1_pipeline(
        prep=prep_balloon,
        flower_name="Balloon Flower",
        save_path=out_dir / "shape_3b_form1_pipeline.png",
    )

    samples = [
        ("California Poppy (4-fold symmetry)", prep_poppy),
        ("Balloon Flower (5-fold star symmetry)", prep_balloon),
        ("Garden Cosmos (8-fold petal symmetry)", prep_cosmos),
        ("Lady's Slipper Orchid (2-fold bilateral)", prep_orchid),
    ]
    visualize_shape3b_form3_discrimination(
        samples=samples,
        save_path=out_dir / "shape_3b_form3_discrimination.png",
    )
