# -*- coding: utf-8 -*-
"""
Script kiểm thử và minh họa trực quan Đặc trưng 2B:
Bốn chỉ số thống kê kết cấu GLCM Haralick (Contrast, Energy/ASM, Homogeneity, Entropy)
đồng bộ hoàn toàn về bố cục với f2a_lpb.py (Form 1 & Form 3).
"""

import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import PreprocessingResult, preprocess_flower_image
from src.texture_features import (
    compute_masked_glcm_stats,
    quantize_gray_levels,
    rgb_to_luminance_gray,
)


def visualize_glcm_form1_pipeline(
    prep: PreprocessingResult,
    flower_name: str = "Sunflower",
    save_path: str = "outputs/figures/glcm_form1_pipeline.png",
) -> None:
    """
    FORM 1: Minh họa quy trình trích xuất đặc trưng GLCM Haralick (Feature 2B) trên 1 ảnh mẫu.
    Bao gồm 4 khung hình:
      (a) Ảnh xám lượng tử hóa N_g = 32 mức trên vùng bông hoa kèm ranh giới đồng tâm M_in / M_out.
      (b) Ma trận đồng xuất hiện chuẩn hóa P_in(i,j) (32x32) của vùng nhụy/tâm (M_in).
      (c) Ma trận đồng xuất hiện chuẩn hóa P_out(i,j) (32x32) của vùng cánh hoa (M_out).
      (d) Biểu đồ cột so sánh 4 chỉ số thống kê Haralick giữa M_in và M_out (4 + 4 = 8 chiều).
    """
    # 1. Chuyển ảnh xám độ chói và lượng tử hóa N_g = 32 mức xám (0..31)
    gray_full = rgb_to_luminance_gray(prep.image_rgb)
    q_gray = quantize_gray_levels(gray_full, num_levels=32)

    # 2. Tính ma trận GLCM chuẩn hóa (d = 2px, trung bình 4 hướng 0°, 45°, 90°, 135°) và 4 chỉ số Haralick
    glcm_in = compute_masked_glcm_stats(q_gray, prep.mask_in, num_levels=32, distance=2)
    glcm_out = compute_masked_glcm_stats(q_gray, prep.mask_out, num_levels=32, distance=2)

    # Ảnh lượng tử hóa hiển thị trên tiền cảnh bông hoa (nền = NaN)
    q_vis = np.where(prep.mask, q_gray, np.nan)

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.3))

    # (a) Ảnh lượng tử hóa N_g = 32 kèm đường tròn phân vùng đồng tâm r = 0.35 * R_max
    im_q = axes[0].imshow(q_vis, cmap="viridis", vmin=0, vmax=31)
    theta = np.linspace(0, 2 * np.pi, 200)
    r_in = 0.35 * prep.r_max
    axes[0].plot(
        prep.centroid[0] + r_in * np.cos(theta),
        prep.centroid[1] + r_in * np.sin(theta),
        color="#ff4d4d",
        linestyle="--",
        linewidth=1.6,
    )
    axes[0].plot(prep.centroid[0], prep.centroid[1], "wo", markersize=5)
    axes[0].set_title(
        f"(a) Quantized Grayscale ($N_g = 32$)\n{flower_name} ($M_{{in}} / M_{{out}}$ Boundary)",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].axis("off")
    cbar_q = fig.colorbar(im_q, ax=axes[0], orientation="vertical", fraction=0.046, pad=0.04)
    cbar_q.set_label("Quantized Gray Level (0..31)", fontsize=8)
    cbar_q.ax.tick_params(labelsize=8)

    # (b) Ma trận GLCM P_in(i,j) vùng tâm M_in (thang log10 để nổi bật cấu trúc phân tán)
    p_in_log = np.log10(glcm_in.matrix_p + 1e-5)
    im_in = axes[1].imshow(p_in_log, cmap="magma", vmin=-5, vmax=-1.2)
    axes[1].set_title(
        f"(b) Center GLCM $\\mathbf{{P}}_{{in}}(i,j)$ ($32\\times 32$)\n"
        f"Con={glcm_in.contrast:.2f}, Ent={glcm_in.entropy:.2f}",
        fontsize=10,
        fontweight="bold",
    )
    axes[1].set_xlabel("Gray Level $j$ (0..31)", fontsize=9)
    axes[1].set_ylabel("Gray Level $i$ (0..31)", fontsize=9)
    cbar_in = fig.colorbar(im_in, ax=axes[1], orientation="vertical", fraction=0.046, pad=0.04)
    cbar_in.set_label("$\\log_{10} P(i,j)$", fontsize=8)
    cbar_in.ax.tick_params(labelsize=8)

    # (c) Ma trận GLCM P_out(i,j) vùng cánh M_out
    p_out_log = np.log10(glcm_out.matrix_p + 1e-5)
    im_out = axes[2].imshow(p_out_log, cmap="magma", vmin=-5, vmax=-1.2)
    axes[2].set_title(
        f"(c) Petals GLCM $\\mathbf{{P}}_{{out}}(i,j)$ ($32\\times 32$)\n"
        f"Con={glcm_out.contrast:.2f}, Ent={glcm_out.entropy:.2f}",
        fontsize=10,
        fontweight="bold",
    )
    axes[2].set_xlabel("Gray Level $j$ (0..31)", fontsize=9)
    axes[2].set_ylabel("Gray Level $i$ (0..31)", fontsize=9)
    cbar_out = fig.colorbar(im_out, ax=axes[2], orientation="vertical", fraction=0.046, pad=0.04)
    cbar_out.set_label("$\\log_{10} P(i,j)$", fontsize=8)
    cbar_out.ax.tick_params(labelsize=8)

    # (d) Biểu đồ 4 chỉ số thống kê Haralick (nhân tỷ lệ hiển thị cho Energy và Homogeneity để dễ nhìn trên cùng trục)
    metric_labels = ["Contrast", "Energy\n($\\times 100$)", "Homogeneity\n($\\times 10$)", "Entropy"]
    in_vals = [
        glcm_in.contrast,
        glcm_in.energy * 100.0,
        glcm_in.homogeneity * 10.0,
        glcm_in.entropy,
    ]
    out_vals = [
        glcm_out.contrast,
        glcm_out.energy * 100.0,
        glcm_out.homogeneity * 10.0,
        glcm_out.entropy,
    ]
    x = np.arange(len(metric_labels))
    width = 0.36
    b1 = axes[3].bar(
        x - width / 2,
        in_vals,
        width,
        label="Center/Pistil ($M_{in}$)",
        color="#e74c3c",
        edgecolor="black",
        alpha=0.88,
    )
    b2 = axes[3].bar(
        x + width / 2,
        out_vals,
        width,
        label="Petals ($M_{out}$)",
        color="#2ecc71",
        edgecolor="black",
        alpha=0.88,
    )
    for bar in list(b1) + list(b2):
        h_val = bar.get_height()
        axes[3].text(
            bar.get_x() + bar.get_width() / 2,
            h_val + 0.4,
            f"{h_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(metric_labels, fontsize=8.5, fontweight="bold")
    axes[3].set_ylabel("Scaled Feature Value", fontsize=9, fontweight="bold")
    axes[3].set_title(
        "(d) GLCM Haralick Descriptors\n($4\\text{ metrics } M_{in} + 4\\text{ metrics } M_{out} = 8\\text{D}$)",
        fontsize=10,
        fontweight="bold",
    )
    axes[3].set_ylim(0, max(in_vals + out_vals) * 1.18)
    axes[3].grid(axis="y", linestyle="--", alpha=0.5)
    axes[3].legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported GLCM Form 1 image to: {save_path}")


def visualize_glcm_form3_discrimination(
    samples: List[Tuple[str, PreprocessingResult]],
    save_path: str = "outputs/figures/glcm_form3_discrimination.png",
) -> None:
    """
    FORM 3: Minh họa đối sánh ma trận GLCM (P_out, P_in) và 4 chỉ số Haralick giữa các loài hoa.
    Mỗi loài (1 hàng) gồm 4 cột:
      - Cột 1: Ảnh bông hoa tách nền kèm ranh giới đồng tâm M_in / M_out.
      - Cột 2: Ma trận GLCM P_out(i,j) (32x32) của vùng cánh hoa (M_out).
      - Cột 3: Ma trận GLCM P_in(i,j) (32x32) của vùng nhụy/tâm hoa (M_in).
      - Cột 4: Biểu đồ 4 chỉ số Haralick (Contrast, Energy×100, Homogeneity×10, Entropy).
    """
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 3.5 * n_rows))

    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    theta = np.linspace(0, 2 * np.pi, 180)

    for row_idx, (name, prep) in enumerate(samples):
        gray = rgb_to_luminance_gray(prep.image_rgb)
        q_gray = quantize_gray_levels(gray, num_levels=32)
        glcm_in = compute_masked_glcm_stats(q_gray, prep.mask_in, num_levels=32, distance=2)
        glcm_out = compute_masked_glcm_stats(q_gray, prep.mask_out, num_levels=32, distance=2)

        fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)
        r_in = 0.35 * prep.r_max

        # Cột 1: Ảnh tách nền kèm ranh giới M_in / M_out
        axes[row_idx, 0].imshow(fg_rgb)
        axes[row_idx, 0].plot(
            prep.centroid[0] + r_in * np.cos(theta),
            prep.centroid[1] + r_in * np.sin(theta),
            color="#ff3333",
            linestyle="--",
            linewidth=1.5,
        )
        axes[row_idx, 0].set_title(f"{name}\n(Concentric $M_{{in}} / M_{{out}}$)", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # Cột 2: Ma trận GLCM vùng cánh M_out
        axes[row_idx, 1].imshow(np.log10(glcm_out.matrix_p + 1e-5), cmap="magma", vmin=-5, vmax=-1.2)
        axes[row_idx, 1].set_title(
            f"Petals GLCM ($M_{{out}}$) - {name.split(' (')[0]}\n"
            f"Con={glcm_out.contrast:.2f}, Hom={glcm_out.homogeneity:.2f}, Ent={glcm_out.entropy:.2f}",
            fontsize=9,
        )
        axes[row_idx, 1].set_xlabel("Gray level $j$", fontsize=8)
        axes[row_idx, 1].set_ylabel("Gray level $i$", fontsize=8)

        # Cột 3: Ma trận GLCM vùng tâm M_in
        axes[row_idx, 2].imshow(np.log10(glcm_in.matrix_p + 1e-5), cmap="magma", vmin=-5, vmax=-1.2)
        axes[row_idx, 2].set_title(
            f"Center GLCM ($M_{{in}}$) - {name.split(' (')[0]}\n"
            f"Con={glcm_in.contrast:.2f}, Hom={glcm_in.homogeneity:.2f}, Ent={glcm_in.entropy:.2f}",
            fontsize=9,
        )
        axes[row_idx, 2].set_xlabel("Gray level $j$", fontsize=8)
        axes[row_idx, 2].set_ylabel("Gray level $i$", fontsize=8)

        # Cột 4: Biểu đồ 4 chỉ số Haralick (Petals M_out vs Center M_in)
        metric_labels = ["Contrast", "Energy\n($\\times 100$)", "Homog.\n($\\times 10$)", "Entropy"]
        out_v = [
            glcm_out.contrast,
            glcm_out.energy * 100.0,
            glcm_out.homogeneity * 10.0,
            glcm_out.entropy,
        ]
        in_v = [
            glcm_in.contrast,
            glcm_in.energy * 100.0,
            glcm_in.homogeneity * 10.0,
            glcm_in.entropy,
        ]
        x = np.arange(4)
        w = 0.36
        b_out = axes[row_idx, 3].bar(
            x - w / 2, out_v, w, label="Petals ($M_{out}$)", color="#2ecc71", edgecolor="black", alpha=0.88
        )
        b_in = axes[row_idx, 3].bar(
            x + w / 2, in_v, w, label="Center ($M_{in}$)", color="#e74c3c", edgecolor="black", alpha=0.88
        )
        for bar in list(b_out) + list(b_in):
            hv = bar.get_height()
            axes[row_idx, 3].text(
                bar.get_x() + bar.get_width() / 2,
                hv + 0.4,
                f"{hv:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        axes[row_idx, 3].set_xticks(x)
        axes[row_idx, 3].set_xticklabels(metric_labels, fontsize=8.5)
        axes[row_idx, 3].set_ylim(0, 28.5)
        axes[row_idx, 3].set_title(f"Haralick Descriptors - {name}", fontsize=9)
        axes[row_idx, 3].grid(axis="y", linestyle="--", alpha=0.4)
        axes[row_idx, 3].legend(fontsize=7.8, loc="upper right")

    plt.suptitle(
        "Comparison of Masked GLCM ($N_g=32, d=2$) & Haralick Texture Descriptors Among Flower Species",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported GLCM Form 3 image to: {save_path}")


if __name__ == "__main__":
    prep_sunflower = preprocess_flower_image(
        r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\Hoa hướng dương\hoa_huong_duong_001.jpg"
    )
    prep_frangipani = preprocess_flower_image(
        r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\Hoa sứ\hoa_su_001.jpg"
    )
    prep_carnation = preprocess_flower_image(
        r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\Hoa cẩm chướng\hoa_cam_chuong_001.jpg"
    )
    prep_balloon = preprocess_flower_image(
        r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\Hoa cát cánh\hoa_cat_canh_001.jpg"
    )

    visualize_glcm_form1_pipeline(
        prep=prep_sunflower,
        flower_name="Sunflower",
        save_path="outputs/figures/glcm_form1_pipeline.png",
    )

    samples = [
        ("Sunflower (Rough center)", prep_sunflower),
        ("Frangipani (Smooth petals)", prep_frangipani),
        ("Carnation (Wrinkled petals)", prep_carnation),
        ("Balloon flower (Veined petals)", prep_balloon),
    ]
    visualize_glcm_form3_discrimination(
        samples=samples,
        save_path="outputs/figures/glcm_form3_discrimination.png",
    )
