from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Import functions from project modules
from src.preprocessing import PreprocessingResult, preprocess_flower_image
from src.texture_features import (
    compute_lbp_riu2_map,
    compute_regional_lbp_histogram,
    rgb_to_luminance_gray,
)


def visualize_form1_pipeline(
    prep: PreprocessingResult,
    flower_name: str = "Sunflower",
    save_path: str = "outputs/figures/lbp_form1_pipeline.png",
) -> None:
    """
    FORM 1: Illustrate the LBP_{8,2}^{riu2} feature extraction pipeline on 1 preprocessed image.
    Consists of 4 frames:
      1. RGB foreground image (background removed & M_in / M_out regions highlighted).
      2. Luminance grayscale image I_gray(x,y).
      3. LBP_{8,2}^{riu2}(x,y) code map (10 labels 0..9).
      4. 10-bin Histogram comparing the center (M_in) and petal (M_out) regions.
    """
    # 1. Compute grayscale image and LBP map
    gray_full = rgb_to_luminance_gray(prep.image_rgb)
    lbp_map = compute_lbp_riu2_map(gray_full, radius=2.0)

    # 2. Compute 10-bin histogram for M_in and M_out regions
    hist_in = compute_regional_lbp_histogram(lbp_map, prep.mask_in)
    hist_out = compute_regional_lbp_histogram(lbp_map, prep.mask_out)

    # 3. Create foreground image to visualize 2 concentric regions: M_in (orange-red) and M_out (turquoise)
    vis_regions = np.zeros_like(prep.image_rgb)
    vis_regions[prep.mask_out] = prep.image_rgb[prep.mask_out] // 2 + np.array([0, 100, 50], dtype=np.uint8)
    vis_regions[prep.mask_in] = prep.image_rgb[prep.mask_in] // 2 + np.array([120, 40, 0], dtype=np.uint8)

    # Grayscale image (keep only flower region, background = 0)
    gray_vis = np.where(prep.mask, gray_full, 0)

    # LBP map (display only on flower region, background = transparent / NaN)
    lbp_vis = np.where(prep.mask, lbp_map, np.nan)

    # 4. Plot
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))

    # (a) Foreground after preprocessing
    axes[0].imshow(vis_regions)
    axes[0].plot(prep.centroid[0], prep.centroid[1], "wo", markersize=6, label="Centroid")
    axes[0].set_title(f"(a) Foreground & Concentric Regions\n{flower_name} (R_max={prep.r_max:.1f}px)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # (b) Luminance grayscale image
    axes[1].imshow(gray_vis, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("(b) Luminance Grayscale\n$I_{gray} = 0.299R + 0.587G + 0.114B$", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    # (c) LBP_{8,2}^{riu2} label map
    im_lbp = axes[2].imshow(lbp_vis, cmap="tab10", vmin=0, vmax=9)
    axes[2].set_title("(c) Label Map $LBP_{8,2}^{riu2}$\n(0..8: Uniform, 9: Non-uniform)", fontsize=10, fontweight="bold")
    axes[2].axis("off")
    cbar = fig.colorbar(im_lbp, ax=axes[2], orientation="vertical", fraction=0.046, pad=0.04, ticks=range(10))
    cbar.ax.tick_params(labelsize=8)

    # (d) Histogram comparing M_in and M_out
    bins = np.arange(10)
    width = 0.38
    axes[3].bar(bins - width / 2, hist_in, width, label="Center/Pistil ($M_{in}$)", color="#e74c3c", edgecolor="black", alpha=0.85)
    axes[3].bar(bins + width / 2, hist_out, width, label="Petals ($M_{out}$)", color="#2ecc71", edgecolor="black", alpha=0.85)
    axes[3].set_xticks(bins)
    axes[3].set_xlabel("LBP Code (Bin 0..9)", fontsize=9, fontweight="bold")
    axes[3].set_ylabel("Normalized Frequency", fontsize=9, fontweight="bold")
    axes[3].set_title("(d) Feature Histogram $LBP_{8,2}^{riu2}$\n($10\\text{ bins } M_{in} + 10\\text{ bins } M_{out}$)", fontsize=10, fontweight="bold")
    axes[3].set_ylim(0, max(0.4, float(np.max([hist_in, hist_out])) * 1.2))
    axes[3].grid(axis="y", linestyle="--", alpha=0.5)
    axes[3].legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Form 1 image to: {save_path}")


def visualize_form3_discrimination(
    samples: List[Tuple[str, PreprocessingResult]],
    save_path: str = "outputs/figures/lbp_form3_discrimination.png",
) -> None:
    """
    FORM 3: Illustrate texture comparison among different flower species.
    Each species (1 row) consists of 4 columns:
      - Col 1: Foreground flower image (background removed).
      - Col 2: LBP_{8,2}^{riu2}(x,y) code map.
      - Col 3: 10-bin histogram of petal region (M_out).
      - Col 4: 10-bin histogram of center/pistil region (M_in).
    """
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.4 * n_rows))

    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (name, prep) in enumerate(samples):
        # 1. Compute LBP and Histograms
        gray = rgb_to_luminance_gray(prep.image_rgb)
        lbp_map = compute_lbp_riu2_map(gray, radius=2.0)
        hist_in = compute_regional_lbp_histogram(lbp_map, prep.mask_in)
        hist_out = compute_regional_lbp_histogram(lbp_map, prep.mask_out)

        # Foreground with black background
        fg_rgb = np.where(prep.mask[:, :, None], prep.image_rgb, 0)
        lbp_vis = np.where(prep.mask, lbp_map, np.nan)

        # Col 1: Foreground image
        axes[row_idx, 0].imshow(fg_rgb)
        axes[row_idx, 0].set_title(f"{name}\n(Background Removed)", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # Col 2: LBP map
        axes[row_idx, 1].imshow(lbp_vis, cmap="tab10", vmin=0, vmax=9)
        axes[row_idx, 1].set_title(f"LBP Map - {name}", fontsize=10)
        axes[row_idx, 1].axis("off")

        # Col 3: Petal histogram (M_out)
        bins = np.arange(10)
        axes[row_idx, 2].bar(bins, hist_out, color="#2ecc71", edgecolor="black", alpha=0.85)
        axes[row_idx, 2].set_xticks(bins)
        axes[row_idx, 2].set_ylim(0, 0.45)
        axes[row_idx, 2].set_title(f"Petals ($M_{{out}}$) - {name}", fontsize=9)
        axes[row_idx, 2].grid(axis="y", linestyle="--", alpha=0.4)

        # Col 4: Center/pistil histogram (M_in)
        axes[row_idx, 3].bar(bins, hist_in, color="#e74c3c", edgecolor="black", alpha=0.85)
        axes[row_idx, 3].set_xticks(bins)
        axes[row_idx, 3].set_ylim(0, 0.45)
        axes[row_idx, 3].set_title(f"Center/Pistil ($M_{{in}}$) - {name}", fontsize=9)
        axes[row_idx, 3].grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Comparison of $LBP_{8,2}^{riu2}$ Texture Feature Distribution Among Flower Species", fontsize=13, fontweight="bold", y=1.005)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Form 3 image to: {save_path}")


# =====================================================================
# EXECUTION EXAMPLE (INPUTS ARE PREPROCESSINGRESULT OBJECTS)
# =====================================================================
if __name__ == "__main__":
    dataset_dir = Path("dataset")

    # 1. Run preprocessing step to obtain PreprocessingResult
    prep_sunflower = preprocess_flower_image(r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\hoa_huong_duong\hoa_huong_duong_001.jpg")
    prep_frangipani = preprocess_flower_image(r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\hoa_su\hoa_su_001.jpg")
    prep_carnation = preprocess_flower_image(r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\hoa_cam_chuong\hoa_cam_chuong_001.jpg")
    prep_balloon = preprocess_flower_image(r"E:\nnnnn\p-hscdlpt\flowers-database-project\dataset\hoa_cat_canh\hoa_cat_canh_001.jpg")

    # 2. Generate Form 1 (Detailed pipeline for 1 sample flower image)
    visualize_form1_pipeline(
        prep=prep_sunflower,
        flower_name="Sunflower",
        save_path="outputs/figures/lbp_form1_pipeline.png",
    )

    # 3. Generate Form 3 (Texture comparison among 4 species with different surfaces)
    samples = [
        ("Sunflower (Rough center)", prep_sunflower),
        ("Frangipani (Smooth petals)", prep_frangipani),
        ("Carnation (Wrinkled petals)", prep_carnation),
        ("Balloon flower (Veined petals)", prep_balloon),
    ]
    visualize_form3_discrimination(
        samples=samples,
        save_path="outputs/figures/lbp_form3_discrimination.png",
    )