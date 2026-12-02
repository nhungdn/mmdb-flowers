# -*- coding: utf-8 -*-
"""
Script kiểm thử và minh họa trực quan Mục 3.1:
Tiền xử lý chung và Phân vùng đồng tâm (Tâm M_in & Cánh hoa M_out).
Xuất các hình minh họa (Form 1 & Form 3) cùng 2 ảnh mã giả Algorithm 1 & 2
vào thư mục `outputs/figures/` (tương tự f2a_lpb.py và f2b_glcm.py).
"""

import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_fill_holes

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    PreprocessingResult,
    load_image_rgb,
    preprocess_flower_image,
)
from scripts.generate_feature2_report_assets import render_algorithm_box


def generate_preprocessing_algorithm_images(output_dir: Path) -> None:
    """
    Sinh 2 ảnh mã giả Algorithm 1 và Algorithm 2 cho Mục 3.1 (Tiền xử lý chung).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Algorithm 1: Tạo mặt nạ tiền cảnh bông hoa M(x,y)
    alg1_inputs = [
        r"RGB flower image $\mathbf{I}_{\mathrm{RGB}}$ of size $H \times W \times 3$, background threshold $\tau = 10$",
        r"Elliptical structuring element $\mathcal{B}_{5 \times 5}$ for morphological closing",
    ]
    alg1_outputs = [
        r"Refined binary foreground mask $\mathbf{M} \in \{0, 1\}^{H \times W}$ and flower pixel area $A$",
    ]
    alg1_steps = [
        (1, 0, r"$\mathbf{I}_{\max}[y, x] \leftarrow \max\left(R[y, x],\; G[y, x],\; B[y, x]\right)$ for all $(y, x)$"),
        (2, 0, r"$\mathbf{M}_0 \leftarrow \left(\mathbf{I}_{\max} > \tau\right)$   // Initial thresholding ($\tau = 10$) to suppress JPEG noise"),
        (3, 0, r"$\mathbf{M}_{\mathrm{closed}} \leftarrow \mathrm{MorphClose}\left(\mathbf{M}_0,\; \mathcal{B}_{5 \times 5}\right)$   // Bridge fine gaps along petal boundaries"),
        (4, 0, r"$\mathbf{M}_{\mathrm{lcc}} \leftarrow \mathrm{LargestConnectedComponent}\left(\mathbf{M}_{\mathrm{closed}}\right)$   // Remove stray background specks"),
        (5, 0, r"$\mathbf{M} \leftarrow \mathrm{BinaryFillHoles}\left(\mathbf{M}_{\mathrm{lcc}}\right)$   // Preserve dark central discs and inner blotches"),
        (6, 0, r"$A \leftarrow \Sigma_{y=0}^{H-1}\Sigma_{x=0}^{W-1}\, \mathbf{M}[y, x]$   // Total foreground flower area in pixels"),
        (7, 0, r"$\mathbf{return}\ (\mathbf{M},\; A)$"),
    ]
    render_algorithm_box(
        title_num="Algorithm 1",
        title_text=r"Flower Foreground Mask Generation $\mathbf{M}(x,y)$",
        inputs=alg1_inputs,
        outputs=alg1_outputs,
        steps=alg1_steps,
        out_path=output_dir / "prep_algorithm1_mask.png",
        fig_width=9.2,
    )

    # Algorithm 2: Tính trọng tâm, bán kính cực đại và phân vùng đồng tâm M_in, M_out
    alg2_inputs = [
        r"Binary foreground mask $\mathbf{M} \in \{0, 1\}^{H \times W}$, foreground area $A$ (from Algorithm 1)",
        r"Inner center radius ratio $\alpha = 0.35$",
    ]
    alg2_outputs = [
        r"Centroid $(x_c, y_c)$, maximum radius $R_{\max}$, concentric masks $\mathbf{M}_{\mathrm{in}}, \mathbf{M}_{\mathrm{out}} \in \{0, 1\}^{H \times W}$",
    ]
    alg2_steps = [
        (1, 0, r"$\Omega \leftarrow \{(x, y) \mid \mathbf{M}[y, x] = 1\}$   // Set of foreground flower pixel coordinates"),
        (2, 0, r"$x_c \leftarrow \frac{1}{A}\Sigma_{(x,y)\in\Omega}\, x$,   $y_c \leftarrow \frac{1}{A}\Sigma_{(x,y)\in\Omega}\, y$   // Compute flower centroid"),
        (3, 0, r"$\mathbf{for\ each}$ $(y, x) \in [0, H-1] \times [0, W-1]$ $\mathbf{do}$"),
        (4, 1, r"$\mathbf{r}[y, x] \leftarrow \sqrt{(x - x_c)^2 + (y - y_c)^2}$   // Euclidean distance map from centroid"),
        (5, 0, r"$\mathbf{end\ for}$"),
        (6, 0, r"$R_{\max} \leftarrow \mathrm{max}_{(x,y)\in\Omega}\left(\mathbf{r}[y, x]\right)$   // Maximum radial extent of the flower"),
        (7, 0, r"$\mathbf{M}_{\mathrm{in}} \leftarrow (\mathbf{M} = 1) \wedge (\mathbf{r} \leq \alpha \cdot R_{\max})$   // Inner center/pistil region ($r \leq 0.35 R_{\max}$)"),
        (8, 0, r"$\mathbf{M}_{\mathrm{out}} \leftarrow (\mathbf{M} = 1) \wedge (\mathbf{r} > \alpha \cdot R_{\max})$   // Outer corolla/petal region ($0.35 R_{\max} < r \leq R_{\max}$)"),
        (9, 0, r"$\mathbf{return}\ \left((x_c, y_c),\; R_{\max},\; \mathbf{M}_{\mathrm{in}},\; \mathbf{M}_{\mathrm{out}}\right)$"),
    ]
    render_algorithm_box(
        title_num="Algorithm 2",
        title_text=r"Centroid Estimation and Concentric Region Partitioning ($\mathbf{M}_{\mathrm{in}}, \mathbf{M}_{\mathrm{out}}$)",
        inputs=alg2_inputs,
        outputs=alg2_outputs,
        steps=alg2_steps,
        out_path=output_dir / "prep_algorithm2_partition.png",
        fig_width=9.2,
    )
    print("[OK] Exported Preprocessing Algorithm 1 & 2 images.")


def visualize_prep_form1_pipeline(
    image_path: Path,
    flower_name: str = "Anemone",
    threshold_tau: int = 10,
    save_path: str = "outputs/figures/prep_form1_pipeline.png",
) -> None:
    """
    FORM 1: Minh họa 4 bước của quy trình tiền xử lý trên 1 ảnh hoa có vùng tâm tối màu:
      (a) Ảnh RGB gốc (500x500, nền đen).
      (b) Mặt nạ phân ngưỡng sơ bộ M_0(x,y) với max(R,G,B) > 10 (xuất hiện các lỗ thủng ở vùng nhụy đen).
      (c) Mặt nạ hoàn chỉnh M(x,y) sau Morphological Closing & Hole Filling (bảo toàn trọn vẹn vùng hoa).
      (d) Xác định trọng tâm (x_c, y_c), bán kính R_max và phân hoạch 2 vùng đồng tâm M_in (0.35 R_max) & M_out.
    """
    img_rgb = load_image_rgb(image_path)

    # Bước (b): Mặt nạ phân ngưỡng sơ bộ M_0
    max_channel = np.max(img_rgb, axis=2)
    m0 = max_channel > threshold_tau
    m0_holes = int(np.count_nonzero(binary_fill_holes(m0) & (~m0)))

    # Bước (c) & (d): Chạy hàm tiền xử lý chuẩn
    prep = preprocess_flower_image(img_rgb, threshold_tau=threshold_tau)
    xc, yc = prep.centroid
    r_max = prep.r_max
    r_in = 0.35 * r_max

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.3))

    # (a) Ảnh RGB gốc
    axes[0].imshow(img_rgb)
    axes[0].set_title(
        f"(a) Original RGB Image\n{flower_name} (500×500 px)",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].axis("off")

    # (b) Mặt nạ sơ bộ M_0 (hiển thị các lỗ thủng bên trong bằng màu đỏ để dễ quan sát)
    m0_vis = np.zeros_like(img_rgb)
    m0_vis[m0] = [235, 235, 235]
    internal_holes = prep.mask & (~m0)
    m0_vis[internal_holes] = [231, 76, 60]  # Tô đỏ các điểm nhụy tối màu bị rớt ngưỡng
    axes[1].imshow(m0_vis)
    axes[1].set_title(
        f"(b) Initial Threshold Mask $M_0$ ($\\tau=10$)\n(Red = {m0_holes} dark center pixels lost)",
        fontsize=10,
        fontweight="bold",
    )
    axes[1].axis("off")

    # (c) Mặt nạ hoàn chỉnh M(x,y) sau Closing + Hole Filling
    m_vis = np.zeros_like(img_rgb)
    m_vis[prep.mask] = [245, 245, 245]
    axes[2].imshow(m_vis)
    axes[2].plot(xc, yc, "ro", markersize=6, label="Centroid $(x_c, y_c)$")
    axes[2].set_title(
        f"(c) Refined Mask $M(x,y)$ (Closing + Filling)\nArea $A={prep.area:,}$ px, $(x_c,y_c)=({xc:.1f},{yc:.1f})$",
        fontsize=10,
        fontweight="bold",
    )
    axes[2].axis("off")

    # (d) Phân hoạch 2 vùng đồng tâm M_in và M_out kèm đường tròn 0.35*R_max và R_max
    vis_regions = np.zeros_like(img_rgb)
    vis_regions[prep.mask_out] = (
        img_rgb[prep.mask_out] // 2 + np.array([0, 110, 50], dtype=np.uint8)
    )
    vis_regions[prep.mask_in] = (
        img_rgb[prep.mask_in] // 2 + np.array([130, 40, 0], dtype=np.uint8)
    )
    axes[3].imshow(vis_regions)
    theta = np.linspace(0, 2 * np.pi, 240)
    axes[3].plot(
        xc + r_in * np.cos(theta),
        yc + r_in * np.sin(theta),
        color="#ffdd59",
        linestyle="--",
        linewidth=1.7,
        label=f"$r = 0.35 R_{{max}}$ ({r_in:.1f}px)",
    )
    axes[3].plot(
        xc + r_max * np.cos(theta),
        yc + r_max * np.sin(theta),
        color="#00d8d6",
        linestyle=":",
        linewidth=1.5,
        label=f"$R_{{max}} = {r_max:.1f}$px",
    )
    axes[3].plot(xc, yc, "wo", markersize=6)
    axes[3].set_xlim(0, img_rgb.shape[1])
    axes[3].set_ylim(img_rgb.shape[0], 0)
    axes[3].set_title(
        f"(d) Concentric Regions ($M_{{in}}$ & $M_{{out}}$)\n$|M_{{in}}|={np.count_nonzero(prep.mask_in):,}$ px, $|M_{{out}}|={np.count_nonzero(prep.mask_out):,}$ px",
        fontsize=10,
        fontweight="bold",
    )
    axes[3].legend(fontsize=7.8, loc="lower right", framealpha=0.85)
    axes[3].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Preprocessing Form 1 image to: {save_path}")


def visualize_prep_form3_comparison(
    sample_paths: List[Tuple[str, Path]],
    save_path: str = "outputs/figures/prep_form3_species_comparison.png",
) -> None:
    """
    FORM 3: Minh họa kết quả tiền xử lý và phân vùng đồng tâm trên 4 loài hoa đại diện
    cho các thách thức hình thái khác nhau (nhụy đen sẫm, đốm đen trên cánh, đĩa nhụy lớn, cánh sao xẻ sâu).
    Mỗi loài (1 hàng) gồm 4 cột:
      - Cột 1: Ảnh RGB gốc.
      - Cột 2: Mặt nạ nhị phân hoàn chỉnh M(x,y) kèm trọng tâm (x_c, y_c).
      - Cột 3: Bản đồ khoảng cách chuẩn hóa r(x,y) / R_max trên vùng bông hoa.
      - Cột 4: Kết quả phân vùng đồng tâm M_in (cam đỏ) và M_out (xanh lục) tách biệt trên ảnh hoa.
    """
    n_rows = len(sample_paths)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16.5, 3.45 * n_rows))

    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    theta = np.linspace(0, 2 * np.pi, 200)

    for row_idx, (name, img_path) in enumerate(sample_paths):
        prep = preprocess_flower_image(img_path)
        xc, yc = prep.centroid
        r_max = prep.r_max
        r_in = 0.35 * r_max

        # Cột 1: Ảnh RGB gốc
        axes[row_idx, 0].imshow(prep.image_rgb)
        axes[row_idx, 0].set_title(f"{name}\n(Original RGB)", fontsize=10, fontweight="bold")
        axes[row_idx, 0].axis("off")

        # Cột 2: Mặt nạ nhị phân M(x,y)
        mask_vis = np.where(prep.mask, 255, 0).astype(np.uint8)
        axes[row_idx, 1].imshow(mask_vis, cmap="gray", vmin=0, vmax=255)
        axes[row_idx, 1].plot(xc, yc, "ro", markersize=5)
        axes[row_idx, 1].set_title(
            f"Binary Mask $M(x,y)$\nArea $A={prep.area:,}$ px, $(x_c,y_c)=({xc:.1f},{yc:.1f})$",
            fontsize=9.2,
        )
        axes[row_idx, 1].axis("off")

        # Cột 3: Bản đồ khoảng cách tâm chuẩn hóa r(x,y) / R_max
        norm_dist = np.where(prep.mask, prep.radial_dist / r_max, np.nan)
        im_d = axes[row_idx, 2].imshow(norm_dist, cmap="plasma", vmin=0.0, vmax=1.0)
        axes[row_idx, 2].plot(
            xc + r_in * np.cos(theta),
            yc + r_in * np.sin(theta),
            color="white",
            linestyle="--",
            linewidth=1.4,
        )
        axes[row_idx, 2].set_title(
            f"Normalized Radial Distance $r(x,y)/R_{{max}}$\n($R_{{max}}={r_max:.1f}$ px, cut at $0.35 R_{{max}}$)",
            fontsize=9.2,
        )
        axes[row_idx, 2].axis("off")
        cbar = fig.colorbar(im_d, ax=axes[row_idx, 2], fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7.5)

        # Cột 4: Phân vùng đồng tâm M_in (vùng tâm) và M_out (vùng cánh)
        vis_regions = np.zeros_like(prep.image_rgb)
        vis_regions[prep.mask_out] = (
            prep.image_rgb[prep.mask_out] // 2 + np.array([0, 110, 50], dtype=np.uint8)
        )
        vis_regions[prep.mask_in] = (
            prep.image_rgb[prep.mask_in] // 2 + np.array([130, 40, 0], dtype=np.uint8)
        )
        axes[row_idx, 3].imshow(vis_regions)
        axes[row_idx, 3].plot(
            xc + r_in * np.cos(theta),
            yc + r_in * np.sin(theta),
            color="#ffdd59",
            linestyle="--",
            linewidth=1.5,
        )
        axes[row_idx, 3].plot(xc, yc, "wo", markersize=5)
        axes[row_idx, 3].set_title(
            f"Concentric Regions ($M_{{in}}$ & $M_{{out}}$)\n$|M_{{in}}|={np.count_nonzero(prep.mask_in):,}$ px, $|M_{{out}}|={np.count_nonzero(prep.mask_out):,}$ px",
            fontsize=9.2,
        )
        axes[row_idx, 3].axis("off")

    plt.suptitle(
        "Comparison of General Preprocessing & Concentric Region Partitioning Across Flower Morphologies",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Exported Preprocessing Form 3 image to: {save_path}")


if __name__ == "__main__":
    out_dir = Path("outputs/figures")
    generate_preprocessing_algorithm_images(out_dir)

    path_anemone = PROJECT_ROOT / "dataset" / "Hoa hải quỳ" / "hoa_hai_quy_012.jpg"
    path_pansy = PROJECT_ROOT / "dataset" / "Hoa bướm" / "hoa_buom_036.jpg"
    path_sunflower = PROJECT_ROOT / "dataset" / "Hoa hướng dương" / "hoa_huong_duong_001.jpg"
    path_balloon = PROJECT_ROOT / "dataset" / "Hoa cát cánh" / "hoa_cat_canh_001.jpg"

    # Form 1: Minh họa chi tiết 4 bước tiền xử lý trên Hoa hải quỳ (Anemone - có vùng nhụy đen sẫm ở tâm)
    visualize_prep_form1_pipeline(
        image_path=path_anemone,
        flower_name="Anemone",
        save_path="outputs/figures/prep_form1_pipeline.png",
    )

    # Form 3: So sánh tiền xử lý trên 4 loài hoa có đặc điểm tâm/cánh khác biệt
    samples = [
        ("Sunflower (Large dark-brown disc)", path_sunflower),
        ("Anemone (Jet-black center mound)", path_anemone),
        ("Pansy (Dark inner petal blotches)", path_pansy),
        ("Balloon flower (5-pointed star contour)", path_balloon),
    ]
    visualize_prep_form3_comparison(
        sample_paths=samples,
        save_path="outputs/figures/prep_form3_species_comparison.png",
    )
