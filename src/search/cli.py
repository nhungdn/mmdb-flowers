# -*- coding: utf-8 -*-
"""
Giao diện dòng lệnh (CLI) tìm kiếm Top-5 ảnh bông hoa tương đồng nhất
và hiển thị chi tiết các kết quả trung gian (Mục 4b).

Ví dụ:
    python -m src.search.cli "path/to/new_flower.jpg"
    python -m src.search.cli "dataset/Hoa hải quỳ/hoa_hai_quy_012.jpg" --exclude-self --save-grid reports/top5.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.search.engine import FlowerSearchEngine, save_search_result_grid


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Tìm kiếm Top-5 ảnh hoa tương đồng nhất trong CSDL PostgreSQL + pgvector."
    )
    parser.add_argument("image", type=Path, help="Đường dẫn tới ảnh bông hoa đầu vào.")
    parser.add_argument("--top-k", type=int, default=5, help="Số lượng ảnh trả về (mặc định: 5).")
    parser.add_argument(
        "--exclude-self",
        action="store_true",
        help="Loại trừ ảnh trùng tên tệp nếu thử bằng ảnh có sẵn trong CSDL.",
    )
    parser.add_argument(
        "--save-grid",
        type=Path,
        default=None,
        help="Lưu hình minh họa Ảnh đầu vào + Top-5 kết quả ra tệp PNG.",
    )
    args = parser.parse_args()

    engine = FlowerSearchEngine()
    resp = engine.search(
        image_input=args.image,
        top_k=args.top_k,
        exclude_file_name=args.image.name if args.exclude_self else None,
    )

    inter = resp.intermediate
    c = inter.color_summary
    t = inter.texture_summary
    s = inter.shape_summary
    norms = inter.normalized_group_norms

    print("=" * 100)
    print(f"KẾT QUẢ TRUY VẤN TOP-{resp.top_k} ẢNH BÔNG HOA TƯƠNG ĐỒNG NHẤT")
    print("=" * 100)
    print(f"Ảnh đầu vào : {args.image} ({inter.original_width}x{inter.original_height} px)")
    print(
        f"Tiền xử lý  : A={inter.flower_area_px:,} px (M_in={inter.center_area_px:,}, "
        f"M_out={inter.petal_area_px:,}) | Trọng tâm={inter.centroid} | R_max={inter.r_max} px"
    )
    print(
        f"Thời gian   : Tổng {inter.total_ms:.1f} ms "
        f"(Tiền xử lý {inter.preprocess_ms:.1f} ms | Trích đặc trưng {inter.extract_ms:.1f} ms | "
        f"Truy vấn HNSW {inter.db_search_ms:.1f} ms)"
    )

    print("\n--- KẾT QUẢ TRUNG GIAN: GIÁ TRỊ ĐẶC TRƯNG TRÍCH RÚT (Mục 4b) ---")
    print(
        f"  [1] Màu sắc (41d)  : Sắc độ tâm={c['dominant_hue_center']} ({c['dominant_hue_center_ratio']:.4f}) | "
        f"Sắc độ cánh={c['dominant_hue_petal']} ({c['dominant_hue_petal_ratio']:.4f}) | "
        f"ΔE_in-out={c['color_contrast_in_out']:.4f}"
    )
    gi, go = t["glcm_in"], t["glcm_out"]
    print(
        f"  [2] Kết cấu (28d)  : LBP_bin9(tâm/cánh)=({t['lbp_in_nonuniform_bin9']}, {t['lbp_out_nonuniform_bin9']}) | "
        f"GLCM_in(C={gi['contrast']}, E={gi['energy']}, H={gi['homogeneity']}, Ent={gi['entropy']}) | "
        f"GLCM_out(C={go['contrast']}, E={go['energy']}, H={go['homogeneity']}, Ent={go['entropy']})"
    )
    print(
        f"  [3] Hình dạng (13d): C={s['circularity']}, S_shape={s['solidity']}, e={s['eccentricity']}, "
        f"N_peaks={s['petal_peaks']}, σ_d={s['radial_std']} | |F1..F4|={s['fourier_magnitudes'][:4]}"
    )
    print(
        f"  [4] Chuẩn hóa (82d): L2(Color)={norms['color']}, L2(Texture)={norms['texture']}, "
        f"L2(Shape)={norms['shape']}, L2(Total)={norms['total']}"
    )

    print("\n--- BẢNG TÍNH ĐỘ TƯƠNG ĐỒNG COSINE & XẾP HẠNG TOP-5 GIẢM DẦN ---")
    print(
        f"{'Top':>3}  {'Sim Màu':>8}  {'Sim KC':>8}  {'Sim HD':>8}  {'d_cos':>8}  "
        f"{'Tương đồng':>14}  {'Loài hoa (VI)':<23}  {'Tên tệp'}"
    )
    print("-" * 100)
    for h in resp.results:
        print(
            f"{h.rank:>3}  {h.color_similarity:>8.4f}  {h.texture_similarity:>8.4f}  "
            f"{h.shape_similarity:>8.4f}  {h.cosine_distance:>8.4f}  "
            f"{h.similarity:>6.4f} ({max(0.0, h.similarity) * 100:>4.1f}%)  "
            f"{h.name_vi:<23}  {h.file_name}"
        )
    print("=" * 100)

    if args.save_grid is not None:
        saved = save_search_result_grid(
            query_image=args.image,
            response=resp,
            out_path=args.save_grid,
            title=f"Top-{resp.top_k} ảnh hoa tương đồng nhất với {args.image.name}",
        )
        print(f"[OK] Đã lưu hình minh họa kết quả tại: {saved}")


if __name__ == "__main__":
    main()
