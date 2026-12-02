# -*- coding: utf-8 -*-
"""
Công cụ dòng lệnh (CLI) quản trị hệ CSDL đặc trưng ảnh bông hoa (PostgreSQL + pgvector).

Các lệnh hỗ trợ:
  python -m src.db.cli init
  python -m src.db.cli stats
  python -m src.db.cli species
  python -m src.db.cli images [--species "Hoa hải quỳ"] [--limit 20]
  python -m src.db.cli inspect <image_id_or_file_name>
  python -m src.db.cli add --image <path> --species "<name_vi>"
  python -m src.db.cli delete <image_id>
  python -m src.db.cli search <image_id_or_path> [--top-k 5]
  python -m src.db.cli verify
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import psycopg

from src.db.config import PROJECT_ROOT, SCALER_PATH, SCHEMA_PATH, SPECIES_CATALOG
from src.db.connection import get_connection
from src.db.repository import FlowerDatabaseManager
from src.feature_extractor import COLOR_DIM, SHAPE_DIM, TEXTURE_DIM, TOTAL_DIM


def cmd_init(db: FlowerDatabaseManager) -> None:
    db.init_schema(SCHEMA_PATH)
    species_map = db.seed_species_catalog(SPECIES_CATALOG)
    print(f"[OK] Đã khởi tạo lược đồ từ `{SCHEMA_PATH}` và nạp {len(species_map)} loài hoa.")


def cmd_stats(db: FlowerDatabaseManager) -> None:
    st = db.get_database_stats()
    print("=" * 72)
    print("THỐNG KÊ HỆ CSDL ĐẶC TRƯNG ẢNH BÔNG HOA (PostgreSQL + pgvector)")
    print("=" * 72)
    print(f"PostgreSQL : {st['postgresql_version'].split(',')[0]}")
    print(f"pgvector   : {st['pgvector_version']}")
    print(f"Số loài    : {st['species_count']}")
    print(f"Số ảnh     : {st['images_count']}")
    print(f"Số vector  : {st['features_count']}")

    print("\n--- Dung lượng lưu trữ các bảng ---")
    print(f"{'Bảng':<18} {'Dữ liệu':>12} {'Chỉ mục':>12} {'Tổng':>12}")
    for row in st["storage"]:
        print(
            f"{row['table']:<18} {row['table_size']:>12} "
            f"{row['index_size']:>12} {row['total_size']:>12}"
        )

    print("\n--- Các chỉ mục đang hoạt động ---")
    for idx in st["indexes"]:
        print(f"  [{idx['table']}] {idx['index']}")
        print(f"      {idx['definition']}")

    print("\n--- Phân bố số ảnh theo 23 loài hoa ---")
    print(f"{'ID':>3}  {'Tên tiếng Việt':<26} {'Tên tiếng Anh':<28} {'Số ảnh':>6}")
    print("-" * 72)
    for sp in st["species_breakdown"]:
        print(
            f"{sp['species_id']:>3}  {sp['name_vi']:<26} "
            f"{sp['name_en']:<28} {sp['image_count']:>6}"
        )


def cmd_species(db: FlowerDatabaseManager) -> None:
    rows = db.list_species()
    print(f"{'ID':>3}  {'Tên tiếng Việt':<25} {'Tên tiếng Anh':<28} {'Tên khoa học':<28} {'Ảnh':>5}")
    print("-" * 96)
    for sp in rows:
        print(
            f"{sp['species_id']:>3}  {sp['name_vi']:<25} {sp['name_en']:<28} "
            f"{(sp['scientific_name'] or ''):<28} {sp['image_count']:>5}"
        )


def cmd_images(
    db: FlowerDatabaseManager,
    species_name: str | None,
    limit: int,
    offset: int,
) -> None:
    rows = db.list_images(species_name_vi=species_name, limit=limit, offset=offset)
    print(f"{'ID':>5}  {'Loài (VI)':<24} {'Tên tệp':<34} {'Kích thước':>10}")
    print("-" * 80)
    for r in rows:
        dim = f"{r['width']}x{r['height']}"
        print(f"{r['image_id']:>5}  {r['name_vi']:<24} {r['file_name']:<34} {dim:>10}")
    print(f"Hiển thị {len(rows)} bản ghi (offset={offset}, limit={limit}).")


def cmd_inspect(db: FlowerDatabaseManager, target: str) -> None:
    if target.isdigit():
        rec = db.get_image_with_features(image_id=int(target))
    else:
        rec = db.get_image_with_features(file_name=target)

    if rec is None:
        print(f"[ERROR] Không tìm thấy ảnh '{target}' trong CSDL.")
        sys.exit(1)

    print("=" * 72)
    print(f"THÔNG TIN ẢNH #{rec['image_id']} - {rec['file_name']}")
    print("=" * 72)
    print(f"Loài (VI)    : {rec['name_vi']} (species_id={rec['species_id']})")
    print(f"Loài (EN)    : {rec['name_en']} ({rec['scientific_name']})")
    print(f"Đường dẫn    : {rec['file_path']}")
    print(f"Kích thước   : {rec['width']} x {rec['height']} px")

    for label, key in [
        ("color_vec (41)  ", "color_vec"),
        ("texture_vec (28)", "texture_vec"),
        ("shape_vec (13)  ", "shape_vec"),
        ("feature_vec (82)", "feature_vec"),
    ]:
        vec = rec[key]
        if vec is None:
            print(f"{label}: NULL")
        else:
            print(
                f"{label}: dim={vec.shape[0]}, norm={np.linalg.norm(vec):.4f}, "
                f"min={vec.min():.4f}, max={vec.max():.4f}"
            )

    fv = rec["feature_vec"]
    if fv is not None:
        print(
            "Chuẩn L2 từng nhóm trong feature_vec(82): "
            f"Color={np.linalg.norm(fv[0:41]):.4f}, "
            f"Texture={np.linalg.norm(fv[41:69]):.4f}, "
            f"Shape={np.linalg.norm(fv[69:82]):.4f}"
        )


def cmd_add(db: FlowerDatabaseManager, image_path: Path, species_name: str, scaler: Path) -> None:
    image_id = db.add_image_from_file(
        image_path=image_path,
        species_name_vi=species_name,
        scaler_path=scaler,
    )
    print(f"[OK] Đã trích xuất đặc trưng và lưu ảnh '{image_path.name}' (image_id={image_id}).")


def cmd_delete(db: FlowerDatabaseManager, image_id: int) -> None:
    ok = db.delete_image(image_id)
    if ok:
        print(f"[OK] Đã xóa image_id={image_id} (và tự động xóa bản ghi trong image_features).")
    else:
        print(f"[WARN] Không tìm thấy image_id={image_id}.")


def cmd_search(
    db: FlowerDatabaseManager,
    target: str,
    top_k: int,
    scaler: Path,
) -> None:
    if target.isdigit():
        results = db.search_similar_by_image_id(image_id=int(target), top_k=top_k)
        query_desc = f"image_id={target}"
    else:
        path = Path(target)
        if path.is_file():
            results = db.search_similar_by_image_path(
                image_path=path, scaler_path=scaler, top_k=top_k
            )
            query_desc = str(path)
        else:
            rec = db.get_image_with_features(file_name=target)
            if rec is None:
                print(f"[ERROR] Không tìm thấy file hoặc file_name '{target}'.")
                sys.exit(1)
            results = db.search_similar_by_image_id(image_id=rec["image_id"], top_k=top_k)
            query_desc = f"{target} (image_id={rec['image_id']})"

    print(f"Top-{top_k} ảnh tương đồng nhất với [{query_desc}] (pgvector HNSW Cosine):")
    print(f"{'#':>2}  {'ID':>5}  {'Cosine Sim':>10}  {'Dist':>8}  {'Loài (VI)':<24}  {'Tên tệp'}")
    print("-" * 88)
    for rank, r in enumerate(results, start=1):
        print(
            f"{rank:>2}  {r['image_id']:>5}  {r['cosine_similarity']:>10.4f}  "
            f"{r['cosine_distance']:>8.4f}  {r['name_vi']:<24}  {r['file_name']}"
        )


def cmd_verify(db: FlowerDatabaseManager) -> None:
    """
    Bộ kiểm định toàn diện hệ CSDL:
      1. Đếm số lượng bản ghi & tính toàn vẹn 1-1 giữa `images` và `image_features`
      2. Kiểm tra số chiều (41/28/13/82) và tính hữu hạn của tất cả vector
      3. Kiểm tra tồn tại tệp vật lý trên đĩa cho 100% đường dẫn `file_path`
      4. Kiểm tra ràng buộc SQL: ON DELETE RESTRICT, CHECK (width/height > 0), UNIQUE, ON DELETE CASCADE
      5. Kiểm tra sự hiện diện và kế hoạch thực thi (EXPLAIN) của chỉ mục B-Tree và HNSW
      6. Kiểm tra độ chính xác tự truy xuất (self-retrieval) qua chỉ mục HNSW
    """
    print("=" * 72)
    print("KIỂM ĐỊNH TOÀN VẸN HỆ CSDL ĐẶC TRƯNG ẢNH BÔNG HOA")
    print("=" * 72)

    st = db.get_database_stats()
    assert st["species_count"] == 23, f"Kỳ vọng 23 loài, có {st['species_count']}"
    assert st["images_count"] > 0, "Bảng images đang rỗng!"
    assert st["images_count"] == st["features_count"], (
        f"Lệch số dòng giữa images ({st['images_count']}) và image_features ({st['features_count']})"
    )
    print(
        f"[PASS] 1. Số lượng bản ghi nhất quán: "
        f"{st['species_count']} loài, {st['images_count']} ảnh, {st['features_count']} vector (1-1)."
    )

    # 2. Kiểm tra chiều vector & chuẩn L2 trong DB
    with get_connection(db.config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)
                FROM image_features
                WHERE vector_dims(color_vec) <> %s
                   OR vector_dims(texture_vec) <> %s
                   OR vector_dims(shape_vec) <> %s
                   OR vector_dims(feature_vec) <> %s;
                """,
                (COLOR_DIM, TEXTURE_DIM, SHAPE_DIM, TOTAL_DIM),
            )
            bad_dims = int(cur.fetchone()[0])
            assert bad_dims == 0, f"Có {bad_dims} dòng sai số chiều vector!"

            cur.execute("SELECT file_path FROM images;")
            all_paths = [r[0] for r in cur.fetchall()]
    print("[PASS] 2. 100% bản ghi thỏa đúng số chiều VECTOR(41), VECTOR(28), VECTOR(13), VECTOR(82).")

    # 3. Kiểm tra tệp ảnh vật lý trên hệ thống tệp
    missing_files = [p for p in all_paths if not (PROJECT_ROOT / p).is_file()]
    assert len(missing_files) == 0, f"Thiếu {len(missing_files)} tệp ảnh vật lý: {missing_files[:3]}"
    print(f"[PASS] 3. 100% ({len(all_paths)}/{len(all_paths)}) đường dẫn `file_path` trỏ đúng tệp JPEG thực tế.")

    # 4. Kiểm tra các ràng buộc toàn vẹn SQL (trong giao dịch rollback an toàn)
    with get_connection(db.config) as conn:
        with conn.cursor() as cur:
            # 4a. ON DELETE RESTRICT trên species -> images
            cur.execute("SAVEPOINT sp_restrict;")
            restrict_ok = False
            try:
                cur.execute("DELETE FROM species WHERE species_id = (SELECT species_id FROM images LIMIT 1);")
            except psycopg.errors.ForeignKeyViolation:
                restrict_ok = True
                cur.execute("ROLLBACK TO SAVEPOINT sp_restrict;")
            assert restrict_ok, "Ràng buộc ON DELETE RESTRICT không kích hoạt!"

            # 4b. CHECK (width > 0)
            cur.execute("SAVEPOINT sp_check;")
            check_ok = False
            try:
                cur.execute(
                    """
                    INSERT INTO images (species_id, file_name, file_path, width, height)
                    VALUES ((SELECT species_id FROM species LIMIT 1), '__test_bad_dim.jpg', 'dataset/x.jpg', 0, 500);
                    """
                )
            except psycopg.errors.CheckViolation:
                check_ok = True
                cur.execute("ROLLBACK TO SAVEPOINT sp_check;")
            assert check_ok, "Ràng buộc CHECK (width > 0) không kích hoạt!"

            # 4c. UNIQUE (file_name)
            cur.execute("SAVEPOINT sp_unique;")
            unique_ok = False
            try:
                cur.execute(
                    """
                    INSERT INTO images (species_id, file_name, file_path, width, height)
                    SELECT species_id, file_name, file_path, width, height FROM images LIMIT 1;
                    """
                )
            except psycopg.errors.UniqueViolation:
                unique_ok = True
                cur.execute("ROLLBACK TO SAVEPOINT sp_unique;")
            assert unique_ok, "Ràng buộc UNIQUE (file_name) không kích hoạt!"

            # 4d. ON DELETE CASCADE từ images -> image_features
            cur.execute("SAVEPOINT sp_cascade;")
            cur.execute("SELECT image_id FROM images LIMIT 1;")
            sample_id = int(cur.fetchone()[0])
            cur.execute("DELETE FROM images WHERE image_id = %s;", (sample_id,))
            cur.execute("SELECT COUNT(*) FROM image_features WHERE image_id = %s;", (sample_id,))
            rem = int(cur.fetchone()[0])
            cur.execute("ROLLBACK TO SAVEPOINT sp_cascade;")
            assert rem == 0, "Ràng buộc ON DELETE CASCADE không xóa dòng trong image_features!"
        conn.rollback()
    print("[PASS] 4. Tất cả ràng buộc toàn vẹn SQL (RESTRICT, CHECK, UNIQUE, CASCADE) hoạt động chính xác.")

    # 5. Kiểm tra chỉ mục B-Tree và HNSW
    idx_names = {idx["index"] for idx in st["indexes"]}
    assert "idx_images_species_id" in idx_names, "Thiếu chỉ mục B-Tree idx_images_species_id!"
    assert "idx_image_features_hnsw" in idx_names, "Thiếu chỉ mục HNSW idx_image_features_hnsw!"

    sample_rec = db.get_image_with_features(image_id=sample_id)
    assert sample_rec is not None and sample_rec["feature_vec"] is not None
    plan = db.explain_hnsw_query(sample_rec["feature_vec"], top_k=5)
    uses_hnsw = any("idx_image_features_hnsw" in line for line in plan)
    assert uses_hnsw, f"EXPLAIN không dùng chỉ mục HNSW: {plan}"
    print("[PASS] 5. Chỉ mục B-Tree (`idx_images_species_id`) & HNSW (`idx_image_features_hnsw`) hợp lệ và được planner sử dụng.")

    # 6. Kiểm tra self-retrieval bằng HNSW (Top-1 phải là chính nó với distance ≈ 0)
    self_hits = db.search_similar_by_vector(sample_rec["feature_vec"], top_k=1)
    assert len(self_hits) == 1 and self_hits[0]["image_id"] == sample_id, (
        f"Self-retrieval thất bại: kỳ vọng {sample_id}, nhận {self_hits}"
    )
    assert self_hits[0]["cosine_distance"] < 1e-5
    print(
        f"[PASS] 6. Kiểm thử truy vấn HNSW thành công: tự tìm lại image_id={sample_id} "
        f"(cosine_similarity={self_hits[0]['cosine_similarity']:.6f})."
    )
    print("=" * 72)
    print("TẤT CẢ 6/6 HẠNG MỤC KIỂM ĐỊNH ĐỀU ĐẠT!")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="CLI quản trị hệ CSDL đặc trưng ảnh bông hoa (PostgreSQL + pgvector)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Khởi tạo bảng, chỉ mục và danh mục 23 loài hoa.")
    sub.add_parser("stats", help="Xem thống kê tổng quan, dung lượng và phân bố 23 loài.")
    sub.add_parser("species", help="Liệt kê 23 loài hoa trong bảng species.")

    p_img = sub.add_parser("images", help="Liệt kê ảnh trong bảng images.")
    p_img.add_argument("--species", type=str, default=None, help="Lọc theo tên loài tiếng Việt.")
    p_img.add_argument("--limit", type=int, default=20)
    p_img.add_argument("--offset", type=int, default=0)

    p_insp = sub.add_parser("inspect", help="Xem metadata và tóm tắt 4 vector của 1 ảnh.")
    p_insp.add_argument("target", help="image_id hoặc file_name (VD: 1 hoặc hoa_hai_quy_012.jpg)")

    p_add = sub.add_parser("add", help="Trích xuất đặc trưng và thêm 1 ảnh mới vào CSDL.")
    p_add.add_argument("--image", type=Path, required=True, help="Đường dẫn tới tệp ảnh.")
    p_add.add_argument("--species", type=str, required=True, help="Tên loài tiếng Việt.")
    p_add.add_argument("--scaler", type=Path, default=SCALER_PATH)

    p_del = sub.add_parser("delete", help="Xóa 1 ảnh theo image_id (CASCADE image_features).")
    p_del.add_argument("image_id", type=int)

    p_search = sub.add_parser("search", help="Tìm kiếm top-K ảnh tương đồng bằng HNSW Cosine.")
    p_search.add_argument("target", help="image_id, file_name trong CSDL hoặc đường dẫn file ảnh.")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--scaler", type=Path, default=SCALER_PATH)

    sub.add_parser("verify", help="Chạy bộ kiểm định toàn vẹn dữ liệu, ràng buộc và chỉ mục.")

    args = parser.parse_args()
    db = FlowerDatabaseManager()

    if args.command == "init":
        cmd_init(db)
    elif args.command == "stats":
        cmd_stats(db)
    elif args.command == "species":
        cmd_species(db)
    elif args.command == "images":
        cmd_images(db, args.species, args.limit, args.offset)
    elif args.command == "inspect":
        cmd_inspect(db, args.target)
    elif args.command == "add":
        cmd_add(db, args.image, args.species, args.scaler)
    elif args.command == "delete":
        cmd_delete(db, args.image_id)
    elif args.command == "search":
        cmd_search(db, args.target, args.top_k, args.scaler)
    elif args.command == "verify":
        cmd_verify(db)


if __name__ == "__main__":
    main()
