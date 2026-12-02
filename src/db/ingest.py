# -*- coding: utf-8 -*-
"""
Pipeline trích xuất đặc trưng song song cho toàn bộ bộ dữ liệu ảnh bông hoa (`dataset/`),
tính toán và lưu bộ chuẩn hóa `database/scaler.json` (Z-score từng chiều + L2 từng nhóm),
và nạp đồng bộ vào PostgreSQL + pgvector (3 bảng `species`, `images`, `image_features`).

Cách chạy:
    python -m src.db.ingest
    python -m src.db.ingest --workers 6 --dataset dataset --scaler database/scaler.json
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.db.config import (
    DATASET_DIR,
    PROJECT_ROOT,
    SCALER_PATH,
    SCHEMA_PATH,
    SPECIES_BY_FOLDER,
    SPECIES_CATALOG,
    DatabaseConfig,
)
from src.db.repository import FlowerDatabaseManager, ImageFeatureRecord
from src.feature_extractor import FeatureScaler, extract_all_features

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _extract_worker(
    task: Tuple[str, str, str],
) -> Tuple[str, str, str, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Hàm worker chạy trên từng tiến trình con để trích xuất 82 đặc trưng của 1 ảnh."""
    folder_name, abs_path_str, rel_path_str = task
    abs_path = Path(abs_path_str)
    feat = extract_all_features(abs_path)
    return (
        folder_name,
        abs_path.name,
        rel_path_str,
        feat.width,
        feat.height,
        feat.color_vec,
        feat.texture_vec,
        feat.shape_vec,
    )


def discover_dataset_images(
    dataset_dir: Path = DATASET_DIR,
    project_root: Path = PROJECT_ROOT,
) -> List[Tuple[str, str, str]]:
    """
    Quét toàn bộ 23 thư mục loài trong `dataset/` và trả về danh sách tuple:
    `(folder_name, abs_path_str, rel_path_posix)`.
    """
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {dataset_dir}")

    tasks: List[Tuple[str, str, str]] = []
    unknown_folders: List[str] = []

    for sub in sorted(dataset_dir.iterdir(), key=lambda p: p.name):
        if not sub.is_dir():
            continue
        if sub.name not in SPECIES_BY_FOLDER:
            unknown_folders.append(sub.name)
            continue

        for img_file in sorted(sub.iterdir(), key=lambda p: p.name):
            if not img_file.is_file():
                continue
            if img_file.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                rel_path = img_file.resolve().relative_to(project_root.resolve()).as_posix()
            except ValueError:
                rel_path = img_file.as_posix()
            tasks.append((sub.name, str(img_file.resolve()), rel_path))

    if unknown_folders:
        raise ValueError(
            f"Phát hiện thư mục loài chưa có trong SPECIES_CATALOG: {unknown_folders}"
        )
    return tasks


def run_ingestion(
    dataset_dir: Path = DATASET_DIR,
    scaler_path: Path = SCALER_PATH,
    schema_path: Path = SCHEMA_PATH,
    workers: int | None = None,
    config: DatabaseConfig | None = None,
) -> Dict[str, object]:
    """
    Thực thi trọn vẹn pipeline xây dựng CSDL đặc trưng:
      1. Khởi tạo lược đồ `database/schema.sql` & nạp 23 loài vào `species`
      2. Quét toàn bộ ảnh trong `dataset/` và trích xuất 82 đặc trưng song song
      3. Fit bộ chuẩn hóa `FeatureScaler` (Z-score + L2 từng nhóm) và lưu `database/scaler.json`
      4. Chuyển đổi toàn bộ vector sang `feature_vec(82)` cân bằng và nạp ACID vào PostgreSQL
    """
    t0 = time.perf_counter()
    db = FlowerDatabaseManager(config=config)

    print("[1/5] Khởi tạo lược đồ PostgreSQL + pgvector và danh mục 23 loài hoa...")
    db.init_schema(schema_path=schema_path)
    species_map = db.seed_species_catalog(SPECIES_CATALOG)
    print(f"      -> Đã sẵn sàng {len(species_map)} loài trong bảng `species`.")

    print(f"[2/5] Quét thư mục ảnh: {dataset_dir}")
    tasks = discover_dataset_images(dataset_dir=dataset_dir)
    total_images = len(tasks)
    if total_images == 0:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ nào trong {dataset_dir}.")
    print(f"      -> Phát hiện {total_images} ảnh hợp lệ thuộc 23 loài.")

    num_workers = workers or max(1, min(os.cpu_count() or 4, 8))
    print(f"[3/5] Trích xuất đặc trưng 82 chiều song song ({num_workers} tiến trình)...")
    t_ext = time.perf_counter()

    extracted_rows: List[
        Tuple[str, str, str, int, int, np.ndarray, np.ndarray, np.ndarray]
    ] = []

    if num_workers == 1:
        for idx, task in enumerate(tasks, start=1):
            extracted_rows.append(_extract_worker(task))
            if idx % 100 == 0 or idx == total_images:
                elapsed = time.perf_counter() - t_ext
                print(f"      -> Tiến độ: {idx}/{total_images} ảnh ({elapsed:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_extract_worker, task) for task in tasks]
            completed = 0
            for fut in as_completed(futures):
                extracted_rows.append(fut.result())
                completed += 1
                if completed % 150 == 0 or completed == total_images:
                    elapsed = time.perf_counter() - t_ext
                    print(f"      -> Tiến độ: {completed}/{total_images} ảnh ({elapsed:.1f}s)")

    # Sắp xếp cố định theo (folder_name, file_name) để image_id nhất quán giữa các lần chạy
    extracted_rows.sort(key=lambda r: (r[0], r[1]))
    extract_sec = time.perf_counter() - t_ext
    print(f"      -> Hoàn tất trích xuất {total_images} ảnh trong {extract_sec:.2f}s.")

    print(f"[4/5] Huấn luyện FeatureScaler (Z-score + L2 từng nhóm) và lưu `{scaler_path}`...")
    raw_matrix = np.vstack(
        [np.concatenate([r[5], r[6], r[7]]) for r in extracted_rows]
    )
    scaler = FeatureScaler.fit(raw_matrix, eps=1e-8)
    scaler.save(scaler_path)
    norm_matrix = scaler.transform_matrix(raw_matrix)

    # Kiểm tra chuẩn L2 của từng nhóm sau chuẩn hóa (kỳ vọng ≈ 1.0)
    c_norms = np.linalg.norm(norm_matrix[:, 0:41], axis=1)
    t_norms = np.linalg.norm(norm_matrix[:, 41:69], axis=1)
    s_norms = np.linalg.norm(norm_matrix[:, 69:82], axis=1)
    print(
        f"      -> Chuẩn L2 trung bình từng nhóm: "
        f"Color={c_norms.mean():.4f}, Texture={t_norms.mean():.4f}, Shape={s_norms.mean():.4f}"
    )

    print("[5/5] Nạp đồng bộ (ACID) vào bảng `images` và `image_features`...")
    t_db = time.perf_counter()
    records: List[ImageFeatureRecord] = []
    for idx, row in enumerate(extracted_rows):
        folder_name, file_name, rel_path, width, height, color_v, texture_v, shape_v = row
        spec = SPECIES_BY_FOLDER[folder_name]
        species_id = species_map[spec.name_vi]
        records.append(
            ImageFeatureRecord(
                species_id=species_id,
                file_name=file_name,
                file_path=rel_path,
                width=width,
                height=height,
                color_vec=color_v,
                texture_vec=texture_v,
                shape_vec=shape_v,
                feature_vec=norm_matrix[idx],
            )
        )

    ingested_count = db.bulk_upsert_records(records)
    db_sec = time.perf_counter() - t_db
    total_sec = time.perf_counter() - t0

    print(
        f"[OK] Đã nạp thành công {ingested_count} ảnh và vector đặc trưng vào PostgreSQL "
        f"(ghi DB: {db_sec:.2f}s, tổng thời gian: {total_sec:.2f}s)."
    )

    return {
        "species_count": len(species_map),
        "images_ingested": ingested_count,
        "extract_seconds": round(extract_sec, 2),
        "db_write_seconds": round(db_sec, 2),
        "total_seconds": round(total_sec, 2),
        "scaler_path": str(scaler_path),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Trích xuất 82 đặc trưng và nạp toàn bộ tập ảnh hoa vào PostgreSQL + pgvector."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_DIR,
        help="Đường dẫn thư mục dataset/ chứa 23 thư mục loài hoa.",
    )
    parser.add_argument(
        "--scaler",
        type=Path,
        default=SCALER_PATH,
        help="Đường dẫn lưu tệp tham số chuẩn hóa scaler.json.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=SCHEMA_PATH,
        help="Đường dẫn tệp DDL schema.sql.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Số tiến trình trích xuất song song (mặc định tự chọn theo CPU).",
    )
    args = parser.parse_args()

    run_ingestion(
        dataset_dir=args.dataset,
        scaler_path=args.scaler,
        schema_path=args.schema,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
