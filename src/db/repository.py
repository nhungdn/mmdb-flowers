# -*- coding: utf-8 -*-
"""
Tầng quản trị dữ liệu (Repository / DAO) cho hệ CSDL đặc trưng ảnh bông hoa.

Cung cấp đầy đủ nghiệp vụ quản trị trên 3 bảng (`species`, `images`, `image_features`):
  - Quản lý danh mục loài hoa (seed, upsert, truy vấn, xóa với ràng buộc ON DELETE RESTRICT).
  - Quản lý ảnh và vector đặc trưng theo giao dịch ACID (insert/upsert đơn lẻ, nạp hàng loạt,
    thêm trực tiếp từ file ảnh mới, cập nhật loài, xóa ảnh với ON DELETE CASCADE).
  - Thống kê hệ CSDL và kiểm định toàn vẹn dữ liệu, ràng buộc, kích thước vector và chỉ mục.
  - Truy vấn tìm kiếm tương đồng vector qua chỉ mục HNSW (`vector_cosine_ops`, toán tử `<=>`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from pgvector import Vector

from src.db.config import (
    PROJECT_ROOT,
    SCALER_PATH,
    SCHEMA_PATH,
    SPECIES_CATALOG,
    DatabaseConfig,
    SpeciesSpec,
)
from src.db.connection import apply_schema, get_connection
from src.feature_extractor import (
    COLOR_DIM,
    SHAPE_DIM,
    TEXTURE_DIM,
    TOTAL_DIM,
    FeatureScaler,
    extract_all_features,
)


@dataclass
class ImageFeatureRecord:
    """Bản ghi đầy đủ để nạp vào hai bảng `images` và `image_features`."""
    species_id: int
    file_name: str
    file_path: str
    width: int
    height: int
    color_vec: np.ndarray    # (41,)
    texture_vec: np.ndarray  # (28,)
    shape_vec: np.ndarray    # (13,)
    feature_vec: np.ndarray  # (82,)


def _to_pgvector(arr: np.ndarray, expected_dim: int, name: str) -> Vector:
    vec = np.asarray(arr, dtype=np.float32).reshape(-1)
    if vec.shape != (expected_dim,):
        raise ValueError(f"{name} phải có {expected_dim} chiều, nhận {vec.shape}.")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} chứa giá trị không hợp lệ (NaN/Inf).")
    return Vector(vec)


def _from_pgvector(val: Any) -> Optional[np.ndarray]:
    if val is None:
        return None
    if isinstance(val, Vector):
        return np.asarray(val.to_numpy(), dtype=np.float32)
    return np.asarray(val, dtype=np.float32)


class FlowerDatabaseManager:
    """Lớp quản trị tập trung cho hệ CSDL đặc trưng ảnh hoa trên PostgreSQL + pgvector."""

    def __init__(self, config: Optional[DatabaseConfig] = None) -> None:
        self.config = config or DatabaseConfig.from_env()

    # ------------------------------------------------------------------
    # Khởi tạo lược đồ & Danh mục loài hoa (species)
    # ------------------------------------------------------------------

    def init_schema(self, schema_path: Path = SCHEMA_PATH) -> None:
        """Áp dụng tệp DDL `schema.sql` (tạo extension, 3 bảng và 2 chỉ mục)."""
        apply_schema(config=self.config, schema_path=schema_path)

    def seed_species_catalog(
        self, catalog: Sequence[SpeciesSpec] = SPECIES_CATALOG
    ) -> Dict[str, int]:
        """
        Nạp hoặc cập nhật danh mục chuẩn 23 loài hoa vào bảng `species`.
        Trả về ánh xạ `{name_vi: species_id}`.
        """
        mapping: Dict[str, int] = {}
        sql = """
            INSERT INTO species (name_vi, name_en, scientific_name)
            VALUES (%s, %s, %s)
            ON CONFLICT (name_vi) DO UPDATE
                SET name_en = EXCLUDED.name_en,
                    scientific_name = EXCLUDED.scientific_name
            RETURNING species_id;
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                for spec in catalog:
                    cur.execute(sql, (spec.name_vi, spec.name_en, spec.scientific_name))
                    row = cur.fetchone()
                    assert row is not None
                    mapping[spec.name_vi] = int(row[0])
            conn.commit()
        return mapping

    def upsert_species(
        self, name_vi: str, name_en: str, scientific_name: Optional[str] = None
    ) -> int:
        """Thêm mới hoặc cập nhật một loài hoa trong bảng `species`."""
        sql = """
            INSERT INTO species (name_vi, name_en, scientific_name)
            VALUES (%s, %s, %s)
            ON CONFLICT (name_vi) DO UPDATE
                SET name_en = EXCLUDED.name_en,
                    scientific_name = EXCLUDED.scientific_name
            RETURNING species_id;
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (name_vi, name_en, scientific_name))
                row = cur.fetchone()
                assert row is not None
                species_id = int(row[0])
            conn.commit()
        return species_id

    def get_species_by_name_vi(self, name_vi: str) -> Optional[Dict[str, Any]]:
        sql = """
            SELECT species_id, name_vi, name_en, scientific_name
            FROM species
            WHERE name_vi = %s;
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (name_vi,))
                row = cur.fetchone()
        if row is None:
            return None
        return {
            "species_id": int(row[0]),
            "name_vi": row[1],
            "name_en": row[2],
            "scientific_name": row[3],
        }

    def list_species(self) -> List[Dict[str, Any]]:
        """Liệt kê toàn bộ danh mục loài hoa kèm số lượng ảnh hiện có."""
        sql = """
            SELECT s.species_id, s.name_vi, s.name_en, s.scientific_name,
                   COUNT(i.image_id) AS image_count
            FROM species s
            LEFT JOIN images i ON i.species_id = s.species_id
            GROUP BY s.species_id, s.name_vi, s.name_en, s.scientific_name
            ORDER BY s.species_id ASC;
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
        return [
            {
                "species_id": int(r[0]),
                "name_vi": r[1],
                "name_en": r[2],
                "scientific_name": r[3],
                "image_count": int(r[4]),
            }
            for r in rows
        ]

    def delete_species(self, species_id: int) -> bool:
        """
        Xóa loài hoa theo `species_id`.
        Sẽ phát sinh lỗi ForeignKeyViolation nếu loài vẫn còn ảnh (ON DELETE RESTRICT).
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM species WHERE species_id = %s;", (species_id,))
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    # ------------------------------------------------------------------
    # Quản trị Ảnh & Vector đặc trưng (images + image_features)
    # ------------------------------------------------------------------

    def upsert_image_with_features(self, record: ImageFeatureRecord) -> int:
        """
        Thêm mới hoặc cập nhật đồng bộ 1 ảnh vào bảng `images` và vector đặc trưng
        vào bảng `image_features` trong cùng một giao dịch ACID.
        """
        color_v = _to_pgvector(record.color_vec, COLOR_DIM, "color_vec")
        texture_v = _to_pgvector(record.texture_vec, TEXTURE_DIM, "texture_vec")
        shape_v = _to_pgvector(record.shape_vec, SHAPE_DIM, "shape_vec")
        feature_v = _to_pgvector(record.feature_vec, TOTAL_DIM, "feature_vec")

        sql_img = """
            INSERT INTO images (species_id, file_name, file_path, width, height)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (file_name) DO UPDATE
                SET species_id = EXCLUDED.species_id,
                    file_path = EXCLUDED.file_path,
                    width = EXCLUDED.width,
                    height = EXCLUDED.height
            RETURNING image_id;
        """
        sql_feat = """
            INSERT INTO image_features (image_id, color_vec, texture_vec, shape_vec, feature_vec)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (image_id) DO UPDATE
                SET color_vec = EXCLUDED.color_vec,
                    texture_vec = EXCLUDED.texture_vec,
                    shape_vec = EXCLUDED.shape_vec,
                    feature_vec = EXCLUDED.feature_vec;
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql_img,
                    (
                        record.species_id,
                        record.file_name,
                        record.file_path,
                        record.width,
                        record.height,
                    ),
                )
                row = cur.fetchone()
                assert row is not None
                image_id = int(row[0])
                cur.execute(
                    sql_feat,
                    (image_id, color_v, texture_v, shape_v, feature_v),
                )
            conn.commit()
        return image_id

    def bulk_upsert_records(self, records: Iterable[ImageFeatureRecord]) -> int:
        """
        Nạp hàng loạt danh sách ảnh và đặc trưng vào `images` + `image_features`
        trong cùng một giao dịch ACID duy nhất.
        """
        sql_img = """
            INSERT INTO images (species_id, file_name, file_path, width, height)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (file_name) DO UPDATE
                SET species_id = EXCLUDED.species_id,
                    file_path = EXCLUDED.file_path,
                    width = EXCLUDED.width,
                    height = EXCLUDED.height
            RETURNING image_id;
        """
        sql_feat = """
            INSERT INTO image_features (image_id, color_vec, texture_vec, shape_vec, feature_vec)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (image_id) DO UPDATE
                SET color_vec = EXCLUDED.color_vec,
                    texture_vec = EXCLUDED.texture_vec,
                    shape_vec = EXCLUDED.shape_vec,
                    feature_vec = EXCLUDED.feature_vec;
        """
        count = 0
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                for rec in records:
                    color_v = _to_pgvector(rec.color_vec, COLOR_DIM, "color_vec")
                    texture_v = _to_pgvector(rec.texture_vec, TEXTURE_DIM, "texture_vec")
                    shape_v = _to_pgvector(rec.shape_vec, SHAPE_DIM, "shape_vec")
                    feature_v = _to_pgvector(rec.feature_vec, TOTAL_DIM, "feature_vec")

                    cur.execute(
                        sql_img,
                        (rec.species_id, rec.file_name, rec.file_path, rec.width, rec.height),
                    )
                    row = cur.fetchone()
                    assert row is not None
                    image_id = int(row[0])

                    cur.execute(sql_feat, (image_id, color_v, texture_v, shape_v, feature_v))
                    count += 1
            conn.commit()
        return count

    def add_image_from_file(
        self,
        image_path: Union[str, Path],
        species_name_vi: str,
        scaler_path: Path = SCALER_PATH,
        project_root: Path = PROJECT_ROOT,
    ) -> int:
        """
        Quy trình khép kín thêm 1 ảnh mới vào CSDL:
        1. Tra cứu loài hoa trong bảng `species`
        2. Trích xuất 82 đặc trưng (Color 41 + Texture 28 + Shape 13)
        3. Chuẩn hóa bằng `scaler.json` (Z-score + L2 từng nhóm)
        4. Lưu nguyên tử (ACID) vào `images` và `image_features`
        """
        species = self.get_species_by_name_vi(species_name_vi)
        if species is None:
            raise ValueError(f"Không tìm thấy loài hoa '{species_name_vi}' trong bảng species.")

        abs_path = Path(image_path).resolve()
        if not abs_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file ảnh: {abs_path}")

        try:
            rel_path = abs_path.relative_to(project_root.resolve()).as_posix()
        except ValueError:
            rel_path = abs_path.as_posix()

        extracted = extract_all_features(abs_path)
        scaler = FeatureScaler.load(scaler_path)
        norm_feature_vec = scaler.transform_raw(extracted.raw_feature_vec)

        record = ImageFeatureRecord(
            species_id=species["species_id"],
            file_name=abs_path.name,
            file_path=rel_path,
            width=extracted.width,
            height=extracted.height,
            color_vec=extracted.color_vec,
            texture_vec=extracted.texture_vec,
            shape_vec=extracted.shape_vec,
            feature_vec=norm_feature_vec,
        )
        return self.upsert_image_with_features(record)

    def get_image_with_features(
        self,
        image_id: Optional[int] = None,
        file_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Lấy thông tin chi tiết ảnh, tên loài và cả 4 vector đặc trưng."""
        if image_id is None and file_name is None:
            raise ValueError("Cần cung cấp `image_id` hoặc `file_name`.")

        where_clause = "i.image_id = %s" if image_id is not None else "i.file_name = %s"
        param: Any = image_id if image_id is not None else file_name

        sql = f"""
            SELECT i.image_id, i.species_id, s.name_vi, s.name_en, s.scientific_name,
                   i.file_name, i.file_path, i.width, i.height,
                   f.color_vec, f.texture_vec, f.shape_vec, f.feature_vec
            FROM images i
            JOIN species s ON s.species_id = i.species_id
            LEFT JOIN image_features f ON f.image_id = i.image_id
            WHERE {where_clause};
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (param,))
                row = cur.fetchone()
        if row is None:
            return None

        return {
            "image_id": int(row[0]),
            "species_id": int(row[1]),
            "name_vi": row[2],
            "name_en": row[3],
            "scientific_name": row[4],
            "file_name": row[5],
            "file_path": row[6],
            "width": int(row[7]),
            "height": int(row[8]),
            "color_vec": _from_pgvector(row[9]),
            "texture_vec": _from_pgvector(row[10]),
            "shape_vec": _from_pgvector(row[11]),
            "feature_vec": _from_pgvector(row[12]),
        }

    def list_images(
        self,
        species_id: Optional[int] = None,
        species_name_vi: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Liệt kê ảnh trong CSDL, hỗ trợ lọc theo loài hoa (sử dụng chỉ mục B-Tree)."""
        conditions: List[str] = []
        params: List[Any] = []
        if species_id is not None:
            conditions.append("i.species_id = %s")
            params.append(species_id)
        if species_name_vi is not None:
            conditions.append("s.name_vi = %s")
            params.append(species_name_vi)

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"""
            SELECT i.image_id, i.species_id, s.name_vi, s.name_en,
                   i.file_name, i.file_path, i.width, i.height
            FROM images i
            JOIN species s ON s.species_id = i.species_id
            {where_sql}
            ORDER BY i.image_id ASC
            LIMIT %s OFFSET %s;
        """
        params.extend([limit, offset])

        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
        return [
            {
                "image_id": int(r[0]),
                "species_id": int(r[1]),
                "name_vi": r[2],
                "name_en": r[3],
                "file_name": r[4],
                "file_path": r[5],
                "width": int(r[6]),
                "height": int(r[7]),
            }
            for r in rows
        ]

    def update_image_species(self, image_id: int, new_species_id: int) -> bool:
        """Cập nhật loài hoa cho một ảnh hiện có."""
        sql = "UPDATE images SET species_id = %s WHERE image_id = %s;"
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (new_species_id, image_id))
                updated = cur.rowcount > 0
            conn.commit()
        return updated

    def delete_image(self, image_id: int) -> bool:
        """
        Xóa một ảnh khỏi bảng `images`.
        Bản ghi vector tương ứng trong `image_features` sẽ tự động bị xóa (ON DELETE CASCADE).
        """
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM images WHERE image_id = %s;", (image_id,))
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted

    # ------------------------------------------------------------------
    # Truy vấn tìm kiếm tương đồng vector qua HNSW (vector_cosine_ops)
    # ------------------------------------------------------------------

    def search_similar_by_vector(
        self,
        query_feature_vec: np.ndarray,
        top_k: int = 5,
        species_id: Optional[int] = None,
        exclude_image_id: Optional[int] = None,
        exclude_file_name: Optional[str] = None,
        ef_search: int = 64,
        return_vectors: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Tìm top-K ảnh gần nhất theo khoảng cách Cosine (`<=>`) trên cột `feature_vec(82)`
        được lập chỉ mục HNSW (`idx_image_features_hnsw`).
        """
        q_vec = _to_pgvector(query_feature_vec, TOTAL_DIM, "query_feature_vec")

        conditions: List[str] = []
        filter_params: List[Any] = []
        if species_id is not None:
            conditions.append("i.species_id = %s")
            filter_params.append(species_id)
        if exclude_image_id is not None:
            conditions.append("i.image_id <> %s")
            filter_params.append(exclude_image_id)
        if exclude_file_name is not None:
            conditions.append("i.file_name <> %s")
            filter_params.append(exclude_file_name)

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        extra_cols = ", f.feature_vec" if return_vectors else ""
        sql = f"""
            SELECT i.image_id, i.species_id, s.name_vi, s.name_en, s.scientific_name,
                   i.file_name, i.file_path, i.width, i.height,
                   (f.feature_vec <=> %s) AS cosine_distance,
                   (1.0 - (f.feature_vec <=> %s)) AS cosine_similarity
                   {extra_cols}
            FROM image_features f
            JOIN images i ON i.image_id = f.image_id
            JOIN species s ON s.species_id = i.species_id
            {where_sql}
            ORDER BY f.feature_vec <=> %s ASC
            LIMIT %s;
        """
        params: List[Any] = [q_vec, q_vec] + filter_params + [q_vec, int(top_k)]

        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()

        results: List[Dict[str, Any]] = []
        for r in rows:
            item: Dict[str, Any] = {
                "image_id": int(r[0]),
                "species_id": int(r[1]),
                "name_vi": r[2],
                "name_en": r[3],
                "scientific_name": r[4],
                "file_name": r[5],
                "file_path": r[6],
                "width": int(r[7]),
                "height": int(r[8]),
                "cosine_distance": float(r[9]),
                "cosine_similarity": float(r[10]),
            }
            if return_vectors:
                item["feature_vec"] = _from_pgvector(r[11])
            results.append(item)
        return results

    def search_similar_by_image_id(
        self,
        image_id: int,
        top_k: int = 5,
        exclude_self: bool = True,
        ef_search: int = 64,
    ) -> List[Dict[str, Any]]:
        """Tìm top-K ảnh tương đồng nhất với một ảnh đã có trong CSDL."""
        rec = self.get_image_with_features(image_id=image_id)
        if rec is None or rec["feature_vec"] is None:
            raise ValueError(f"Không tìm thấy vector đặc trưng cho image_id={image_id}.")
        return self.search_similar_by_vector(
            query_feature_vec=rec["feature_vec"],
            top_k=top_k,
            exclude_image_id=image_id if exclude_self else None,
            ef_search=ef_search,
        )

    def search_similar_by_image_path(
        self,
        image_path: Union[str, Path],
        scaler_path: Path = SCALER_PATH,
        top_k: int = 5,
        ef_search: int = 64,
    ) -> List[Dict[str, Any]]:
        """Trích xuất đặc trưng 1 ảnh bất kỳ, chuẩn hóa qua `scaler.json` và truy vấn HNSW."""
        extracted = extract_all_features(image_path)
        scaler = FeatureScaler.load(scaler_path)
        q_vec = scaler.transform_raw(extracted.raw_feature_vec)
        return self.search_similar_by_vector(
            query_feature_vec=q_vec,
            top_k=top_k,
            ef_search=ef_search,
        )

    # ------------------------------------------------------------------
    # Thống kê & Kiểm định hệ CSDL
    # ------------------------------------------------------------------

    def get_database_stats(self) -> Dict[str, Any]:
        """Tổng hợp thông tin thống kê, dung lượng bảng và danh sách chỉ mục trong CSDL."""
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT version();")
                pg_version = cur.fetchone()[0]

                cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                row = cur.fetchone()
                pgvector_version = row[0] if row else None

                cur.execute("SELECT COUNT(*) FROM species;")
                species_count = int(cur.fetchone()[0])

                cur.execute("SELECT COUNT(*) FROM images;")
                images_count = int(cur.fetchone()[0])

                cur.execute("SELECT COUNT(*) FROM image_features;")
                features_count = int(cur.fetchone()[0])

                cur.execute(
                    """
                    SELECT relname,
                           pg_size_pretty(pg_relation_size(relid)) AS table_size,
                           pg_size_pretty(pg_indexes_size(relid)) AS index_size,
                           pg_size_pretty(pg_total_relation_size(relid)) AS total_size
                    FROM pg_catalog.pg_statio_user_tables
                    WHERE relname IN ('species', 'images', 'image_features')
                    ORDER BY relname;
                    """
                )
                storage = [
                    {
                        "table": r[0],
                        "table_size": r[1],
                        "index_size": r[2],
                        "total_size": r[3],
                    }
                    for r in cur.fetchall()
                ]

                cur.execute(
                    """
                    SELECT tablename, indexname, indexdef
                    FROM pg_indexes
                    WHERE schemaname = 'public'
                      AND tablename IN ('species', 'images', 'image_features')
                    ORDER BY tablename, indexname;
                    """
                )
                indexes = [
                    {"table": r[0], "index": r[1], "definition": r[2]}
                    for r in cur.fetchall()
                ]

        return {
            "postgresql_version": pg_version,
            "pgvector_version": pgvector_version,
            "species_count": species_count,
            "images_count": images_count,
            "features_count": features_count,
            "storage": storage,
            "indexes": indexes,
            "species_breakdown": self.list_species(),
        }

    def explain_hnsw_query(self, sample_vec: np.ndarray, top_k: int = 5) -> List[str]:
        """Kiểm tra kế hoạch thực thi (EXPLAIN) truy vấn tìm kiếm HNSW trên `feature_vec`."""
        q_vec = _to_pgvector(sample_vec, TOTAL_DIM, "sample_vec")
        with get_connection(self.config) as conn:
            with conn.cursor() as cur:
                # Ép tắt seqscan trong phiên kiểm thử để xác nhận planner nhận chỉ mục HNSW
                cur.execute("SET LOCAL enable_seqscan = off;")
                cur.execute(
                    """
                    EXPLAIN
                    SELECT image_id, feature_vec <=> %s AS dist
                    FROM image_features
                    ORDER BY feature_vec <=> %s
                    LIMIT %s;
                    """,
                    (q_vec, q_vec, int(top_k)),
                )
                plan_lines = [r[0] for r in cur.fetchall()]
        return plan_lines
