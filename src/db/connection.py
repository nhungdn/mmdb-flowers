# -*- coding: utf-8 -*-
"""
Module quản lý kết nối PostgreSQL + pgvector và khởi tạo lược đồ CSDL (DDL).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import psycopg
from pgvector.psycopg import register_vector

from src.db.config import SCHEMA_PATH, DatabaseConfig


@contextmanager
def get_connection(
    config: Optional[DatabaseConfig] = None,
    register_pgvector: bool = True,
) -> Iterator[psycopg.Connection]:
    """
    Mở kết nối tới PostgreSQL, tự động đăng ký kiểu dữ liệu `vector` của pgvector
    và đóng kết nối an toàn sau khi hoàn tất.
    """
    cfg = config or DatabaseConfig.from_env()
    conn = psycopg.connect(cfg.dsn)
    try:
        if register_pgvector:
            # Đảm bảo extension tồn tại trước khi register kiểu vector
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()
            register_vector(conn)
        yield conn
    finally:
        conn.close()


def apply_schema(
    config: Optional[DatabaseConfig] = None,
    schema_path: Path = SCHEMA_PATH,
) -> None:
    """Thực thi tệp DDL `database/schema.sql` để tạo bảng và chỉ mục (idempotent)."""
    path = Path(schema_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp lược đồ SQL: {path}")

    sql_text = path.read_text(encoding="utf-8")
    with get_connection(config=config, register_pgvector=False) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_text)
        conn.commit()
