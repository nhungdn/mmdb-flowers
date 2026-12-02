# -*- coding: utf-8 -*-
"""
FastAPI Web Application cho Hệ thống Tìm kiếm Ảnh Bông Hoa Tương Đồng (Yêu cầu 4).

Chạy server cục bộ:
    python -m src.web.app
    # Mở trình duyệt tại: http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.db.config import DATASET_DIR
from src.search.engine import FlowerSearchEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Hệ thống Tìm kiếm Ảnh Bông Hoa Tương Đồng (CBIR)",
    description=(
        "Tìm kiếm Top-5 ảnh hoa tương đồng nhất bằng vector đặc trưng 82 chiều "
        "(Màu sắc 41 + Kết cấu 28 + Hình dạng 13) trên PostgreSQL + pgvector HNSW."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_engine = FlowerSearchEngine()


def _dataset_url(rel_file_path: str) -> str:
    normalized = rel_file_path.replace("\\", "/")
    sub = normalized[len("dataset/") :] if normalized.startswith("dataset/") else normalized
    return "/dataset/" + quote(sub, safe="/")


@app.get("/", response_class=HTMLResponse)
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dataset/{rel_path:path}")
def serve_dataset_image(rel_path: str) -> FileResponse:
    """Phục vụ tệp ảnh gốc trong thư mục `dataset/` (kiểm tra chống path traversal)."""
    root = DATASET_DIR.resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Đường dẫn ảnh không hợp lệ.") from exc

    if not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp ảnh.")
    return FileResponse(target, media_type="image/jpeg")


@app.get("/api/stats")
def api_stats() -> Dict[str, Any]:
    """Trả về thông tin tổng quan hệ CSDL PostgreSQL + pgvector."""
    try:
        st = _engine.db.get_database_stats()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Lỗi kết nối CSDL: {exc}") from exc

    return {
        "species_count": st["species_count"],
        "images_count": st["images_count"],
        "features_count": st["features_count"],
        "pgvector_version": st["pgvector_version"],
        "feature_dims": {"color": 41, "texture": 28, "shape": 13, "total": 82},
    }


@app.post("/api/search")
async def api_search_upload(
    file: UploadFile = File(...),
    top_k: int = Form(default=5, ge=1, le=20),
) -> Dict[str, Any]:
    """
    Nhận 1 ảnh bông hoa mới tải lên và trả về Top-5 ảnh giống nhất (xếp giảm dần
    theo độ tương đồng nội dung) kèm đầy đủ kết quả trung gian của quá trình truy vấn.
    """
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp ảnh tải lên đang rỗng.")
    if len(raw_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Dung lượng ảnh vượt quá giới hạn 20 MB.")

    try:
        resp = _engine.search(
            image_input=raw_bytes,
            top_k=top_k,
            include_preview=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý truy vấn ảnh: {exc}") from exc

    payload = resp.to_dict()
    for item in payload["results"]:
        item["image_url"] = _dataset_url(item["file_path"])
    payload["query_filename"] = file.filename or "query_image.jpg"
    return payload


def main() -> None:
    import uvicorn

    uvicorn.run("src.web.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
