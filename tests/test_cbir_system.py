# -*- coding: utf-8 -*-
"""Bộ kiểm thử tích hợp cho hệ CSDL (Yêu cầu 3) và hệ thống tìm kiếm CBIR (Yêu cầu 4)."""

from fastapi.testclient import TestClient

from src.db.config import PROJECT_ROOT
from src.search.engine import FlowerSearchEngine
from src.web.app import app

client = TestClient(app)


def test_web_ui_and_stats() -> None:
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Top 5" in r_home.text
    assert "Kết quả trung gian" in r_home.text

    r_stats = client.get("/api/stats")
    assert r_stats.status_code == 200
    st = r_stats.json()
    assert st["species_count"] == 23
    assert st["images_count"] == 1084
    assert st["features_count"] == 1084
    assert st["feature_dims"]["total"] == 82


def test_dataset_serving_and_security() -> None:
    r_img = client.get("/dataset/Hoa%20h%E1%BA%A3i%20qu%E1%BB%B3/hoa_hai_quy_012.jpg")
    assert r_img.status_code == 200
    assert len(r_img.content) > 1000

    # Chống path traversal ra ngoài thư mục dataset/
    r_trav = client.get("/dataset/../../requirements.txt")
    assert r_trav.status_code in (403, 404)


def test_upload_search_top5_and_intermediate_results() -> None:
    img_path = PROJECT_ROOT / "dataset" / "Hoa hải quỳ" / "hoa_hai_quy_012.jpg"
    r_up = client.post(
        "/api/search",
        files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
        data={"top_k": "5"},
    )
    assert r_up.status_code == 200
    payload = r_up.json()

    results = payload["results"]
    assert len(results) == 5
    sims = [item["similarity"] for item in results]
    assert sims == sorted(sims, reverse=True)
    assert [item["rank"] for item in results] == [1, 2, 3, 4, 5]

    # Xác minh đầy đủ kết quả trung gian (Mục 4b)
    inter = payload["intermediate"]
    assert inter["preview_base64"].startswith("data:image/jpeg;base64,")
    assert inter["color_summary"]["dim"] == 41
    assert inter["texture_summary"]["dim"] == 28
    assert inter["shape_summary"]["dim"] == 13
    norms = inter["normalized_group_norms"]
    assert abs(norms["color"] - 1.0) < 1e-3
    assert abs(norms["texture"] - 1.0) < 1e-3
    assert abs(norms["shape"] - 1.0) < 1e-3


def test_engine_search_exclude_self_cosine_identity() -> None:
    img_path = PROJECT_ROOT / "dataset" / "hoa_huong_duong" / "hoa_huong_duong_001.jpg"
    engine = FlowerSearchEngine()
    resp = engine.search(img_path, top_k=5, exclude_file_name=img_path.name)

    assert len(resp.results) == 5
    assert sum(1 for r in resp.results if r.name_vi == "Hoa hướng dương") >= 4
    # Kiểm chứng đồng nhất thức: CosineSim = (sim_color + sim_texture + sim_shape) / 3
    for r in resp.results:
        avg_group_sim = (r.color_similarity + r.texture_similarity + r.shape_similarity) / 3.0
        assert abs(r.similarity - avg_group_sim) < 1e-4
