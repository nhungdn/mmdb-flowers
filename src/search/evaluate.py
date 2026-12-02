# -*- coding: utf-8 -*-
"""
Đánh giá định lượng hệ thống tìm kiếm ảnh bông hoa tương đồng (Mục 4c)
trên toàn bộ 1.084 ảnh thuộc 23 loài bằng phương pháp Leave-One-Out qua chỉ mục HNSW.

Các chỉ số đo lường:
  - Top-1 Accuracy (P@1)
  - Precision@5 (P@5)
  - Hit@5 (tỷ lệ truy vấn có ít nhất 1 ảnh cùng loài trong Top-5)
  - mAP@5 (Mean Average Precision tại Top-5)
  - Độ trễ truy vấn HNSW trung bình và P95 (ms)

Cách chạy:
    python -m src.search.evaluate
    python -m src.search.evaluate --save-json reports/cbir_eval_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.db.connection import get_connection
from src.db.repository import FlowerDatabaseManager


def _average_precision_at_k(relevant_flags: List[bool], k: int = 5) -> float:
    hits = 0
    prec_sum = 0.0
    for idx, is_rel in enumerate(relevant_flags[:k], start=1):
        if is_rel:
            hits += 1
            prec_sum += hits / float(idx)
    return prec_sum / float(hits) if hits > 0 else 0.0


def evaluate_leave_one_out(top_k: int = 5, ef_search: int = 64) -> Dict[str, Any]:
    """Đánh giá Leave-One-Out trên toàn bộ ảnh trong CSDL bằng chỉ mục HNSW của pgvector."""
    db = FlowerDatabaseManager()
    with get_connection(db.config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT i.image_id, i.species_id, s.name_vi, s.name_en, f.feature_vec
                FROM images i
                JOIN species s ON s.species_id = i.species_id
                JOIN image_features f ON f.image_id = i.image_id
                ORDER BY i.image_id ASC;
                """
            )
            all_rows = cur.fetchall()

            cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)};")

            p1_list: List[float] = []
            pk_list: List[float] = []
            hitk_list: List[float] = []
            apk_list: List[float] = []
            latencies_ms: List[float] = []
            per_species: Dict[int, Dict[str, Any]] = {}

            sql_q = """
                SELECT i.image_id, i.species_id
                FROM image_features f
                JOIN images i ON i.image_id = f.image_id
                WHERE i.image_id <> %s
                ORDER BY f.feature_vec <=> %s ASC
                LIMIT %s;
            """

            for image_id, species_id, name_vi, name_en, feat_vec in all_rows:
                t0 = time.perf_counter()
                cur.execute(sql_q, (image_id, feat_vec, int(top_k)))
                hits = cur.fetchall()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                rel = [int(h[1]) == int(species_id) for h in hits]
                p1 = 1.0 if (rel and rel[0]) else 0.0
                pk = sum(rel) / float(top_k)
                hitk = 1.0 if any(rel) else 0.0
                apk = _average_precision_at_k(rel, k=top_k)

                p1_list.append(p1)
                pk_list.append(pk)
                hitk_list.append(hitk)
                apk_list.append(apk)

                sp_stat = per_species.setdefault(
                    int(species_id),
                    {
                        "species_id": int(species_id),
                        "name_vi": name_vi,
                        "name_en": name_en,
                        "count": 0,
                        "p1_sum": 0.0,
                        "pk_sum": 0.0,
                        "hitk_sum": 0.0,
                        "apk_sum": 0.0,
                    },
                )
                sp_stat["count"] += 1
                sp_stat["p1_sum"] += p1
                sp_stat["pk_sum"] += pk
                sp_stat["hitk_sum"] += hitk
                sp_stat["apk_sum"] += apk

    species_summary = []
    for sp_id in sorted(per_species.keys()):
        s = per_species[sp_id]
        n = float(s["count"])
        species_summary.append(
            {
                "species_id": s["species_id"],
                "name_vi": s["name_vi"],
                "name_en": s["name_en"],
                "count": s["count"],
                "p1": round(s["p1_sum"] / n, 4),
                "p5": round(s["pk_sum"] / n, 4),
                "hit5": round(s["hitk_sum"] / n, 4),
                "map5": round(s["apk_sum"] / n, 4),
            }
        )

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "total_queries": len(all_rows),
        "top_k": int(top_k),
        "ef_search": int(ef_search),
        "overall": {
            "top1_accuracy": round(float(np.mean(p1_list)), 4),
            "precision_at_5": round(float(np.mean(pk_list)), 4),
            "hit_at_5": round(float(np.mean(hitk_list)), 4),
            "map_at_5": round(float(np.mean(apk_list)), 4),
            "avg_hnsw_query_ms": round(float(np.mean(lat_arr)), 3),
            "p95_hnsw_query_ms": round(float(np.percentile(lat_arr, 95)), 3),
        },
        "per_species": species_summary,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Đánh giá hiệu năng & độ chính xác hệ thống CBIR (Mục 4c).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    print("=" * 78)
    print("ĐÁNH GIÁ HỆ THỐNG TÌM KIẾM ẢNH HOA TƯƠNG ĐỒNG (LEAVE-ONE-OUT · HNSW COSINE)")
    print("=" * 78)

    eval_res = evaluate_leave_one_out(top_k=args.top_k, ef_search=args.ef_search)
    ov = eval_res["overall"]
    print(f"Tổng số truy vấn : {eval_res['total_queries']} ảnh (23 loài, ef_search={eval_res['ef_search']})")
    print(f"Top-1 Accuracy   : {ov['top1_accuracy'] * 100:.2f}%")
    print(f"Precision@5      : {ov['precision_at_5'] * 100:.2f}%")
    print(f"Hit@5            : {ov['hit_at_5'] * 100:.2f}%")
    print(f"mAP@5            : {ov['map_at_5'] * 100:.2f}%")
    print(
        f"Độ trễ HNSW DB   : TB {ov['avg_hnsw_query_ms']:.2f} ms | "
        f"P95 {ov['p95_hnsw_query_ms']:.2f} ms"
    )

    print("\n--- Kết quả chi tiết theo 23 loài hoa ---")
    print(f"{'ID':>3}  {'Loài hoa (VI)':<25} {'Ảnh':>4}  {'P@1':>7}  {'P@5':>7}  {'Hit@5':>7}  {'mAP@5':>7}")
    print("-" * 72)
    for sp in eval_res["per_species"]:
        print(
            f"{sp['species_id']:>3}  {sp['name_vi']:<25} {sp['count']:>4}  "
            f"{sp['p1']*100:>6.1f}%  {sp['p5']*100:>6.1f}%  "
            f"{sp['hit5']*100:>6.1f}%  {sp['map5']*100:>6.1f}%"
        )

    if args.save_json is not None:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(eval_res, f, ensure_ascii=False, indent=2)
        print(f"\n[OK] Đã xuất kết quả đánh giá JSON tại: {out_path}")


if __name__ == "__main__":
    main()
