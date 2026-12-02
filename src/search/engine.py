# -*- coding: utf-8 -*-
"""
Lõi hệ thống tìm kiếm ảnh bông hoa tương đồng theo nội dung (CBIR - Yêu cầu 4).

Quy trình truy vấn cho 1 ảnh bông hoa đầu vào mới (ảnh đã tách nền đen chuẩn):
  1. Tiền xử lý & phân vùng đồng tâm (M_in, M_out) bằng `preprocess_flower_image`
     (tự co giãn về 500x500 nếu kích thước ảnh khác chuẩn).
  2. Trích xuất 82 đặc trưng gốc: Màu sắc (41) + Kết cấu (28) + Hình dạng (13).
  3. Chuẩn hóa vector bằng `database/scaler.json` (Z-score từng chiều + L2 riêng từng nhóm)
     -> vector 82 chiều cân bằng `feature_vec`.
  4. Truy vấn PostgreSQL + pgvector qua chỉ mục HNSW (`vector_cosine_ops`, toán tử `<=>`)
     trả về Top-5 ảnh giống nhất xếp thứ tự giảm dần theo độ tương đồng nội dung.
  5. Xuất đầy đủ kết quả trung gian (giá trị đặc trưng, chuẩn L2, chi tiết tính độ tương đồng
     từng nhóm Màu sắc / Kết cấu / Hình dạng) phục vụ minh họa Mục 4b.
"""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.color_features import HUE_BIN_LABELS
from src.db.config import PROJECT_ROOT, SCALER_PATH, DatabaseConfig
from src.db.repository import FlowerDatabaseManager
from src.feature_extractor import (
    GROUP_SLICES,
    FeatureScaler,
    extract_all_features,
)
from src.preprocessing import PreprocessingResult, load_image_rgb, preprocess_flower_image

TARGET_SIZE = 500


@dataclass
class SearchHit:
    """Một kết quả trong danh sách Top-K ảnh tương đồng nhất."""
    rank: int
    image_id: int
    species_id: int
    name_vi: str
    name_en: str
    scientific_name: str
    file_name: str
    file_path: str
    width: int
    height: int
    similarity: float          # Cosine Similarity tổng hợp = 1 - cosine_distance ∈ [-1, 1]
    cosine_distance: float     # Khoảng cách Cosine trả về từ pgvector (<=>)
    color_similarity: float    # Tương đồng Cosine nhóm Màu sắc (41 chiều)
    texture_similarity: float  # Tương đồng Cosine nhóm Kết cấu (28 chiều)
    shape_similarity: float    # Tương đồng Cosine nhóm Hình dạng (13 chiều)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["similarity_pct"] = round(max(0.0, min(1.0, self.similarity)) * 100.0, 2)
        d["color_pct"] = round(max(0.0, min(1.0, self.color_similarity)) * 100.0, 2)
        d["texture_pct"] = round(max(0.0, min(1.0, self.texture_similarity)) * 100.0, 2)
        d["shape_pct"] = round(max(0.0, min(1.0, self.shape_similarity)) * 100.0, 2)
        return d


@dataclass
class IntermediateResults:
    """
    Các kết quả trung gian của quá trình truy vấn ảnh (phục vụ minh họa Mục 4b):
      - Tiền xử lý & phân vùng đồng tâm (A, trọng tâm, R_max, diện tích M_in / M_out)
      - Giá trị đặc trưng trích rút được từ 3 nhóm (Màu sắc 41, Kết cấu 28, Hình dạng 13)
      - Vector chuẩn hóa 82 chiều (chuẩn L2 từng nhóm = 1.0)
      - Thời gian thực thi từng khối xử lý
    """
    original_width: int
    original_height: int
    flower_area_px: int
    center_area_px: int
    petal_area_px: int
    centroid: Tuple[float, float]
    r_max: float

    # Tóm tắt giá trị đặc trưng tiêu biểu của ảnh truy vấn
    color_summary: Dict[str, Any]
    texture_summary: Dict[str, Any]
    shape_summary: Dict[str, Any]

    # Tóm tắt vector chuẩn hóa 82 chiều trước khi truy vấn HNSW
    normalized_group_norms: Dict[str, float]
    feature_vec_sample: List[float]

    # Thời gian thực thi từng khối (ms)
    preprocess_ms: float
    extract_ms: float
    db_search_ms: float
    total_ms: float

    # Ảnh minh họa phân vùng đồng tâm (M_in, M_out) mã hóa base64 cho Web UI
    preview_base64: Optional[str] = None


@dataclass
class SearchResponse:
    """Đầu ra hoàn chỉnh của một phiên tìm kiếm Top-K ảnh hoa tương đồng."""
    top_k: int
    results: List[SearchHit]
    intermediate: IntermediateResults

    def to_dict(self) -> Dict[str, Any]:
        return {
            "top_k": self.top_k,
            "results": [r.to_dict() for r in self.results],
            "intermediate": asdict(self.intermediate),
        }


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Giải mã bytes ảnh (JPG/PNG/BMP/WEBP) sang mảng RGB 8-bit."""
    raw = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Không thể giải mã tệp ảnh đầu vào (định dạng không hợp lệ hoặc tệp hỏng).")

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    if img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = (img[:, :, 3:4].astype(np.float32)) / 255.0
        composited_bgr = np.clip(bgr * alpha, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(composited_bgr, cv2.COLOR_BGR2RGB)

    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)


def _resize_to_standard(image_rgb: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """Giữ nguyên nếu ảnh đã đạt 500x500; nếu khác kích thước thì co giãn giữ tỷ lệ trên khung 500x500 nền đen."""
    h, w = image_rgb.shape[:2]
    if h == size and w == size:
        return image_rgb

    scale = float(size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def render_segmentation_preview_base64(prep: PreprocessingResult) -> str:
    """Tạo ảnh minh họa phân vùng đồng tâm (đường bao M màu xanh, ranh giới tâm M_in màu cam, trọng tâm)."""
    vis = prep.image_rgb.copy()
    contours_out, _ = cv2.findContours(
        prep.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(vis, contours_out, -1, (46, 204, 113), 2)

    xc, yc = int(round(prep.centroid[0])), int(round(prep.centroid[1]))
    r_in = int(round(0.35 * prep.r_max))
    cv2.circle(vis, (xc, yc), r_in, (255, 99, 71), 2, lineType=cv2.LINE_AA)
    cv2.drawMarker(
        vis,
        (xc, yc),
        (255, 215, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=14,
        thickness=2,
        line_type=cv2.LINE_AA,
    )

    vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Không thể mã hóa ảnh xem trước phân vùng.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _summarize_extracted_features(
    color_vec: np.ndarray,
    texture_vec: np.ndarray,
    shape_vec: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Trích xuất các chỉ số đặc trưng tiêu biểu từ 3 vector gốc để minh họa kết quả trung gian (4b)."""
    # 1. Màu sắc (41 chiều: 0..11 H_in, 12..15 S_in, 16..19 V_in, 20..31 H_out, 32..35 S_out, 36..39 V_out, 40 ΔE)
    h_in = color_vec[0:12]
    h_out = color_vec[20:32]
    dom_h_in_idx = int(np.argmax(h_in))
    dom_h_out_idx = int(np.argmax(h_out))
    color_summary = {
        "dim": 41,
        "dominant_hue_center": HUE_BIN_LABELS[dom_h_in_idx] if float(h_in[dom_h_in_idx]) > 0.05 else "Vô sắc / Tối",
        "dominant_hue_center_ratio": round(float(h_in[dom_h_in_idx]), 4),
        "dominant_hue_petal": HUE_BIN_LABELS[dom_h_out_idx] if float(h_out[dom_h_out_idx]) > 0.05 else "Vô sắc / Trắng",
        "dominant_hue_petal_ratio": round(float(h_out[dom_h_out_idx]), 4),
        "color_contrast_in_out": round(float(color_vec[40]), 4),
    }

    # 2. Kết cấu (28 chiều: 0..9 LBP_in, 10..19 LBP_out, 20..23 GLCM_in, 24..27 GLCM_out)
    texture_summary = {
        "dim": 28,
        "lbp_in_nonuniform_bin9": round(float(texture_vec[9]), 4),
        "lbp_out_nonuniform_bin9": round(float(texture_vec[19]), 4),
        "glcm_in": {
            "contrast": round(float(texture_vec[20]), 4),
            "energy": round(float(texture_vec[21]), 4),
            "homogeneity": round(float(texture_vec[22]), 4),
            "entropy": round(float(texture_vec[23]), 4),
        },
        "glcm_out": {
            "contrast": round(float(texture_vec[24]), 4),
            "energy": round(float(texture_vec[25]), 4),
            "homogeneity": round(float(texture_vec[26]), 4),
            "entropy": round(float(texture_vec[27]), 4),
        },
    }

    # 3. Hình dạng (13 chiều: 0 C, 1 S_shape, 2 e, 3 N_peaks, 4 sigma_d, 5..12 |F_1|..|F_8|)
    shape_summary = {
        "dim": 13,
        "circularity": round(float(shape_vec[0]), 4),
        "solidity": round(float(shape_vec[1]), 4),
        "eccentricity": round(float(shape_vec[2]), 4),
        "petal_peaks": int(round(float(shape_vec[3]))),
        "radial_std": round(float(shape_vec[4]), 4),
        "fourier_magnitudes": [round(float(v), 4) for v in shape_vec[5:13]],
    }
    return color_summary, texture_summary, shape_summary


class FlowerSearchEngine:
    """Hệ thống tìm kiếm Top-5 ảnh bông hoa tương đồng sử dụng PostgreSQL + pgvector HNSW."""

    def __init__(
        self,
        config: Optional[DatabaseConfig] = None,
        scaler_path: Path = SCALER_PATH,
    ) -> None:
        self.db = FlowerDatabaseManager(config=config)
        self.scaler_path = Path(scaler_path)
        self._scaler: Optional[FeatureScaler] = None

    @property
    def scaler(self) -> FeatureScaler:
        if self._scaler is None:
            self._scaler = FeatureScaler.load(self.scaler_path)
        return self._scaler

    def search(
        self,
        image_input: Union[str, Path, bytes, np.ndarray],
        top_k: int = 5,
        exclude_file_name: Optional[str] = None,
        ef_search: int = 64,
        include_preview: bool = False,
    ) -> SearchResponse:
        """
        Thực thi trọn vẹn luồng tìm kiếm Top-K (mặc định 5) ảnh tương đồng nhất
        cho một ảnh bông hoa mới đầu vào.
        """
        t_start = time.perf_counter()

        # Bước 1: Đọc ảnh, chuẩn hóa kích thước 500x500 (nếu cần) & phân vùng đồng tâm M_in, M_out
        t0 = time.perf_counter()
        if isinstance(image_input, (str, Path)):
            orig_rgb = load_image_rgb(image_input)
        elif isinstance(image_input, (bytes, bytearray)):
            orig_rgb = decode_image_bytes(bytes(image_input))
        elif isinstance(image_input, np.ndarray):
            orig_rgb = image_input
        else:
            raise TypeError("image_input phải là đường dẫn, bytes ảnh hoặc mảng RGB numpy.")

        orig_h, orig_w = orig_rgb.shape[:2]
        std_rgb = _resize_to_standard(orig_rgb, size=TARGET_SIZE)
        prep = preprocess_flower_image(std_rgb)
        preprocess_ms = (time.perf_counter() - t0) * 1000.0

        # Bước 2: Trích xuất 82 đặc trưng (Color 41 + Texture 28 + Shape 13) & chuẩn hóa bằng scaler.json
        t1 = time.perf_counter()
        extracted = extract_all_features(prep)
        norm_vec = self.scaler.transform_raw(extracted.raw_feature_vec)
        extract_ms = (time.perf_counter() - t1) * 1000.0

        # Bước 3: Truy vấn PostgreSQL + pgvector HNSW (độ đo Cosine <=>)
        t2 = time.perf_counter()
        raw_hits = self.db.search_similar_by_vector(
            query_feature_vec=norm_vec,
            top_k=int(top_k),
            exclude_file_name=exclude_file_name,
            ef_search=max(int(ef_search), int(top_k) * 8),
            return_vectors=True,
        )
        db_search_ms = (time.perf_counter() - t2) * 1000.0

        # Bước 4: Tính phân rã tương đồng Cosine từng nhóm & xếp thứ tự giảm dần
        c0, c1 = GROUP_SLICES["color"]
        t0_i, t1_i = GROUP_SLICES["texture"]
        s0, s1 = GROUP_SLICES["shape"]

        q_c = norm_vec[c0:c1]
        q_t = norm_vec[t0_i:t1_i]
        q_s = norm_vec[s0:s1]

        hits: List[SearchHit] = []
        for item in raw_hits:
            fv = item["feature_vec"]
            sim_c = float(np.dot(q_c, fv[c0:c1]))
            sim_t = float(np.dot(q_t, fv[t0_i:t1_i]))
            sim_s = float(np.dot(q_s, fv[s0:s1]))
            # Vì ||q_c||=||q_t||=||q_s||=1 và ||fv_c||=||fv_t||=||fv_s||=1,
            # CosineSim(q, fv) = 1 - cosine_distance = (sim_c + sim_t + sim_s) / 3
            overall_sim = float(item["cosine_similarity"])

            hits.append(
                SearchHit(
                    rank=0,
                    image_id=item["image_id"],
                    species_id=item["species_id"],
                    name_vi=item["name_vi"],
                    name_en=item["name_en"],
                    scientific_name=item["scientific_name"] or "",
                    file_name=item["file_name"],
                    file_path=item["file_path"],
                    width=item["width"],
                    height=item["height"],
                    similarity=overall_sim,
                    cosine_distance=float(item["cosine_distance"]),
                    color_similarity=sim_c,
                    texture_similarity=sim_t,
                    shape_similarity=sim_s,
                )
            )

        hits.sort(key=lambda h: h.similarity, reverse=True)
        for idx, hit in enumerate(hits, start=1):
            hit.rank = idx

        color_sum, texture_sum, shape_sum = _summarize_extracted_features(
            extracted.color_vec, extracted.texture_vec, extracted.shape_vec
        )
        preview_b64 = render_segmentation_preview_base64(prep) if include_preview else None
        total_ms = (time.perf_counter() - t_start) * 1000.0

        intermediate = IntermediateResults(
            original_width=orig_w,
            original_height=orig_h,
            flower_area_px=prep.area,
            center_area_px=int(np.count_nonzero(prep.mask_in)),
            petal_area_px=int(np.count_nonzero(prep.mask_out)),
            centroid=(round(prep.centroid[0], 2), round(prep.centroid[1], 2)),
            r_max=round(prep.r_max, 2),
            color_summary=color_sum,
            texture_summary=texture_sum,
            shape_summary=shape_sum,
            normalized_group_norms={
                "color": round(float(np.linalg.norm(q_c)), 4),
                "texture": round(float(np.linalg.norm(q_t)), 4),
                "shape": round(float(np.linalg.norm(q_s)), 4),
                "total": round(float(np.linalg.norm(norm_vec)), 4),
            },
            feature_vec_sample=[round(float(v), 4) for v in norm_vec[:8]],
            preprocess_ms=round(preprocess_ms, 2),
            extract_ms=round(extract_ms, 2),
            db_search_ms=round(db_search_ms, 2),
            total_ms=round(total_ms, 2),
            preview_base64=preview_b64,
        )

        return SearchResponse(
            top_k=int(top_k),
            results=hits,
            intermediate=intermediate,
        )


def save_search_result_grid(
    query_image: Union[str, Path, np.ndarray],
    response: SearchResponse,
    out_path: Union[str, Path],
    title: Optional[str] = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Xuất hình minh họa trực quan: Ảnh đầu vào + Top-5 ảnh giống nhất xếp theo thứ tự giảm dần."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q_rgb = load_image_rgb(query_image) if isinstance(query_image, (str, Path)) else query_image
    k = len(response.results)
    cols = k + 1

    fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols, 4.1), dpi=160)
    if cols == 1:
        axes = [axes]

    axes[0].imshow(q_rgb)
    axes[0].set_title(
        f"Ảnh đầu vào (Query)\n[Tổng thời gian: {response.intermediate.total_ms:.0f} ms]",
        fontsize=10,
        fontweight="bold",
        color="#1b4332",
    )
    axes[0].axis("off")

    for idx, hit in enumerate(response.results, start=1):
        ax = axes[idx]
        res_rgb = load_image_rgb(project_root / hit.file_path)
        ax.imshow(res_rgb)
        ax.set_title(
            f"Top {hit.rank}: {hit.name_vi}\n"
            f"Sim: {hit.similarity:.4f} ({max(0.0, hit.similarity) * 100:.1f}%)\n"
            f"C:{hit.color_similarity:.2f} | T:{hit.texture_similarity:.2f} | S:{hit.shape_similarity:.2f}",
            fontsize=8.8,
        )
        ax.set_xlabel(hit.file_name, fontsize=7.5, color="#555555")
        ax.set_xticks([])
        ax.set_yticks([])

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()

    save_to = Path(out_path)
    save_to.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_to, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_to
