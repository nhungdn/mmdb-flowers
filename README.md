# Hệ thống Cơ sở dữ liệu & Tìm kiếm Ảnh Bông hoa Tương đồng (CBIR)

Dự án xây dựng **Hệ CSDL quản trị đặc trưng ảnh bông hoa** (PostgreSQL + `pgvector`) và **Hệ thống tìm kiếm ảnh tương đồng theo nội dung (CBIR)** cho **23 loài hoa** (**1.084 ảnh**).

Mỗi ảnh hoa sau khi tách nền và phân vùng đồng tâm (vùng tâm $M_{\text{in}}$ và vùng cánh hoa $M_{\text{out}}$) được biểu diễn bằng **vector đặc trưng 82 chiều**:

- **Màu sắc (41 chiều)**: Histogram HSV phân vùng tâm–cánh (40 chiều) + độ tương phản màu tâm–cánh $\Delta E_{\text{in-out}}$ (1 chiều).
- **Kết cấu (28 chiều)**: Histogram $\text{LBP}_{8,2}^{\text{riu2}}$ phân vùng tâm–cánh (20 chiều) + 8 chỉ số GLCM Haralick (Contrast, Energy, Homogeneity, Entropy cho vùng tâm và vùng cánh).
- **Hình dạng (13 chiều)**: 3 chỉ số hình thái học (Circularity, Solidity, Eccentricity) + 10 đặc trưng chữ ký bán kính & mô tả Fourier.
- **Chuẩn hóa & Lập chỉ mục**: Chuẩn hóa Z-score từng chiều (`database/scaler.json`) kết hợp chuẩn hóa L2 riêng từng nhóm (Màu sắc, Kết cấu, Hình dạng) để cân bằng đóng góp giữa các nhóm, sau đó lập chỉ mục **HNSW (Cosine)** trên `pgvector`.

---

## 1. Cấu trúc thư mục

```text
flowers-database-project/
├── dataset/                   # Bộ ảnh gốc JPEG của 23 loài hoa (1.084 ảnh)
├── database/
│   ├── schema.sql             # DDL khởi tạo 3 bảng (species, images, image_features) & 2 chỉ mục
│   └── scaler.json            # Tham số chuẩn hóa Z-score sinh ra khi chạy ingest
├── src/
│   ├── preprocessing.py       # Tách nền & phân vùng đồng tâm (M_in, M_out)
│   ├── color_features.py      # Trích xuất đặc trưng màu sắc (41 chiều)
│   ├── texture_features.py    # Trích xuất đặc trưng kết cấu LBP + GLCM (28 chiều)
│   ├── shape_features.py      # Trích xuất đặc trưng hình dạng (13 chiều)
│   ├── feature_extractor.py   # Hợp nhất 82 chiều & bộ chuẩn hóa FeatureScaler
│   ├── db/
│   │   ├── config.py          # Cấu hình kết nối DB & danh mục 23 loài hoa
│   │   ├── connection.py      # Kết nối psycopg3 + đăng ký kiểu vector của pgvector
│   │   ├── repository.py      # Lớp truy vấn/quản trị CSDL (FlowerDatabaseManager)
│   │   ├── ingest.py          # Pipeline trích xuất song song & nạp toàn bộ dataset vào DB
│   │   └── cli.py             # CLI quản trị và kiểm định hệ CSDL
│   ├── search/
│   │   ├── engine.py          # Bộ máy tìm kiếm Top-K ảnh tương đồng (FlowerSearchEngine)
│   │   ├── cli.py             # CLI tìm kiếm ảnh tương đồng & xuất lưới ảnh Top-5
│   │   └── evaluate.py        # Đánh giá Leave-One-Out (P@1, P@5, Hit@5, mAP@5, độ trễ)
│   ├── web/
│   │   ├── app.py             # Ứng dụng Web FastAPI & REST API
│   │   └── static/            # Giao diện Web (HTML/CSS/JS)
│   └── feature_test/          # Các script trực quan hóa & kiểm thử từng nhóm đặc trưng
├── scripts/                   # Script sinh hình minh họa báo cáo
├── tests/
│   └── test_cbir_system.py    # Kiểm thử tích hợp cho Web API & Search Engine
├── reports/                   # Kết quả đánh giá & báo cáo
├── docker-compose.yml         # Dịch vụ PostgreSQL 16 + pgvector
├── .env.example               # Mẫu biến môi trường kết nối CSDL
└── requirements.txt           # Danh sách thư viện Python
```

---

## 2. Yêu cầu hệ thống

- **Python**: `3.10` trở lên.
- **Docker & Docker Compose** (khuyến nghị để khởi chạy PostgreSQL 16 + `pgvector` nhanh chóng).
  - *Tùy chọn*: Nếu dùng PostgreSQL cài trực tiếp trên máy, cần cài sẵn extension `pgvector` và tạo database/user khớp với file `.env`.

---

## 3. Cài đặt & Khởi chạy nhanh (Quick Start)

Mọi lệnh bên dưới được thực thi tại thư mục gốc của dự án (`flowers-database-project/`).

### Bước 1: Tạo môi trường ảo và cài đặt thư viện Python

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 2: Cấu hình biến môi trường

Sao chép `.env.example` thành `.env` (có thể giữ nguyên giá trị mặc định nếu cổng `5432` đang trống):

```powershell
# Windows (PowerShell)
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

Nội dung mặc định trong `.env`:

```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=flowers_db
DB_USER=flowers
DB_PASSWORD=flowers123
```

### Bước 3: Khởi động PostgreSQL + pgvector bằng Docker

```bash
docker compose up -d
```

Kiểm tra container đã ở trạng thái `healthy`:

```bash
docker compose ps
```

> Khi container khởi tạo lần đầu, `docker-compose.yml` sẽ tự động nạp lược đồ từ `database/schema.sql`.

### Bước 4: Trích xuất đặc trưng và nạp dữ liệu vào CSDL

Chạy pipeline trích xuất song song 82 đặc trưng cho toàn bộ ảnh trong `dataset/`, huấn luyện & lưu `database/scaler.json`, và nạp ACID vào PostgreSQL:

```bash
python -m src.db.ingest
```

Các tùy chọn hỗ trợ (nếu cần điều chỉnh số tiến trình CPU hoặc đường dẫn):

```bash
python -m src.db.ingest --workers 6 --dataset dataset --scaler database/scaler.json
```

### Bước 5: Kiểm định toàn vẹn CSDL

Chạy bộ kiểm định 6 hạng mục (số lượng bản ghi 1-1, số chiều vector, đường dẫn tệp ảnh vật lý, ràng buộc SQL `RESTRICT`/`CHECK`/`UNIQUE`/`CASCADE`, kế hoạch thực thi chỉ mục B-Tree & HNSW, và self-retrieval):

```bash
python -m src.db.cli verify
```

### Bước 6: Khởi chạy giao diện Web tìm kiếm ảnh

```bash
python -m src.web.app
```

Mở trình duyệt và truy cập:

- **Giao diện tìm kiếm ảnh hoa**: http://127.0.0.1:8000
- **Tài liệu Swagger API**: http://127.0.0.1:8000/docs

*(Hoặc chạy bằng `uvicorn` ở chế độ tự động reload khi phát triển)*:

```bash
uvicorn src.web.app:app --host 127.0.0.1 --port 8000 --reload
```

---

## 4. Hướng dẫn sử dụng các công cụ CLI

### 4.1. Tìm kiếm ảnh bông hoa tương đồng (`src.search.cli`)

Tìm Top-5 ảnh giống nhất với một ảnh đầu vào bất kỳ và in chi tiết các kết quả trung gian (tiền xử lý, đặc trưng màu sắc/kết cấu/hình dạng, độ tương đồng từng nhóm):

```bash
python -m src.search.cli "dataset/Hoa hải quỳ/hoa_hai_quy_012.jpg"
```

Loại trừ chính ảnh đó (nếu thử bằng ảnh có sẵn trong CSDL) và lưu hình minh họa lưới kết quả Top-5 ra file PNG:

```bash
python -m src.search.cli "dataset/Hoa hải quỳ/hoa_hai_quy_012.jpg" --top-k 5 --exclude-self --save-grid reports/top5_result.png
```

### 4.2. Quản trị hệ CSDL (`src.db.cli`)

| Lệnh | Mô tả |
| :--- | :--- |
| `python -m src.db.cli init` | Khởi tạo lược đồ bảng/chỉ mục từ `database/schema.sql` và nạp danh mục 23 loài hoa |
| `python -m src.db.cli stats` | Xem thống kê tổng quan, dung lượng bảng/chỉ mục và phân bố số ảnh theo 23 loài |
| `python -m src.db.cli species` | Liệt kê 23 loài hoa (tên tiếng Việt, tiếng Anh, tên khoa học, số lượng ảnh) |
| `python -m src.db.cli images --species "Hoa hải quỳ" --limit 20` | Liệt kê ảnh trong CSDL (có thể lọc theo loài, phân trang `--limit`/`--offset`) |
| `python -m src.db.cli inspect 1` | Xem metadata và thông số 4 vector đặc trưng theo `image_id` hoặc `file_name` |
| `python -m src.db.cli add --image <path> --species "<Tên loài VI>"` | Trích xuất đặc trưng và thêm 1 ảnh mới vào CSDL |
| `python -m src.db.cli delete <image_id>` | Xóa 1 ảnh theo `image_id` (tự động `CASCADE` xóa vector trong `image_features`) |
| `python -m src.db.cli search <image_id\|file_name\|path> --top-k 5` | Truy vấn nhanh Top-K ảnh tương đồng bằng chỉ mục HNSW Cosine |
| `python -m src.db.cli verify` | Chạy bộ kiểm định 6/6 hạng mục toàn vẹn CSDL |

### 4.3. Đánh giá hiệu năng hệ thống (`src.search.evaluate`)

Chạy đánh giá định lượng **Leave-One-Out** trên toàn bộ 1.084 ảnh qua chỉ mục HNSW:

```bash
python -m src.search.evaluate
```

Xuất kết quả chi tiết ra JSON (có thể tùy chỉnh `--top-k` và `--ef-search`):

```bash
python -m src.search.evaluate --top-k 5 --ef-search 64 --save-json reports/cbir_eval_summary.json
```

*Kết quả tham khảo trên bộ dữ liệu 1.084 ảnh / 23 loài (`ef_search=64`): Top-1 Accuracy **92.99%**, Precision@5 **87.73%**, Hit@5 **98.25%**, mAP@5 **93.49%**, độ trễ truy vấn HNSW trung bình **~2.27 ms**.*

### 4.4. Chạy các script trực quan hóa đặc trưng

Các script trong `src/feature_test/` dùng để kiểm thử và xuất hình minh họa cho từng nhóm đặc trưng (tiền xử lý, HSV, tương phản màu, LBP, GLCM, hình thái học, chữ ký bán kính & Fourier):

```bash
python -m src.feature_test.f0_preprocessing
python -m src.feature_test.f1a_hsv_hist
python -m src.feature_test.f1b_color_contrast
python -m src.feature_test.f2a_lpb
python -m src.feature_test.f2b_glcm
python -m src.feature_test.f3a_morphological_shape
python -m src.feature_test.f3b_radial_fourier
```

---

## 5. Chạy kiểm thử tự động (Tests)

Đảm bảo PostgreSQL đang chạy và đã hoàn tất bước `python -m src.db.ingest`. Cài thêm `pytest` và `httpx` (cần cho `fastapi.testclient.TestClient`) nếu chưa có:

```bash
pip install pytest httpx
pytest -v
```

---

## 6. Xử lý sự cố thường gặp

- **Cổng `5432` đã được sử dụng**: Mở file `.env`, đổi `DB_PORT=5433` (hoặc cổng trống khác), sau đó chạy lại `docker compose up -d`.
- **Lỗi thiếu `database/scaler.json` khi tìm kiếm hoặc thêm ảnh**: Chạy `python -m src.db.ingest` để tính toán và sinh tệp tham số chuẩn hóa `database/scaler.json`.
- **Lỗi kết nối CSDL (`connection refused`)**: Kiểm tra container Docker đã chạy chưa bằng `docker compose ps` và xem log bằng `docker compose logs postgres`.
- **Dừng hoặc xóa sạch dữ liệu Docker để nạp lại từ đầu**:
  ```bash
  # Chỉ dừng container (giữ lại dữ liệu DB)
  docker compose down

  # Dừng container và xóa toàn bộ volume dữ liệu DB
  docker compose down -v
  ```
