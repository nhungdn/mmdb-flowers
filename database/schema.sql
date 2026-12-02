-- =============================================================================
-- Hệ CSDL quản trị đặc trưng ảnh bông hoa (PostgreSQL + pgvector)
-- Thiết kế theo Mục 3.5 Báo cáo Đợt 2 - Học phần Hệ CSDL Đa phương tiện (INT1418)
--
-- Kiến trúc lưu trữ:
--   - Ảnh JPEG gốc giữ nguyên trên hệ thống tệp (dataset/), CSDL chỉ lưu metadata,
--     đường dẫn tương đối (file_path) và các vector đặc trưng.
--   - 3 bảng quan hệ - vector: species, images, image_features
--   - 2 chỉ mục: B-Tree trên images(species_id) và HNSW (cosine) trên image_features(feature_vec)
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- Bảng 1: species — Danh mục 23 loài hoa
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS species (
    species_id      SERIAL          PRIMARY KEY,
    name_vi         VARCHAR(100)    NOT NULL UNIQUE,
    name_en         VARCHAR(100)    NOT NULL,
    scientific_name VARCHAR(150)
);

-- -----------------------------------------------------------------------------
-- Bảng 2: images — Thông tin và đường dẫn vật lý của ảnh hoa
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS images (
    image_id        SERIAL          PRIMARY KEY,
    species_id      INT             NOT NULL
                                    REFERENCES species(species_id)
                                    ON DELETE RESTRICT,
    file_name       VARCHAR(150)    NOT NULL UNIQUE,
    file_path       TEXT            NOT NULL,
    width           INT             NOT NULL CHECK (width > 0),
    height          INT             NOT NULL CHECK (height > 0)
);

-- -----------------------------------------------------------------------------
-- Bảng 3: image_features — Lưu trữ vector đặc trưng của ảnh (41 + 28 + 13 = 82 chiều)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS image_features (
    image_id        INT             PRIMARY KEY
                                    REFERENCES images(image_id)
                                    ON DELETE CASCADE,
    color_vec       VECTOR(41)      NOT NULL,
    texture_vec     VECTOR(28)      NOT NULL,
    shape_vec       VECTOR(13)      NOT NULL,
    feature_vec     VECTOR(82)      NOT NULL
);

-- -----------------------------------------------------------------------------
-- Chiến lược lập chỉ mục (2 chỉ mục chuẩn)
-- -----------------------------------------------------------------------------

-- 1. Chỉ mục B-Tree trên images(species_id): tăng tốc lọc và thống kê theo loài hoa
CREATE INDEX IF NOT EXISTS idx_images_species_id
    ON images (species_id);

-- 2. Chỉ mục HNSW trên image_features(feature_vec) với độ đo Cosine (vector_cosine_ops):
--    tối ưu tìm kiếm lân cận gần đúng (ANN) trong không gian vector 82 chiều
CREATE INDEX IF NOT EXISTS idx_image_features_hnsw
    ON image_features USING hnsw (feature_vec vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
