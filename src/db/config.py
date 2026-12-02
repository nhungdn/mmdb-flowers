# -*- coding: utf-8 -*-
"""
Cấu hình kết nối PostgreSQL + pgvector và danh mục chuẩn 23 loài hoa
(đồng bộ với Bảng B.1.1 Báo cáo Đợt 1 và thư mục dataset/).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
DATABASE_DIR: Path = PROJECT_ROOT / "database"
SCHEMA_PATH: Path = DATABASE_DIR / "schema.sql"
SCALER_PATH: Path = DATABASE_DIR / "scaler.json"

# Nạp biến môi trường từ .env nếu có ở thư mục gốc dự án
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class DatabaseConfig:
    """Thông số kết nối máy chủ PostgreSQL + pgvector."""
    host: str = "localhost"
    port: int = 5432
    dbname: str = "flowers_db"
    user: str = "flowers"
    password: str = "flowers123"

    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        return cls(
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", "5432")),
            dbname=os.getenv("DB_NAME", "flowers_db"),
            user=os.getenv("DB_USER", "flowers"),
            password=os.getenv("DB_PASSWORD", "flowers123"),
        )

    @property
    def dsn(self) -> str:
        return (
            f"host={self.host} port={self.port} dbname={self.dbname} "
            f"user={self.user} password={self.password}"
        )


@dataclass(frozen=True)
class SpeciesSpec:
    """Thông tin chuẩn hóa của một loài hoa trong danh mục 23 loài."""
    folder_name: str
    name_vi: str
    name_en: str
    scientific_name: str


# Danh mục chính thức 23 loài hoa (ánh xạ 1-1 với 23 thư mục con trong dataset/)
SPECIES_CATALOG: List[SpeciesSpec] = [
    SpeciesSpec("Hoa anh thảo", "Hoa anh thảo", "Primrose", "Primula vulgaris"),
    SpeciesSpec("Hoa thủy tiên vàng", "Hoa thủy tiên vàng", "Daffodil", "Narcissus pseudonarcissus"),
    SpeciesSpec("Hoa bướm", "Hoa bướm", "Pansy", "Viola × wittrockiana"),
    SpeciesSpec("Hoa hải quỳ", "Hoa hải quỳ", "Anemone", "Anemone coronaria"),
    SpeciesSpec("Hoa thược dược cổ áo", "Hoa thược dược cổ áo", "Collarette Dahlia", "Dahlia × hybrida"),
    SpeciesSpec("Hoa cúc đồng tiền", "Hoa cúc đồng tiền", "Gerbera Daisy", "Gerbera jamesonii"),
    SpeciesSpec("Hoa cẩm chướng", "Hoa cẩm chướng", "Carnation", "Dianthus caryophyllus"),
    SpeciesSpec("Hoa súng", "Hoa súng", "Water Lily", "Nymphaea spp"),
    SpeciesSpec("Hoa sen", "Hoa sen", "Lotus", "Nelumbo nucifera Gaertn"),
    SpeciesSpec("Hoa hồng", "Hoa hồng", "Rose", "Rosa"),
    SpeciesSpec("Hoa sứ", "Hoa sứ", "Frangipani", "Plumeria rubra"),
    SpeciesSpec("Hoa bìm bìm", "Hoa bìm bìm", "Morning Glory", "Ipomoea cairica"),
    SpeciesSpec("Hoa thược đơn", "Hoa thược đơn", "Single Dahlia", "Dahlia pinnata"),
    SpeciesSpec("Hoa bồ cầu", "Hoa bồ cầu", "Columbine", "Aquilegia vulgaris"),
    SpeciesSpec("Khoản đông hoa", "Khoản đông hoa", "Coltsfoot", "Tussilago farfara"),
    SpeciesSpec("Hoa hướng dương", "Hoa hướng dương", "Sunflower", "Helianthus annuus"),
    SpeciesSpec("Hoa cát cánh", "Hoa cát cánh", "Balloon Flower", "Platycodon grandiflorus"),
    SpeciesSpec("Hoa cúc Châu Phi", "Hoa cúc Châu Phi", "African Daisy", "Osteospermum"),
    SpeciesSpec("Hoa cúc huân chương", "Hoa cúc huân chương", "Gazania (Treasure Flower)", "Gazania rigens"),
    SpeciesSpec("Hoa sao nhái", "Hoa sao nhái", "Garden Cosmos", "Cosmos bipinnatus"),
    SpeciesSpec("Hoa lan hài mốc hồng", "Hoa lan hài mốc hồng", "Pink Lady's Slipper Orchid", "Paphiopedilum micranthum"),
    SpeciesSpec("Hoa cẩm quỳ hoàng gia", "Hoa cẩm quỳ hoàng gia", "Royal Tree Mallow", "Lavatera trimestris"),
    SpeciesSpec("Hoa anh túc California", "Hoa anh túc California", "California Poppy", "Eschscholzia californica"),
]

SPECIES_BY_FOLDER: Dict[str, SpeciesSpec] = {s.folder_name: s for s in SPECIES_CATALOG}
SPECIES_BY_NAME_VI: Dict[str, SpeciesSpec] = {s.name_vi: s for s in SPECIES_CATALOG}
