# -*- coding: utf-8 -*-
"""Gói quản trị hệ CSDL đặc trưng ảnh bông hoa (PostgreSQL + pgvector)."""

from src.db.config import (
    DATABASE_DIR,
    DATASET_DIR,
    PROJECT_ROOT,
    SCALER_PATH,
    SCHEMA_PATH,
    SPECIES_BY_FOLDER,
    SPECIES_BY_NAME_VI,
    SPECIES_CATALOG,
    DatabaseConfig,
    SpeciesSpec,
)
from src.db.connection import apply_schema, get_connection
from src.db.repository import FlowerDatabaseManager, ImageFeatureRecord

__all__ = [
    "DATABASE_DIR",
    "DATASET_DIR",
    "PROJECT_ROOT",
    "SCALER_PATH",
    "SCHEMA_PATH",
    "SPECIES_BY_FOLDER",
    "SPECIES_BY_NAME_VI",
    "SPECIES_CATALOG",
    "DatabaseConfig",
    "SpeciesSpec",
    "apply_schema",
    "get_connection",
    "FlowerDatabaseManager",
    "ImageFeatureRecord",
]
