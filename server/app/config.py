# File: server/app/config.py
"""Application settings, loaded from environment / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_version: str = "1.0.0"
    azure_vision_endpoint: str = ""
    azure_vision_key: str = ""
    azure_cascade_only: bool = True
    reciclapi_key: str = ""
    log_level: str = "INFO"
    azure_caption: bool = False  # A38: also ask Azure for a caption (env AZURE_CAPTION)
    # Source weights (D-031). Renormalized over the sources that answer.
    w_local: float = Field(0.6, gt=0, le=1)
    w_azure: float = Field(0.4, gt=0, le=1)
    w_reciclapi: float = Field(0.2, gt=0, le=1)
    w_clip: float = Field(0.3, gt=0, le=1)  # A40, used only when CLIP_ENABLED=true
    ok_full_min: float = Field(0.52, gt=0, le=1)
    ok_partial_min: float = Field(0.55, gt=0, le=1)
    pipeline_ver: str = "v1"
    onnx_sequential: bool = True
    request_deadline_s: float = Field(12.0, gt=1.0, le=14.0)
    preproc_letterbox: bool = False
    hierarchical_v1: bool = False
    clip_enabled: bool = False
    clip2_enabled: bool = False
    sup_head_enabled: bool = False
    sup_head_alpha: float = Field(0.85, ge=0, le=1)
    agg_temperature: float = Field(1.0, gt=0, le=10)
    disagree_temperature: float = Field(1.15, gt=0, le=10)
    haz_peak_veto: float = Field(0.15, ge=0, le=1)
    haz_sum_veto: float = Field(0.20, ge=0, le=1)
    knn_enabled: bool = False
    knn_alpha: float = Field(0.65, ge=0, le=1)
    student_enabled: bool = False
    student_tier4_alpha: float = Field(0.55, ge=0, le=1)
    vit_t4_enabled: bool = False
    meta_stacker_enabled: bool = False
    conformal_v1: bool = False
    early_exit_enabled: bool = False
    crop_enabled: bool = False
    crop_alpha: float = Field(0.35, ge=0, le=1)
    ocr_enabled: bool = False
    ocr_alpha: float = Field(0.45, ge=0, le=1)
    modal_fallback_enabled: bool = False
    modal_timeout_s: float = Field(4.0, gt=0.2, le=4.0)
    modal_alpha: float = Field(0.50, ge=0, le=1)
    # Per-client /classify limit per minute (event mode raises it, A34). Default unchanged.
    rate_classify_per_min: int = Field(10, ge=1, le=600)
    max_image_bytes: int = 2 * 1024 * 1024
    contract_dir: Path = REPO_ROOT / "contract"
    content_dir: Path = REPO_ROOT / "content"


@lru_cache
def get_settings() -> Settings:
    return Settings()
