"""配置管理。"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class QaConfig:
    """QA 系统配置。"""

    chunk_size: int = 200
    chunk_overlap: int = 20
    chroma_root_dir: str = "./chroma_db"
    collection_prefix: str = "pdf_qa"
    embedding_model: str = "text-embedding-v1"
    temp_dir: str = "./temp"

    def __post_init__(self) -> None:
        for dir_path in [self.chroma_root_dir, self.temp_dir]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
