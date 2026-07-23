"""PDF 内容哈希。"""
import hashlib


class PdfBytesStore:
    """按文件内容计算 MD5。"""

    def compute_hash(self, pdf_bytes: bytes) -> str:
        return hashlib.md5(pdf_bytes).hexdigest()

    def compute_hash_from_file(self, file_path: str) -> str:
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
