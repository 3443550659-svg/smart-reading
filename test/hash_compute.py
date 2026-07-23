"""哈希计算快速检查。"""
from indexing.storage import PdfBytesStore


def main() -> None:
    store = PdfBytesStore()
    samples = ["你好你好", "你好你好", "你好你d好", "你好你 好"]
    for text in samples:
        print(text, "->", store.compute_hash(text.encode("utf-8")))


if __name__ == "__main__":
    main()
