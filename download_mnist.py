"""下载 Michael Nielsen 示例项目提供的 MNIST 三分区数据。"""
import argparse
import gzip
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen


URL = "https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz"


def download(output):
    """写入临时文件并验证 gzip 完整性，避免覆盖现有数据。"""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Data already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    created = False
    try:
        # 独占创建临时文件，避免覆盖其他下载进程或遗留文件。
        with temporary.open("xb") as target:
            created = True
            with urlopen(URL, timeout=60) as source:
                shutil.copyfileobj(source, target)
        with gzip.open(temporary, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        # 排他创建目标文件，防止下载期间出现同名文件。
        with output.open("xb") as final:
            try:
                with temporary.open("rb") as source:
                    shutil.copyfileobj(source, final)
            except BaseException:
                final.close()
                output.unlink()
                raise
    finally:
        if created:
            temporary.unlink(missing_ok=True)
    print(f"Saved: {output}\nUncompressed SHA-256: {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "mnist.pkl.gz")
    args = parser.parse_args()
    download(args.output)


if __name__ == "__main__":
    main()
