"""读取 MNIST 数据。"""
from pathlib import Path
import gzip
import pickle
import numpy as np


# 保留原来的数据划分和像素取值。
def load_mnist(path=None):
    project = Path(__file__).resolve().parent
    root = project.parent
    if path is None:
        data_dir = root / "neural-networks-and-deep-learning-master" / "data"
        # 同时兼容普通文件和课程材料解压后形成的同名文件夹。
        candidates = [project / "data" / "mnist.pkl.gz", project / "data" / "mnist.pkl",
                      data_dir / "mnist.pkl", data_dir / "mnist.pkl.gz",
                      data_dir / "mnist.pkl" / "mnist.pkl"]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError("MNIST file not found; run python download_mnist.py or pass --data")
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    # latin1 用于读取旧版 pickle 文件。
    with opener(path, "rb") as stream:
        raw = pickle.load(stream, encoding="latin1")
    splits = []
    for x, y in raw:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if x.shape != (len(y), 784) or not np.isfinite(x).all():
            raise ValueError("Invalid MNIST shape or nonfinite image")
        if x.min() < 0 or x.max() > 1 or y.min() < 0 or y.max() > 9:
            raise ValueError("Invalid MNIST range")
        splits.append((x, y))
    if len(splits) != 3:
        raise ValueError("Expected train, validation, test splits")
    return splits, {"path": str(path),
                    "sizes": [len(y) for _, y in splits],
                    "pixel_range": [float(splits[0][0].min()),
                                    float(splits[0][0].max())]}
