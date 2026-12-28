"""用验证集选择概率平均集成与平移预测方案。"""
import bootstrap  # 加载当前作业使用的依赖
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cnn import SmallCNN
from data import load_mnist
from experiments import save_json

ROOT = Path(__file__).resolve().parent
SEEDS = [2026, 2027, 2028]
MODEL_GROUPS = {
    "dropout": ["cnn_aug_dropout"],
    "diverse": ["cnn_augmentation", "cnn_aug_dropout"],
}
VIEWS = {
    "original": [(0, 0)],
    "cross": [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
    "square": [(dy, dx) for dy in [-1, 0, 1] for dx in [-1, 0, 1]],
}


# 固定位移采用零填充，避免循环平移把边缘像素移到另一侧。
def translate_view(x, dy, dx):
    h, w = x.shape[-2:]
    padded = F.pad(x, (1, 1, 1, 1))
    return padded[:, :, 1-dy:1-dy+h, 1-dx:1-dx+w]


# 从三个预先固定的随机种子加载检查点，所有模型均关闭 Dropout。
def load_members(group, base=ROOT / "results"):
    members = []
    for name in MODEL_GROUPS[group]:
        for seed in SEEDS:
            folder = base if seed == 2026 else base / "repeats" / f"seed_{seed}"
            result = json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))
            model = SmallCNN("relu", result["config"].get("dropout", 0.))
            model.load_state_dict(torch.load(folder / "checkpoints" / (name + ".pt"),
                                             map_location="cpu", weights_only=True))
            members.append(model.eval())
    return members


# 对模型和图像视图的 Softmax 概率取等权平均。
@torch.inference_mode()
def predict_ensemble(members, images, views, batch=256):
    output = []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start:start+batch]).reshape(-1, 1, 28, 28)
        probability = torch.zeros((len(x), 10))
        for model in members:
            for dy, dx in views:
                probability += model(translate_view(x, dy, dx)).softmax(dim=1)
        output.append((probability / (len(members) * len(views))).numpy())
    return np.concatenate(output)


# 从同一组预测概率计算准确率、交叉熵、混淆矩阵与类别召回率。
def probability_metrics(probability, labels):
    pred = probability.argmax(axis=1)
    cm = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
    true_probability = probability[np.arange(len(labels)), labels]
    return {"accuracy": float((pred == labels).mean()),
            "loss": float(-np.log(np.maximum(true_probability, 1e-12)).mean()),
            "correct": int(cm.trace()), "n": len(labels), "confusion": cm.tolist(),
            "per_class_recall": (cm.diagonal() / cm.sum(axis=1)).tolist()}


# 先固定候选、只用验证集选择，再评价所选方案的测试表现。
def run_ensemble(splits, base=ROOT / "results"):
    output = base / "ensemble"
    output.mkdir(parents=True, exist_ok=True)
    plan = {"seeds": SEEDS, "groups": MODEL_GROUPS, "views": VIEWS,
            "selection": "validation accuracy, then validation cross entropy"}
    save_json(output / "plan.json", plan)
    candidates = []
    for group in MODEL_GROUPS:
        members = load_members(group, base)
        for view, shifts in VIEWS.items():
            started = time.perf_counter()
            probability = predict_ensemble(members, splits[1][0], shifts)
            candidate = {"group": group, "view": view, "members": len(members),
                         "views": len(shifts), "forwards": len(members) * len(shifts),
                         "validation": probability_metrics(probability, splits[1][1]),
                         "validation_seconds": time.perf_counter() - started}
            candidates.append(candidate)
            np.save(output / f"validation_{group}_{view}.npy", probability)
            print(group, view, candidate["validation"]["accuracy"], flush=True)
    selected = max(candidates, key=lambda c: (
        c["validation"]["accuracy"], -c["validation"]["loss"]))
    save_json(output / "selection.json", selected)
    members = load_members(selected["group"], base)
    started = time.perf_counter()
    probability = predict_ensemble(members, splits[2][0], VIEWS[selected["view"]])
    result = {"plan": plan, "candidates": candidates, "selected": selected,
              "test": probability_metrics(probability, splits[2][1]),
              "test_seconds": time.perf_counter() - started}
    np.save(output / "test_probabilities.npy", probability)
    np.save(output / "test_predictions.npy", probability.argmax(axis=1))
    save_json(output / "summary.json", result)
    print("Selected:", selected["group"], selected["view"],
          "test:", result["test"]["accuracy"], flush=True)
    return result


# 单独运行集成实验时沿用原有数据划分和四线程 CPU 环境。
if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    splits, _ = load_mnist()
    run_ensemble(splits)
