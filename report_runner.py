"""报告附录的运行入口：参数搜索、重复训练与单模型评价。"""
import argparse
from pathlib import Path
import numpy as np
import torch
from data import load_mnist
from experiments import run_bp, run_cnn, save_json
from robustness import describe, evaluate_saved


# 参数搜索和三次重复实验。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", type=Path, default=Path("reproduced_results"))
    args = parser.parse_args()
    # 结果保存到空目录。
    base = args.output
    if base.exists() and (not base.is_dir() or any(base.iterdir())):
        parser.error("--output must be a new or empty directory")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    splits, metadata = load_mnist(args.data)
    (base / "checkpoints").mkdir(parents=True, exist_ok=True)

    # 用两万张图像搜索学习率和批量大小。
    candidates = []
    for lr in [.0003, .001, .003]:
        for batch in [64, 128]:
            config = dict(name=f"tune_lr{lr}_b{batch}", lr=lr, batch=batch,
                          epochs=3, n_train=20000, seed=2026)
            candidates.append(run_cnn(config, splits, base, "cpu"))
    best = max(candidates, key=lambda r: (
        r["best_val_accuracy"], -r["selected_validation"]["loss"]))
    lr, batch = best["config"]["lr"], best["config"]["batch"]
    save_json(base / "selection.json", {"best": best["config"], "data": metadata})

    # 八组配置分别训练三次。
    bp_configs = [dict(name=name, loss=loss, l2=l2, lr=.8, batch=64, epochs=20)
                  for name, loss, l2 in [("bp_mse", "mse", 0.), ("bp_ce", "ce", 0.),
                                          ("bp_ce_l2", "ce", 5.)]]
    cnn_configs = [dict(name="cnn_relu_adam", lr=.001, batch=128),
                   dict(name="cnn_sigmoid_adam", lr=.001, batch=128,
                        activation="sigmoid"),
                   dict(name="cnn_relu_sgd", lr=.05, batch=128, optimizer="sgd"),
                   dict(name="cnn_tuned", lr=lr, batch=batch),
                   dict(name="cnn_augmentation", lr=lr, batch=batch, augment=True)]
    configs = bp_configs + [dict(c, epochs=8) for c in cnn_configs]
    records = []
    for seed in [2026, 2027, 2028]:
        folder = base if seed == 2026 else base / "repeats" / f"seed_{seed}"
        (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        for original in configs:
            config = dict(original, seed=seed)
            result = (run_bp(config, splits, folder) if config["name"].startswith("bp_")
                      else run_cnn(config, splits, folder, "cpu"))
            records.append((folder, result))
    # 按平均验证准确率选择模型。
    means = {c["name"]: np.mean([r["best_val_accuracy"] for _, r in records
                                if r["config"]["name"] == c["name"]]) for c in configs}
    selected = max(means, key=means.get)
    save_json(base / "final_model.json", {"name": selected, "validation_means": means})

    # 计算各次实验的测试结果。
    evaluated = [evaluate_saved(r, folder, splits, "cpu") for folder, r in records]
    models = []
    for config in configs:
        name = config["name"]
        runs = [r for r in evaluated if r["config"]["name"] == name]
        model = {"name": name, "runs": runs, "parameters": runs[0]["parameter_count"],
                 "train_accuracy": describe([
                     r["selected_train"]["accuracy"] for r in runs]),
                 "validation_accuracy": describe([
                     r["best_val_accuracy"] for r in runs]),
                 "test_accuracy": describe([r["test"]["accuracy"] for r in runs]),
                 "generalization_gap": describe([
                     r["selected_train"]["accuracy"] - r["best_val_accuracy"]
                     for r in runs])}
        if name.startswith("bp_"):
            model["weight_norm"] = describe([r["weight_frobenius_norm"] for r in runs])
        models.append(model)
        print(name, model["test_accuracy"]["mean"], model["test_accuracy"]["std"])
    save_json(base / "repeats" / "summary.json",
              {"selected_model": selected, "models": models})


if __name__ == "__main__":
    main()
