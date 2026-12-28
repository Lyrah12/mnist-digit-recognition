"""Repeat the nine fixed model configurations with seeds 2026, 2027, 2028.

Existing seed-2026 runs are reused. Hyperparameters are frozen before the new
training runs. Checkpoints are selected on validation accuracy; tests are
evaluated after all repeat training is complete.
"""
import bootstrap  # noqa: F401
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from bp_numpy import BPNetwork
from cnn import SmallCNN
from data import load_mnist
from experiments import run_bp, run_cnn, evaluate_bp, evaluate_cnn, save_json

ROOT = Path(__file__).resolve().parent
SEEDS = [2026, 2027, 2028]


# 对三个随机种子的结果计算均值与样本标准差。
def describe(values):
    values = np.asarray(values, dtype=float)
    return {"values": values.tolist(), "mean": float(values.mean()),
            "std": float(values.std(ddof=1))}


# 载入验证集所选检查点，计算测试指标与 BP 权重范数。
def evaluate_saved(result, folder, splits, device):
    config = result["config"]
    name = config["name"]
    if name.startswith("bp_"):
        model = BPNetwork(loss=config["loss"], l2=config["l2"], seed=config["seed"])
        with np.load(folder / "checkpoints" / (name + ".npz")) as state:
            model.weights = [state[f"w{i}"] for i in range(2)]
            model.biases = [state[f"b{i}"] for i in range(2)]
        result["weight_frobenius_norm"] = float(np.sqrt(
            sum(np.square(w).sum() for w in model.weights)))
        metrics = evaluate_bp(model, splits[2], len(splits[0][1]))
        pred = model.predict(splits[2][0])
    else:
        model = SmallCNN(config.get("activation", "relu"),
                         config.get("dropout", 0.)).to(device)
        model.load_state_dict(torch.load(folder / "checkpoints" / (name + ".pt"),
                                        weights_only=True, map_location=device))
        metrics, pred = evaluate_cnn(model, splits[2], device, True)
    labels = splits[2][1]
    cm = np.bincount(labels * 10 + pred, minlength=100).reshape(10, 10)
    result["test"] = {**metrics, "correct": int(cm.trace()), "n": len(labels),
                      "confusion": cm.tolist(),
                      "per_class_recall": (cm.diagonal() / cm.sum(1)).tolist()}
    np.save(folder / (name + "_predictions.npy"), pred)
    # 保留种子 2026 的原始实验记录，其他重复结果写回各自目录。
    if config["seed"] != 2026:
        save_json(folder / (name + ".json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data")
    parser.add_argument("--train-seed", type=int, choices=SEEDS,
                        help="Internal worker: train one seed without evaluating tests")
    parser.add_argument("--train-model", help="Internal worker: restrict training to one configuration")
    args = parser.parse_args()
    if args.train_model and args.train_seed is None:
        parser.error("--train-model requires --train-seed")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    base = ROOT / "results"
    output = base / "repeats"
    output.mkdir(exist_ok=True)
    original = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    splits, metadata = load_mnist(args.data)
    plan = {"seeds": SEEDS, "configurations": [r["config"] for r in original["runs"]],
            "device": args.device, "threads": args.threads,
            "selection": "highest validation accuracy, lower validation loss on ties",
            "test_protocol": "evaluate fixed configurations after all repeat training"}
    plan_path = output / "plan.json"
    if plan_path.exists():
        previous = json.loads(plan_path.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in plan.items()):
            raise ValueError("Repeat plan changed; preserve the original plan and use another directory")
    else:
        save_json(plan_path, plan)
    if args.train_seed is None:
        workers = []
        for seed in SEEDS[1:]:
            folder = output / f"seed_{seed}"
            names = [r["config"]["name"] for r in original["runs"]]
            if all((folder / (name + ".json")).exists() for name in names):
                continue
            command = [sys.executable, str(Path(__file__).resolve()), "--device", args.device,
                       "--threads", str(args.threads), "--train-seed", str(seed)]
            if args.data:
                command += ["--data", args.data]
            stream = (output / f"worker_{seed}.log").open("w", encoding="utf-8")
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            workers.append((process, stream, seed))
            print("Training worker started for seed",seed,flush=True)
        for process, stream, seed in workers:
            code = process.wait()
            stream.close()
            if code:
                raise RuntimeError(f"Training worker for seed {seed} failed with exit code {code}")
    records = []
    for seed in (SEEDS if args.train_seed is None else [args.train_seed]):
        folder = base if seed == 2026 else output / f"seed_{seed}"
        (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        for original_run in original["runs"]:
            if args.train_model and original_run["config"]["name"] != args.train_model:
                continue
            config = {**original_run["config"], "seed": seed}
            print(f'REPEAT seed={seed} model={config["name"]}', flush=True)
            run = (run_bp(config, splits, folder) if config["name"].startswith("bp_") else
                   run_cnn(config, splits, folder, args.device))
            records.append((folder, run))
    if args.train_seed is not None:
        return
    # Freeze the configuration ranking by mean validation accuracy before tests.
    model_names = [r["config"]["name"] for r in original["runs"]]
    means = {name: float(np.mean([r["best_val_accuracy"] for _, r in records
                                  if r["config"]["name"] == name])) for name in model_names}
    selected = max(model_names, key=lambda name: means[name])
    save_json(output / "final_model.json", {"name": selected, "validation_accuracy_mean": means[selected],
              "representative_seed": 2026, "criterion": "mean validation accuracy over three seeds"})
    evaluated = [evaluate_saved(r, folder, splits, args.device) for folder, r in records]
    models = []
    for name in model_names:
        runs = [r for r in evaluated if r["config"]["name"] == name]
        model = {"name": name, "runs": runs, "parameters": runs[0]["parameter_count"],
                 "train_accuracy": describe([r["selected_train"]["accuracy"] for r in runs]),
                 "validation_accuracy": describe([r["best_val_accuracy"] for r in runs]),
                 "test_accuracy": describe([r["test"]["accuracy"] for r in runs]),
                 "generalization_gap": describe([r["selected_train"]["accuracy"]-r["best_val_accuracy"] for r in runs]),
                 "seconds": describe([r["elapsed_seconds"] for r in runs])}
        if name.startswith("bp_"):
            model["weight_norm"] = describe([r["weight_frobenius_norm"] for r in runs])
        models.append(model)
    comparisons = [("bp_ce", "bp_mse"), ("bp_ce_l2", "bp_ce"),
                   ("cnn_relu_adam", "cnn_sigmoid_adam"), ("cnn_relu_sgd", "cnn_relu_adam"),
                   ("cnn_tuned", "cnn_relu_adam"), ("cnn_augmentation", "cnn_tuned"),
                   ("cnn_aug_dropout", "cnn_augmentation")]
    lookup = {m["name"]: m for m in models}
    differences = [{"a": a, "b": b, "test_difference": describe(
                    np.array(lookup[a]["test_accuracy"]["values"])-lookup[b]["test_accuracy"]["values"])}
                   for a, b in comparisons]
    result = {"seeds": SEEDS, "plan": plan, "selected_model": selected,
              "representative_seed": 2026, "models": models, "paired_differences": differences}
    save_json(output / "summary.json", result)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "train_mean", "train_std", "validation_mean", "validation_std",
                         "test_mean", "test_std", "seed2026", "seed2027", "seed2028"])
        for m in models:
            writer.writerow([m["name"],m["train_accuracy"]["mean"],m["train_accuracy"]["std"],
                             m["validation_accuracy"]["mean"],m["validation_accuracy"]["std"],
                             m["test_accuracy"]["mean"],m["test_accuracy"]["std"],*m["test_accuracy"]["values"]])
    print("Three-seed repeat study complete. Selected configuration:",selected,flush=True)


if __name__ == "__main__":
    main()
