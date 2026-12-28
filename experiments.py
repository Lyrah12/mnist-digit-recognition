"""Reproducible MNIST study. Tune on validation only; test in finalize only.

Usage: python experiments.py --stage all [--data trusted.pkl] [--device cpu]
Stages and checkpoints are resumable. Use a new --output for a fresh run.
"""
import bootstrap  # noqa: F401 -- optional local dependencies, before numpy/torch
import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from bp_numpy import BPNetwork
from cnn import SmallCNN, random_translation
from data import load_mnist


# 先写临时文件再替换，保存配置、训练曲线及评价结果。
def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)


# 仅在配置完全一致时复用已有结果。
def cached_result(path, config):
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["config"] != config:
        raise ValueError(
            f"Configuration changed for {path.stem}; use a new --output")
    return result


# 固定随机种子和确定性计算设置。
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


# 关闭梯度与 Dropout，在原始图像上逐批评价 CNN。
@torch.no_grad()
def evaluate_cnn(model, split, device, return_predictions=False):
    model.eval()
    x, y = split
    loss, correct, predictions = 0., 0, []
    for start in range(0, len(y), 512):
        xb = torch.from_numpy(x[start:start+512]).reshape(-1, 1, 28, 28).to(device)
        yb = torch.from_numpy(y[start:start+512]).to(device)
        logits = model(xb)
        loss += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
        pred = logits.argmax(1)
        correct += (pred == yb).sum().item()
        if return_predictions:
            predictions.extend(pred.cpu().tolist())
    result = {"loss": loss / len(y), "accuracy": correct / len(y)}
    return (result, np.array(predictions)) if return_predictions else result


# 计算手写 BP 的平均评价目标（含 L2 项）和分类准确率。
def evaluate_bp(model, split, n_train):
    x, y = split
    loss, correct = 0., 0
    for start in range(0, len(y), 1000):
        xb, yb = x[start:start+1000], y[start:start+1000]
        loss += len(yb) * model.objective(xb, yb, n_train)
        correct += int((model.predict(xb) == yb).sum())
    return {"loss": loss / len(y), "accuracy": correct / len(y)}


# 训练手写 BP，并按验证准确率及验证目标函数值保存检查点。
def run_bp(config, splits, output):
    name = config["name"]
    path = output / (name + ".json")
    if path.exists():
        return cached_result(path, config)
    model = BPNetwork(loss=config["loss"], l2=config["l2"], seed=config["seed"])
    x, y = splits[0]
    rng = np.random.default_rng(config["seed"] + 1)
    history, best_key, best_state, best_epoch = [], None, None, 0
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        order = rng.permutation(len(y))
        for start in range(0, len(y), config["batch"]):
            ix = order[start:start+config["batch"]]
            model.update(x[ix], y[ix], config["lr"], len(y))
        train = evaluate_bp(model, splits[0], len(y))
        # 验证目标包含正则项，分母沿用训练集样本数。
        val = evaluate_bp(model, splits[1], len(y))
        history.append({"epoch": epoch, "train_loss": train["loss"],
                        "train_accuracy": train["accuracy"],
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"]})
        key = (val["accuracy"], -val["loss"])
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            best_state = ([w.copy() for w in model.weights],
                          [b.copy() for b in model.biases])
        print(f'{name} {epoch:02d} train={train["accuracy"]:.4f} '
              f'val={val["accuracy"]:.4f}', flush=True)
    model.weights, model.biases = best_state
    state = {**{f"w{i}": w for i, w in enumerate(model.weights)},
             **{f"b{i}": b for i, b in enumerate(model.biases)}}
    np.savez(output / "checkpoints" / (name + ".npz"), **state)
    result = {"config": config, "history": history, "best_epoch": best_epoch,
              "best_val_accuracy": best_key[0],
              "parameter_count": model.parameter_count,
              "elapsed_seconds": time.perf_counter() - started,
              "selected_train": evaluate_bp(model, splits[0], len(y)),
              "selected_validation": evaluate_bp(model, splits[1], len(y))}
    save_json(path, result)
    return result


# 训练 CNN，分别控制打乱与增强随机数，保留验证集所选参数。
def run_cnn(config, splits, output, device):
    name = config["name"]
    if config.get("optimizer", "adam") not in ("adam", "sgd"):
        raise ValueError("optimizer must be 'adam' or 'sgd'")
    path = output / (name + ".json")
    if path.exists():
        return cached_result(path, config)
    seed_all(config["seed"])
    model = SmallCNN(config.get("activation", "relu"),
                     config.get("dropout", 0.)).to(device)
    # 权重衰减仅作用于权重，不作用于偏置。
    groups = [{"params": [p for n, p in model.named_parameters()
                          if n.endswith("weight")],
               "weight_decay": config.get("weight_decay", 0.)},
              {"params": [p for n, p in model.named_parameters() if n.endswith("bias")],
               "weight_decay": 0.}]
    if config.get("optimizer", "adam") == "adam":
        optimizer = torch.optim.Adam(groups, lr=config["lr"])
    else:
        optimizer = torch.optim.SGD(groups, lr=config["lr"], momentum=.9)
    n_train = config.get("n_train", len(splits[0][1]))
    subset_rng = np.random.default_rng(2026)
    ix = subset_rng.permutation(len(splits[0][1]))[:n_train]
    x = torch.from_numpy(splits[0][0][ix]).reshape(-1, 1, 28, 28).to(device)
    y = torch.from_numpy(splits[0][1][ix]).to(device)
    order_rng = torch.Generator(device=device).manual_seed(config["seed"] + 1)
    augment_rng = torch.Generator(device=device).manual_seed(config["seed"] + 2)
    history, best_key, best_state, best_epoch = [], None, None, 0
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        order = torch.randperm(len(y), generator=order_rng, device=device)
        loss_sum, correct = 0., 0
        for start in range(0, len(y), config["batch"]):
            idx = order[start:start+config["batch"]]
            xb, yb = x[idx], y[idx]
            if config.get("augment", False):
                xb = random_translation(xb, augment_rng)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
        val = evaluate_cnn(model, splits[1], device)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(y),
                        "train_accuracy": correct / len(y),
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"]})
        key = (val["accuracy"], -val["loss"])
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        print(f'{name} {epoch:02d} loss={loss_sum/len(y):.4f} '
              f'val={val["accuracy"]:.4f}', flush=True)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    torch.save(best_state, output / "checkpoints" / (name + ".pt"))
    model.load_state_dict(best_state)
    result = {"config": config, "history": history, "best_epoch": best_epoch,
              "best_val_accuracy": best_key[0],
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "elapsed_seconds": elapsed,
              "selected_train": evaluate_cnn(model, splits[0], device),
              "selected_validation": evaluate_cnn(model, splits[1], device)}
    save_json(path, result)
    return result


def finalize(splits, output, device):
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    names = ["bp_mse", "bp_ce", "bp_ce_l2", "cnn_relu_adam", "cnn_sigmoid_adam",
             "cnn_relu_sgd", "cnn_tuned", "cnn_augmentation", "cnn_aug_dropout"]
    candidates = [json.loads((output / (n + ".json")).read_text(encoding="utf-8")) for n in names]
    winner = max(candidates, key=lambda r: (r["best_val_accuracy"],
                                           -r["selected_validation"]["loss"]))
    # Freeze the final model selection before evaluating any test images.
    save_json(output / "final_model.json", {"name": winner["config"]["name"],
              "selection_metric": "validation accuracy, validation loss on ties",
              "validation_accuracy": winner["best_val_accuracy"],
              "best_epoch": winner["best_epoch"]})
    results = []
    for name in names:
        path = output / (name + ".json")
        r = json.loads(path.read_text(encoding="utf-8"))
        c = r["config"]
        if name.startswith("bp_"):
            model = BPNetwork(loss=c["loss"], l2=c["l2"], seed=c["seed"])
            with np.load(output / "checkpoints" / (name + ".npz")) as state:
                model.weights = [state[f"w{i}"] for i in range(2)]
                model.biases = [state[f"b{i}"] for i in range(2)]
            metrics = evaluate_bp(model, splits[2], len(splits[0][1]))
            pred = model.predict(splits[2][0])
        else:
            model = SmallCNN(c.get("activation", "relu"), c.get("dropout", 0.)).to(device)
            model.load_state_dict(torch.load(output / "checkpoints" / (name + ".pt"),
                                            weights_only=True, map_location=device))
            metrics, pred = evaluate_cnn(model, splits[2], device, True)
        y = splits[2][1]
        confusion = np.bincount(y * 10 + pred, minlength=100).reshape(10, 10)
        r["test"] = {**metrics, "correct": int((pred == y).sum()), "n": len(y),
                     "confusion": confusion.tolist(),
                     "per_class_recall": (confusion.diagonal() / confusion.sum(1)).tolist()}
        np.save(output / (name + "_predictions.npy"), pred)
        save_json(path, r)
        results.append(r)
    save_json(output / "summary.json", {"selection": selection, "runs": results})
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "parameters", "best_epoch", "train_accuracy", "validation_accuracy",
                         "test_accuracy", "correct", "seconds"])
        for r in results:
            writer.writerow([r["config"]["name"], r["parameter_count"], r["best_epoch"],
                             r["selected_train"]["accuracy"], r["best_val_accuracy"],
                             r["test"]["accuracy"], r["test"]["correct"], r["elapsed_seconds"]])
    print('Final test results saved to', output / 'summary.csv', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "bp", "tune", "cnn", "finalize"], default="all")
    parser.add_argument("--data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output = args.output
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    splits, meta = load_mnist(args.data)
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "numpy": np.__version__, "platform": platform.platform(), "device": args.device,
           "cpu": platform.processor(), "threads": args.threads, "data": meta,
           "date": "2026-10-20", "protocol": "validation selects; test only in finalize"}
    env_path = output / "environment.json"
    if not env_path.exists():
        save_json(env_path, env)
    if args.stage in ("all", "bp"):
        for name, loss, l2 in [("bp_mse", "mse", 0.), ("bp_ce", "ce", 0.),
                               ("bp_ce_l2", "ce", 5.)]:
            run_bp(dict(name=name, loss=loss, l2=l2, lr=.8, batch=64,
                        epochs=20, seed=2026), splits, output)
    if args.stage in ("all", "tune"):
        candidates = []
        for lr in [.0003, .001, .003]:
            for batch in [64, 128]:
                c = dict(name=f"tune_lr{lr}_b{batch}", lr=lr, batch=batch,
                         epochs=3, n_train=20000, seed=2026)
                candidates.append(run_cnn(c, splits, output, args.device))
        best = max(candidates, key=lambda r: (r["best_val_accuracy"],
                                              -r["selected_validation"]["loss"]))
        save_json(output / "selection.json", {"metric": "max validation accuracy, min validation CE on ties",
                  "budget": "20000 fixed training images, 3 epochs, full 10000 validation images",
                  "candidates": [r["config"]["name"] for r in candidates],
                  "best": best["config"], "best_val_accuracy": best["best_val_accuracy"]})
    if args.stage in ("all", "cnn"):
        chosen = json.loads((output / "selection.json").read_text(encoding="utf-8"))["best"]
        configs = [dict(name="cnn_relu_adam", lr=.001, batch=128),
                   dict(name="cnn_sigmoid_adam", lr=.001, batch=128, activation="sigmoid"),
                   dict(name="cnn_relu_sgd", lr=.05, batch=128, optimizer="sgd"),
                   dict(name="cnn_tuned", lr=chosen["lr"], batch=chosen["batch"]),
                   dict(name="cnn_augmentation", lr=chosen["lr"], batch=chosen["batch"], augment=True),
                   dict(name="cnn_aug_dropout", lr=chosen["lr"], batch=chosen["batch"],
                        augment=True, dropout=.25)]
        for c in configs:
            c.update(epochs=8, seed=2026)
            run_cnn(c, splits, output, args.device)
    if args.stage in ("all", "finalize"):
        finalize(splits, output, args.device)


if __name__ == "__main__":
    main()
