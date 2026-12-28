"""Meaningful numerical checks for manual gradients and augmentation."""
import bootstrap  # noqa: F401
import numpy as np
import torch
from pathlib import Path
from bp_numpy import BPNetwork
from cnn import SmallCNN, random_translation


def main():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(4, 5)).astype(np.float64)
    y = np.array([0, 3, 7, 9])
    for loss in ("mse", "ce"):
        model = BPNetwork(sizes=(5, 3, 10), loss=loss, l2=2.)
        model.weights = [w.astype(np.float64) for w in model.weights]
        model.biases = [b.astype(np.float64) for b in model.biases]
        gw, gb = model.gradients(x, y)
        weights = [torch.tensor(w, requires_grad=True) for w in model.weights]
        biases = [torch.tensor(b, requires_grad=True) for b in model.biases]
        a = torch.tensor(x)
        for w, b in zip(weights, biases):
            z = a @ w + b
            a = torch.sigmoid(z)
        target = torch.nn.functional.one_hot(torch.tensor(y), 10).double()
        if loss == "mse":
            cost = .5 * (a-target).square().sum(1).mean()
        else:
            cost = torch.nn.functional.binary_cross_entropy_with_logits(
                z, target, reduction="sum") / len(y)
        cost = cost + model.l2 / (2 * 100) * sum(w.square().sum() for w in weights)
        cost.backward()
        errors = []
        for w, g, wt in zip(model.weights, gw, weights):
            errors.append(np.max(np.abs(
                g + model.l2 / 100 * w - wt.grad.numpy())))
        for g, bt in zip(gb, biases):
            errors.append(np.max(np.abs(g - bt.grad.numpy())))
        assert max(errors) < 1e-10, errors
        np.testing.assert_allclose(model.objective(x, y, 100), cost.item(), atol=1e-10)
        before = model.objective(x, y, 100)
        model.update(x, y, .01, 100)
        assert model.objective(x, y, 100) < before
        print(f"{loss}: gradient max absolute error={max(errors):.3e}; "
              "objective and descent pass")
    images = torch.zeros(32, 1, 28, 28)
    images[:, 0, 14, 14] = 1
    shifted = random_translation(images, torch.Generator().manual_seed(23))
    assert shifted.shape == images.shape
    assert torch.equal(shifted.sum((1, 2, 3)), torch.ones(32))
    loc = shifted[:, 0].nonzero()
    assert (loc[:, 1:] >= 12).all() and (loc[:, 1:] <= 16).all()
    for act in ("relu", "sigmoid"):
        model = SmallCNN(act)
        logits = model(images)
        assert logits.shape == (32, 10) and torch.isfinite(logits).all()
        torch.nn.functional.cross_entropy(logits, torch.arange(32) % 10).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in model.parameters())
    print("CNN shape, finite gradients, and zero-padded translations pass")
    from experiments import run_cnn
    invalid_calls = [lambda: BPNetwork(loss="crossentropy"),
                     lambda: BPNetwork(l2=-1.),
                     lambda: SmallCNN(activation="ReLu"),
                     lambda: run_cnn({"name": "invalid", "optimizer": "adma"},
                                     None, Path("."), "cpu")]
    for call in invalid_calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid algorithm configuration was silently accepted")
    print("Invalid loss, L2, activation and optimizer "
          "configurations are rejected")


if __name__ == "__main__":
    main()
