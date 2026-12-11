"""
Deep Belief Nets from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Deep Belief Nets from Scratch in NumPy (Hinton, Osindero and Teh, 2006).

Story: train a smaller copy of the paper's network (784-256-256 with a 512-unit
top layer joined to 10 label units, against the paper's 784-500-500-2000) one
RBM at a time with contrastive divergence on 5,000 MNIST digits in balanced
mini-batches, classify 2,000 held-out digits by the free energy of each label,
and generate digits of every class by clamping a label, running the top-level
associative memory and making one down-pass. An independent classifier, trained
on real digits, scores the generated ones. Takes about a minute on a CPU.
"""
import numpy as np


def load_mnist(n_train, n_test, seed=0):
    """A random subset of MNIST as (x_train, y_train, x_test, y_test). Images are float64 arrays of shape (n, 784),
    one row per digit (the 28 x 28 pixels read row by row), with pixel intensities scaled to [0, 1]: 0 is the
    white background and 1 is full ink. Labels are int64 digits 0-9. The same seed always gives the same subset."""
    import dml_data
    ds = dml_data.load("mnist")
    rng = np.random.default_rng(seed)
    tr = rng.permutation(len(ds.y_train))[:n_train]
    te = rng.permutation(len(ds.y_test))[:n_test]
    x_train = ds.x_train[tr].reshape(len(tr), 784) / 255.0
    x_test = ds.x_test[te].reshape(len(te), 784) / 255.0
    return x_train, ds.y_train[tr].astype(np.int64), x_test, ds.y_test[te].astype(np.int64)


def balanced_batches(labels, rng, per_class=10):
    """The paper's balanced mini-batches: a list of int index arrays, each holding per_class examples of every digit
    class (100 indices for per_class = 10). The indices of each class are shuffled with rng.permutation, class 0
    first, and the number of batches is set by the rarest class, so a few examples are left out of every sweep."""
    labels = np.asarray(labels)
    by_class = [rng.permutation(np.flatnonzero(labels == d)) for d in range(10)]
    n_batches = min(len(idx) for idx in by_class) // per_class
    return [np.concatenate([idx[k * per_class:(k + 1) * per_class] for idx in by_class]) for k in range(n_batches)]


def train_judge(x, y, steps=300, lr=0.5):
    """An independent judge for generated digits, not part of the paper: multinomial logistic regression on real
    digits, trained by full-batch gradient descent from zero weights (deterministic). Returns (W, b)."""
    W = np.zeros((x.shape[1], 10))
    b = np.zeros(10)
    target = np.eye(10)[y]
    for _ in range(steps):
        z = x @ W + b
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p = p / p.sum(axis=1, keepdims=True)
        W -= lr * x.T @ (p - target) / len(x)
        b -= lr * (p - target).mean(axis=0)
    return W, b


def judge_digits(images, judge):
    """The judge's reading of each image (n, 784): an int array of digits."""
    W, b = judge
    return (np.asarray(images) @ W + b).argmax(axis=1)


def show_digits(images, scale=2):
    """Print digits side by side, each 28 x 28 image shrunk to 14 x 14 by averaging 2 x 2 blocks:
    '#' for ink above 0.5, '+' above 0.2, '.' otherwise."""
    small = [img.reshape(28 // scale, scale, 28 // scale, scale).mean(axis=(1, 3)) for img in images]
    for r in range(28 // scale):
        print("    " + "  ".join("".join("#" if v > 0.5 else ("+" if v > 0.2 else ".") for v in s[r]) for s in small))


def main():
    N_TRAIN, N_TEST = 5000, 2000
    SIZES, N_TOP = [256, 256], 512
    EPOCHS, TOP_EPOCHS, LR = 15, 30, 0.2
    N_GEN, N_GIBBS = 30, 200

    # ---- 1. Data ----
    x_train, y_train, x_test, y_test = load_mnist(N_TRAIN, N_TEST, seed=0)
    n_batches = len(balanced_batches(y_train, np.random.default_rng(0)))
    print(f"[1] MNIST subset: {N_TRAIN} training and {N_TEST} test digits, intensities in [0, 1]")
    print(f"    {n_batches} balanced mini-batches of 100 per sweep (10 of each digit), as in the paper (440 batches there)")

    # ---- 2. Greedy training, one RBM at a time ----
    rng = np.random.default_rng(1)
    dbn = train_dbn(x_train, y_train, SIZES, N_TOP, EPOCHS, TOP_EPOCHS, LR, rng)
    names = ["784 pixels -> 256 hidden", "256 -> 256 hidden", "256 + 10 labels -> 512 top"]
    print(f"\n[2] greedy training with CD-1, learning rate {LR} (our choice; the paper gives none)")
    print(f"    paper: 784-500-500-2000, 30 epochs per layer on 44,000 digits; here {EPOCHS} epochs for the two lower RBMs, {TOP_EPOCHS} for the top")
    for name, err in zip(names, dbn["errors"]):
        print(f"    RBM {name:<28} reconstruction error per case: epoch 1 {err[0]:.1f}, last epoch {err[-1]:.1f}")

    # ---- 3. Classification by free energy ----
    pred = classify(x_test, dbn)
    test_err = float((pred != y_test).mean())
    train_err = float((classify(x_train[:2000], dbn) != y_train[:2000]).mean())
    print("\n[3] classification: deterministic up-pass, then the label whose setting gives the lowest free energy")
    print(f"    test error {100 * test_err:.1f}% on {N_TEST} held-out digits (training digits: {100 * train_err:.1f}%)")
    print("    paper: 2.49% after greedy training of the full-size net on 44,000 digits, 1.25% after up-down fine-tuning")
    F = label_free_energies(up_pass(x_test[:3], dbn["layers"]), dbn["top"])
    for i in range(3):
        p = np.exp(-(F[i] - F[i].min()))
        p = p / p.sum()
        print(f"    test digit {i} (label {int(y_test[i])}): answer {int(F[i].argmin())}, p(answer) = {p.max():.2f}")

    # ---- 4. Generation from the associative memory ----
    judge = train_judge(x_train, y_train)
    judge_acc = float((judge_digits(x_test, judge) == y_test).mean())
    print(f"\n[4] generation: label clamped, {N_GIBBS} Gibbs iterations in the top RBM, one down-pass")
    print(f"    judge (logistic regression on real digits, not from the paper) reads real test digits correctly {100 * judge_acc:.0f}% of the time")
    gen_rng = np.random.default_rng(2)
    rows = []
    for n_gibbs in (0, N_GIBBS):
        hits = [float((judge_digits(generate(dbn, d, N_GEN, n_gibbs, gen_rng), judge) == d).mean()) for d in range(10)]
        rows.append(hits)
        print(f"    after {n_gibbs:>3} iterations: judge agrees with the clamped label {100 * np.mean(hits):.0f}% of the time (chance 10%); per digit "
              + " ".join(f"{d}:{100 * h:.0f}" for d, h in enumerate(hits)))
    print("    one generated digit per class:")
    samples = [generate(dbn, d, 1, N_GIBBS, gen_rng)[0] for d in range(10)]
    show_digits(samples[:5])
    print()
    show_digits(samples[5:])


if __name__ == "__main__":
    main()

