"""
Remake the pred-vs-true and confusion matrix plots of a trained model on
the same test set as in training. The test split is reproduced with
split_dataset(base_seed=--seed), so --db_dirs and --seed must be the ones
used in training (the log-transform constant and scaling parameters are
read from the model's model_config.json).

Supports gmax models and gmax ensembles, and eq_params models and eq_params
ensembles (the latter two need -k, the gmax model/ensemble they were trained
through; ensemble members are paired in sorted order).

Example:
    python remake_test_plots.py ../../models/<model_dir> --db_dirs <dir>
    python remake_test_plots.py ../../models/<eq_ens_dir> --db_dirs <dir> \
        -k ../../models/<gmax_ens_dir>
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from karhu import (
    setup_dataset, split_dataset, plot_pred_vs_true, plot_pred_vs_true_colored,
    plot_confusion_matrix, get_regression_scores, get_classification_scores)
from karhu.gmax import (
    GMaxPredictor, EquilibriumPredictorParams, test_model,
    test_model_eq_params)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GMAX_MAPPINGS = {
    "qs": "profiles/qs",
    "p": "profiles/p0",
    "rbphi": "profiles/rbphi",
    "shape": "profiles/boundary_polar",
    "gamma": "scalars/max_gr_mishka",
    "beta_n": "scalars/betan",
    "eps": "scalars/eps",
}


def load_members(model_dir, model_cls):
    """Return (list of models, config). Handles single and ensemble dirs."""
    with open(os.path.join(model_dir, "model_config.json"),
              encoding="utf-8") as f:
        config = json.load(f)
    if os.path.isfile(os.path.join(model_dir, "model.pt")):
        dirs = [model_dir]
    else:
        dirs = [os.path.join(model_dir, d) for d in sorted(os.listdir(model_dir))
                if os.path.isfile(os.path.join(model_dir, d, "model.pt"))]
    models = []
    for d in dirs:
        m = model_cls(config)
        m.load_state_dict(torch.load(
            os.path.join(d, "model.pt"), weights_only=True))
        models.append(m.to(DEVICE).eval())
    if not models:
        raise ValueError(f"No model.pt found in {model_dir}")
    return models, config


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", type=str, help="Model or ensemble directory")
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=42, help="Seed used in training (test split).")
    parser.add_argument("-k", "--karhu_path", type=str, default=None, help="gmax model/ensemble (for eq_params models)")
    parser.add_argument("--threshold", type=float, default=0.03)
    parser.add_argument("--out", type=str, default=None, help="Output image (default: <model_dir>/pred_vs_true_testset_remade.png)")
    args = parser.parse_args()

    with open(os.path.join(args.model_dir, "model_config.json"),
              encoding="utf-8") as f:
        cfg = json.load(f)
    is_eq = cfg.get("model_type") == "eq_params"

    if is_eq:
        if args.karhu_path is None:
            raise ValueError("eq_params models need -k/--karhu_path.")
        models, _ = load_members(args.model_dir, EquilibriumPredictorParams)
        karhu_models, _ = load_members(args.karhu_path, GMaxPredictor)
        if len(karhu_models) != len(models):
            if len(karhu_models) == 1:
                karhu_models = karhu_models * len(models)
            else:
                raise ValueError("Number of gmax and eq members differ.")
        mappings = {k: v for k, v in GMAX_MAPPINGS.items()
                    if k not in ("beta_n", "eps")}
        for name in EquilibriumPredictorParams.SCALAR_PARAMS:
            mappings[name] = f"scalars/{name}"
    else:
        models, _ = load_members(args.model_dir, GMaxPredictor)
        mappings = GMAX_MAPPINGS

    scaling = {k: tuple(v) for k, v in cfg["scaling_params"].items()}
    dataset, _ = setup_dataset(
        dir_paths=args.db_dirs, dataset_mappings=mappings,
        log_transformation_c=cfg.get("log_transformation_c"),
        scaling_params=scaling)
    _, _, test_data = split_dataset(dataset, 0.70, 0.20, 0.10,
                                    base_seed=args.seed)
    loader = DataLoader(test_data, batch_size=len(test_data), shuffle=False)
    print(f"Test samples: {len(test_data)}, members: {len(models)}")

    preds = []
    y_true = None
    for i, model in enumerate(models):
        if is_eq:
            _, _, y_true, y_pred = test_model_eq_params(
                model, karhu_models[i], loader, dataset=dataset, device=DEVICE)
        else:
            y_true, y_pred = test_model(
                model, loader, dataset=dataset, device=DEVICE)
        preds.append(y_pred)
    preds = np.stack(preds, axis=0)
    y_mean = preds.mean(axis=0)
    y_std = preds.std(axis=0) if len(models) > 1 else None

    for k, v in get_classification_scores(
            y_true=y_true, y_pred=y_mean, threshold=args.threshold).items():
        print(f"{k}: {v:.5f}")
    for k, v in get_regression_scores(y_true, y_mean).items():
        print(f"{k}: {v:.5f}")

    n_ax = 3 if y_std is not None else 2
    fig, axs = plt.subplots(1, n_ax, figsize=(14 if n_ax == 3 else 9, 4))
    if y_std is not None:
        plot_pred_vs_true(y_true, y_mean, y_std, ax=axs[0])
        plot_pred_vs_true_colored(y_true, y_mean, y_std, ax=axs[1])
    else:
        plot_pred_vs_true(y_true, y_mean, ax=axs[0])
    plot_confusion_matrix(
        ax=axs[-1], y_true=y_true, y_pred=y_mean, threshold=args.threshold)
    plt.tight_layout()
    out = args.out or os.path.join(
        args.model_dir, "pred_vs_true_testset_remade.png")
    fig.savefig(out)
    print(f"Figure saved: {out}")


if __name__ == "__main__":
    main()
