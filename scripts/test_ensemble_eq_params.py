"""
Evaluate a combined ensemble: GMaxPredictor ensemble + EquilibriumPredictorParams
ensemble. Eq member i is paired with gmax member i (the gmax member it was
trained through) is found from the "Using gmax member: <name>" line in the
eq member's training.log. The predicted gamma_max of each pair on the shared
test set is combined into an ensemble mean and std.

Each root may be either one folder with ensemble_*/model.pt members and a
model_config.json (run_training_*ensemble.py), or a folder of per-member
folders model_*_ensX/model.pt (parallel scripts, config in each member).
Each eq member is paired with the gmax member named in its training.log.

Use:
python scripts/test_ensemble_eq_params.py \
    --gmax_root models/<gmax_ensemble> --eq_root models/<eq_ensemble> \
    --db_dirs <dir> --output_dir models/<out> [--seed 42]


python scripts/test_ensemble_eq_params.py \
    --eq_root /scratch/project_2009007/ambrunc/dev_karhu/karhu/models/_models_ens10_EQ_ALL \
    --output_dir /scratch/project_2009007/ambrunc/dev_karhu/karhu/models/_models_ens10_EQ_ALL \
    --gmax_root /scratch/project_2009007/ambrunc/dev_karhu/karhu/models/_models_ens10_ALL  \
    --db_dirs /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_aug \
            /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_diiid \
            /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_jt60sa \
            /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_jet \
            /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_mastu \
            /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_tcv \
            /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_west


python scripts/test_ensemble_eq_params.py \
    --eq_root /scratch/project_2009007/ambrunc/dev_karhu/karhu/models/_models_ens10_EQ_JET \
    --output_dir /scratch/project_2009007/ambrunc/dev_karhu/karhu/models/_models_ens10_EQ_JET \
    --gmax_root /scratch/project_2009007/ambrunc/dev_karhu/karhu/models/_models_ens10_JET  \
    --db_dirs /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi128_theta128_scalars_2/db_jet

"""

import os
import re
import json
import argparse
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from karhu import setup_dataset, setup_logger, split_dataset
from karhu.gmax import (
    GMaxPredictor, EquilibriumPredictorParams, test_model_eq_params)
from karhu import (
    plot_pred_vs_true, plot_pred_vs_true_colored, plot_uncertainty_vs_error,
    plot_coverage_curve, plot_uncertainty_histogram, get_regression_scores,
    get_classification_scores, plot_confusion_matrix)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def find_members(root):
    """Return member dirs (containing model.pt) sorted by ensemble index."""
    found = []
    if os.path.isfile(os.path.join(root, "model.pt")):
        return [root]
    for d in os.listdir(root):
        p = os.path.join(root, d)
        if os.path.isfile(os.path.join(p, "model.pt")):
            found.append(p)
        elif os.path.isdir(p):
            found += [os.path.join(p, s) for s in os.listdir(p)
                      if os.path.isfile(os.path.join(p, s, "model.pt"))]

    def idx(path):
        m = re.findall(r"ens(?:emble_)?(\d+)", path)
        return int(m[-1]) if m else 0
    return sorted(found, key=idx)


def get_gmax_name(member_dir, root):
    """Read the gmax member name from 'Using gmax member: <name>' in the
    eq member's training.log (member dir first, then its parent/root)."""
    for d in (member_dir, os.path.dirname(member_dir), root):
        log = os.path.join(d, "training.log")
        if os.path.isfile(log):
            with open(log, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    m = re.search(r"Using gmax member:\s*(\S+)", line)
                    if m:
                        return m.group(1)
    return None


def load_ensemble(root, model_cls):
    """Load all members; config from the root or else the first member."""
    dirs = find_members(root)
    return load_members(dirs, root, model_cls)


def load_members(dirs, root, model_cls):
    if not dirs:
        raise ValueError(f"No model.pt found under {root}")
    models, config = [], None
    for d in dirs:
        for cand in (d, root):
            f = os.path.join(cand, "model_config.json")
            if os.path.isfile(f):
                with open(f, encoding="utf-8") as fh:
                    config = json.load(fh)
                break
        else:
            raise ValueError(f"No model_config.json for {d}")
        m = model_cls(config)
        m.load_state_dict(torch.load(
            os.path.join(d, "model.pt"), weights_only=True))
        models.append(m.to(DEVICE).eval())
    return models, config


def main():
    parser = argparse.ArgumentParser(description="Test a gmax + eq_params ensemble")
    parser.add_argument("--gmax_root", type=str, required=True, help="GMaxPredictor ensemble")
    parser.add_argument("--eq_root", type=str, required=True, help="EquilibriumPredictorParams ensemble")
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True, help="Paths to the database directories",)
    parser.add_argument("--output_dir", type=str, required=True, help="Where to store ensemble results")
    parser.add_argument("--seed", type=int, default=42, help="Seed used in training (test split).")
    parser.add_argument("--threshold", type=float, default=0.03)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    setup_logger(os.path.join(args.output_dir, "ensemble_test.log"))
    logger = logging.getLogger(__name__)
    logger.info("Starting combined ensemble evaluation, device: %s", DEVICE)

    eq_dirs = find_members(args.eq_root)
    eq_models, eq_config = load_members(
        eq_dirs, args.eq_root, EquilibriumPredictorParams)

    # Pair each eq model with the gmax member it was trained through
    gmax_all = find_members(args.gmax_root)
    gmax_by_name = {os.path.basename(d): d for d in gmax_all}
    gmax_dirs = []
    for i, d in enumerate(eq_dirs):
        name = get_gmax_name(d, args.eq_root)
        if name is None:
            if len(gmax_all) != len(eq_dirs):
                raise ValueError(
                    f"No 'Using gmax member' line for {d} and member counts differ")
            logger.warning("No 'Using gmax member' line for %s; pairing by index", d)
            name = os.path.basename(gmax_all[i])
        if name not in gmax_by_name:
            raise ValueError(
                f"gmax member '{name}' (used by {d}) not in {args.gmax_root}")
        gmax_dirs.append(gmax_by_name[name])
        logger.info("%s <- gmax %s", os.path.basename(d), name)
    if len(set(gmax_dirs)) != len(gmax_dirs):
        logger.warning("Some gmax members are used by more than one eq model")
    gmax_models, _ = load_members(gmax_dirs, args.gmax_root, GMaxPredictor)
    for m in gmax_models:
        for p in m.parameters():
            p.requires_grad_(False)
    logger.info("Found %d gmax/eq pairs", len(eq_models))

    dataset_mappings = {
        "qs": "profiles/qs",
        "p": "profiles/p0",
        "rbphi": "profiles/rbphi",
        "shape": "profiles/boundary_polar",
        "gamma": "scalars/max_gr_mishka",
    }
    for name in EquilibriumPredictorParams.SCALAR_PARAMS:
        dataset_mappings[name] = f"scalars/{name}"

    scaling_params = {k: tuple(v) for k, v in eq_config["scaling_params"].items()}
    dataset, _ = setup_dataset(
        dir_paths=args.db_dirs,
        dataset_mappings=dataset_mappings,
        scaling_params=scaling_params,
        log_transformation_c=eq_config.get("log_transformation_c"))
    _, _, test_data = split_dataset(
        dataset, 0.70, 0.20, 0.10, base_seed=args.seed)
    logger.info("Test samples: %d", len(test_data))
    test_loader = DataLoader(
        test_data, batch_size=len(test_data), shuffle=False)

    preds = []
    y_test = None
    for i, (eq, gm) in enumerate(zip(eq_models, gmax_models)):
        _, _, y_test, y_pred = test_model_eq_params(
            eq, gm, test_loader, dataset=dataset, device=DEVICE)
        preds.append(y_pred)
        scores = get_regression_scores(y_test, y_pred)
        logger.info("Pair %d: %s", i, ", ".join(
            f"{k}={v:.4f}" for k, v in scores.items()))
    preds = np.stack(preds, axis=0)
    y_mean = preds.mean(axis=0)
    y_std = preds.std(axis=0)

    logger.info("Mean predictive std: %.5f", y_std.mean())
    logger.info("Median predictive std: %.5f", np.median(y_std))
    for k, v in get_regression_scores(y_test, y_mean).items():
        logger.info("ENSEMBLE %s: %.5f", k, v)
    for k, v in get_classification_scores(
            y_true=y_test, y_pred=y_mean, threshold=args.threshold).items():
        logger.info("ENSEMBLE %s: %.5f", k, v)

    filename = os.path.join(args.output_dir, "pred_vs_true.png")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    plot_pred_vs_true(y_test, y_mean, y_pred_std=y_std, ax=axs[0])
    plot_pred_vs_true_colored(y_test, y_mean, y_std, ax=axs[1])
    plot_confusion_matrix(
        ax=axs[2], y_true=y_test, y_pred=y_mean, threshold=args.threshold)
    fig.tight_layout()
    plt.savefig(filename)
    logger.info(f"Figure saved: {filename}")

    filename = os.path.join(args.output_dir, "uncertainty.png")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    plot_uncertainty_vs_error(y_std, np.abs(y_mean - y_test), ax=axs[0])
    plot_coverage_curve(y_test, y_mean, y_std, ax=axs[1])
    plot_uncertainty_histogram(y_std, ax=axs[2])
    fig.tight_layout()
    plt.savefig(filename)
    logger.info(f"Figure saved: {filename}")

    np.save(os.path.join(args.output_dir, "y_test.npy"), y_test)
    np.save(os.path.join(args.output_dir, "y_pred_mean.npy"), y_mean)
    np.save(os.path.join(args.output_dir, "y_pred_std.npy"), y_std)
    logger.info("Ensemble evaluation complete")


if __name__ == "__main__":
    main()
