"""
Train an ensemble of EquilibriumPredictorParams models, one per member of
a GMaxPredictor ensemble (trained with run_training_ensemble.py). Member i
of the equilibrium ensemble is trained through the frozen gmax member i.
At the end the pairs are evaluated together on the shared test set.

Example:
    python run_training_eq_params_ensemble.py --db_dirs <dir> -e 100 \
        -k ../../models/<gmax_ensemble_dir> --c_logp1 0.1
"""

import argparse
import os
import sys
import json
import logging
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import optim
from torch.utils.data import DataLoader

from karhu.gmax import (
    EquilibriumPredictorParams, GMaxPredictor, train_model_eq_params,
    test_model_eq_params,
)
from karhu import setup_logger, setup_dataset, split_dataset
from karhu import (
    plot_losses, plot_pred_vs_true, plot_pred_vs_true_colored,
    plot_uncertainty_vs_error, plot_coverage_curve, plot_uncertainty_histogram,
    plot_confusion_matrix, get_regression_scores, get_classification_scores,)

# Constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_NAME = (f"model_{datetime.now():%Y%m%d_%H%M%S}"
             + os.environ.get("KARHU_RUN_TAG", ""))
SAVE_DIR = os.path.join(SCRIPT_DIR, "../../models", SAVE_NAME)


def load_gmax_members(ensemble_dir):
    """Load the gmax ensemble members in sorted directory order."""
    with open(os.path.join(ensemble_dir, "model_config.json"),
              "r", encoding="utf-8") as f:
        model_config = json.load(f)
    member_dirs = sorted(
        d for d in os.listdir(ensemble_dir)
        if os.path.isfile(os.path.join(ensemble_dir, d, "model.pt")))
    members = []
    for d in member_dirs:
        model = GMaxPredictor(model_config)
        model.load_state_dict(torch.load(
            os.path.join(ensemble_dir, d, "model.pt"), weights_only=True))
        model.to(DEVICE).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        members.append(model)
    return member_dirs, members, model_config


def main():
    """ Main function to train the equilibrium ensemble."""
    logger = logging.getLogger(__name__)
    start_time = datetime.now()
    logger.info("Starting.")
    logger.info("Device: %s", DEVICE)
    logger.info("System Version: %s", sys.version)
    logger.info("PyTorch Version: %s", torch.__version__)
    logger.info("NumPy Version: %s", np.__version__)

    parser = argparse.ArgumentParser(
        description="Train an equilibrium ensemble from a gmax ensemble")
    parser.add_argument("-e", "--epochs", type=int, required=True, help="Number of epochs for training")
    parser.add_argument("-k", "--karhu_path", type=str, required=True, help="Path to the gmax ensemble directory (trained with run_training_ensemble.py)")
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True, help="Paths to the database directories",)
    parser.add_argument("--seed", type=int, default=42, help="Random seed.",)
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate.",)
    parser.add_argument("--batch_size", type=int, default=256, help="Size of batch (training and validation sets).",)
    parser.add_argument("--profile_size", type=int, default=128, help="Number of points in the profiles.")
    parser.add_argument("--c_logp1", type=float, default=None, help="Constant logp1_transformation_c")

    args = parser.parse_args()
    logger.info(get_args_description(args))

    member_names, karhu_models, karhu_config = load_gmax_members(
        args.karhu_path)
    if not karhu_models:
        raise ValueError("No ensemble members found in karhu_path.")
    if karhu_config["profile_size"] != args.profile_size:
        raise ValueError("profile_size does not match the gmax ensemble.")
    logger.info("Found %d gmax members: %s", len(karhu_models), member_names)

    n_params = len(EquilibriumPredictorParams.SCALAR_PARAMS)
    eq_model_config = {
        "model_type": "eq_params",
        "profile_size": args.profile_size,
        "shape_size": 128,
        "scalar_inputs": n_params,
        "conv_kernel_sizes": (7, 5, 3),
        "shape_out_channels": 32,
        "pool_kernel_size": 2,
        "fc_hidden_dims": (256,),
        "decoder_channels": (64, 32, 16),   # 3 stages: 16 -> 32 -> 64 -> 128
        "n_outputs": 3,                     # p, qs, rbphi
        "conv_dropout": 0.1,
        "fc_dropout": 0.1,
    }

    # ======================== #
    # Setup data
    # ======================== #
    dataset_mappings = {
        "qs": "profiles/qs",
        "p": "profiles/p0",
        "rbphi": "profiles/rbphi",
        "shape": "profiles/boundary_polar",
        "gamma": "scalars/max_gr_mishka",
    }
    for name in EquilibriumPredictorParams.SCALAR_PARAMS:
        dataset_mappings[name] = f"scalars/{name}"

    dataset, data_config = setup_dataset(
        dir_paths=args.db_dirs,
        dataset_mappings=dataset_mappings,
        log_transformation_c=args.c_logp1)
    config = data_config | eq_model_config
    save_config(SAVE_DIR, config)

    # Test set is shared by all members; train/val split varies per member
    test_ratio, train_ratio, val_ratio = 0.10, 0.70, 0.20

    gamma_preds = []
    gamma_test = None
    for i, (name, karhu_model) in enumerate(zip(member_names, karhu_models)):
        logger.info(
            f"==== Training equilibrium member {i + 1}/{len(karhu_models)} "
            f"(gmax {name}) ====")
        ens_seed = args.seed + i
        torch.manual_seed(ens_seed)
        np.random.seed(ens_seed)

        model = EquilibriumPredictorParams(eq_model_config).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=args.lr)

        train_data, val_data, test_data = split_dataset(
            dataset, train_ratio, val_ratio, test_ratio,
            base_seed=args.seed, ensemble_seed=ens_seed)
        logger.info("Samples: train %d, val %d, test %d",
                    len(train_data), len(val_data), len(test_data))
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(
            val_data, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(
            test_data, batch_size=len(test_data), shuffle=False)

        member_dir = os.path.join(SAVE_DIR, f"ensemble_{i}")
        os.makedirs(member_dir, exist_ok=True)

        train_losses, val_losses = train_model_eq_params(
            model=model,
            karhu_model=karhu_model,
            optimizer=optimizer,
            criterion=model.loss_fn,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            device=DEVICE,
            early_stopping=True,
            early_stopping_min_delta=0.00001,
            early_stopping_patience=20,
            checkpoint_path=os.path.join(member_dir, "best_model.pt"),
        )
        torch.save(model.state_dict(), os.path.join(member_dir, "model.pt"))
        with open(os.path.join(member_dir, "losses.npy"), "wb") as f:
            np.save(f, train_losses)
            np.save(f, val_losses)
        plot_losses(
            train_losses, val_losses,
            filename=os.path.join(member_dir, "training.png"))

        _, _, g_test, g_pred = test_model_eq_params(
            model, karhu_model, test_loader, dataset=dataset, device=DEVICE)
        gamma_test = g_test
        gamma_preds.append(g_pred)
        metrics = get_regression_scores(g_test, g_pred)
        logger.info(
            f"Member {i} metrics: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    # ======================== #
    # Ensemble evaluation
    # ======================== #
    logger.info("==== Evaluating ensemble ====")
    gamma_preds = np.stack(gamma_preds, axis=0)
    y_mean = gamma_preds.mean(axis=0)
    y_std = gamma_preds.std(axis=0)
    logger.info(f"ENSEMBLE mean predictive std: {y_std.mean():.5f}")
    logger.info(f"ENSEMBLE median predictive std: {np.median(y_std):.5f}")

    for k, v in get_classification_scores(
            y_true=gamma_test, y_pred=y_mean, threshold=0.03).items():
        logger.info(f"ENSEMBLE {k}: {v:.5f}")
    for k, v in get_regression_scores(gamma_test, y_mean).items():
        logger.info(f"ENSEMBLE {k}: {v:.5f}")

    filename = os.path.join(SAVE_DIR, "pred_vs_true_testset.png")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    plot_pred_vs_true(gamma_test, y_mean, y_std, ax=axs[0],)
    plot_pred_vs_true_colored(gamma_test, y_mean, y_std, ax=axs[1])
    plot_confusion_matrix(
        ax=axs[2], y_true=gamma_test, y_pred=y_mean, threshold=0.03)
    plt.tight_layout()
    fig.savefig(filename)
    logger.info(f"Figure saved: {filename}")

    filename = os.path.join(SAVE_DIR, "ensemble_uncertanty.png")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    plot_uncertainty_vs_error(y_std, np.abs(y_mean - gamma_test), ax=axs[0])
    plot_coverage_curve(gamma_test, y_mean, y_std, ax=axs[1])
    plot_uncertainty_histogram(y_std, ax=axs[2])
    plt.tight_layout()
    fig.savefig(filename)
    logger.info(f"Figure saved: {filename}")

    logger.info("Saved to: %s", SAVE_DIR)
    logger.info("Total runtime: %s", datetime.now() - start_time)


def get_args_description(args):
    """Get a description of the input arguments."""
    desc = []
    desc.append("\n=== Input arguments ===")
    for key, value in vars(args).items():
        desc.append(f"  {key}: {value}")
    desc.append("=======================")
    return "\n".join(desc)


def save_config(save_dir, config):
    with open(
        os.path.join(save_dir, "model_config.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(config, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    os.makedirs(SAVE_DIR, exist_ok=False)
    setup_logger(os.path.join(SAVE_DIR, "training.log"), "DEBUG")
    main()
