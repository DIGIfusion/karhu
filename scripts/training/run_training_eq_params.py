"""
Train an EquilibriumPredictorParams model: (shape, pedestal profile
parameters, global scalars) -> (p, qs, rbphi), trained through a frozen
gmax model that was trained without psi (run_training.py --no_psi).

Example:
    python run_training_eq_params.py --db_dirs <dir> -e 100 \
        -k ../../models/<gmax_model_dir> --c_logp1 0.1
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
    EquilibriumPredictorParams, train_model_eq_params, test_model_eq_params,
    load_model
)
from karhu import setup_logger, setup_dataset, split_dataset
from karhu import (
    plot_losses, plot_pred_vs_true, plot_confusion_matrix,
    get_regression_scores, get_classification_scores,)

# Constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_NAME = (f"model_{datetime.now():%Y%m%d_%H%M%S}"
             + os.environ.get("KARHU_RUN_TAG", ""))
SAVE_DIR = os.path.join(SCRIPT_DIR, "../../models", SAVE_NAME)


def main():
    """ Main function to train a model."""
    logger = logging.getLogger(__name__)
    start_time = datetime.now()
    logger.info("Starting.")
    logger.info("Device: %s", DEVICE)
    logger.info("System Version: %s", sys.version)
    logger.info("PyTorch Version: %s", torch.__version__)
    logger.info("NumPy Version: %s", np.__version__)

    parser = argparse.ArgumentParser(
        description="Train an equilibrium model from profile parameters")
    parser.add_argument("-e", "--epochs", type=int, help="Number of epochs for training")
    parser.add_argument("-k", "--karhu_path", type=str, required=True, help="Path to the gmax model (trained with --no_psi)")
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True, help="Paths to the database directories",)
    parser.add_argument("--seed", type=int, default=42, help="Random seed.",)
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate.",)
    parser.add_argument("--batch_size", type=int, default=256, help="Size of batch (training and validation sets).",)
    parser.add_argument("--profile_size", type=int, default=128, help="Number of points in the profiles.")
    parser.add_argument("--c_logp1", type=float, default=None, help="Constant logp1_transformation_c")

    args = parser.parse_args()
    logger.info(get_args_description(args))

    n_params = len(EquilibriumPredictorParams.PROFILE_PARAMS)
    eq_model_config = {
        "model_type": "eq_params",
        "profile_size": args.profile_size,
        "shape_size": 128,
        # profile parameters + b_mag, r_mag, Ip, beta_n, zeff, eps
        "scalar_inputs": n_params + 6,
        "conv_kernel_sizes": (7, 5, 3),
        "shape_out_channels": 32,
        "pool_kernel_size": 2,
        "fc_hidden_dims": (256,),
        "decoder_channels": (64, 32, 16),   # 3 stages: 16 -> 32 -> 64 -> 128
        "n_outputs": 3,                     # p, qs, rbphi
        "conv_dropout": 0.1,
        "fc_dropout": 0.1,
    }

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = EquilibriumPredictorParams(eq_model_config).to(DEVICE)

    karhu_model, karhu_model_config = load_model(args.karhu_path)
    if karhu_model_config.get("use_psi", True):
        raise ValueError(
            "The gmax model must be trained without psi (--no_psi).")
    if karhu_model_config["profile_size"] != args.profile_size:
        raise ValueError("profile_size does not match the gmax model.")
    karhu_model.to(DEVICE).eval()
    for param in karhu_model.parameters():
        param.requires_grad_(False)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # ======================== #
    # Setup data
    # ======================== #
    dataset_mappings = {
        "qs": "profiles/qs",
        "p": "profiles/p0",
        "rbphi": "profiles/rbphi",
        "shape": "profiles/boundary_polar",
        "gamma": "scalars/max_gr_mishka",
        "beta_n": "scalars/betan",
        "r_mag": "scalars/rmag",
        "b_mag": "scalars/bmag",
        "ip": "scalars/ip",
        "zeff": "scalars/zeff",
        "eps": "scalars/eps",
    }
    for name in EquilibriumPredictorParams.PROFILE_PARAMS:
        dataset_mappings[name] = f"scalars/{name}"

    dataset, data_config = setup_dataset(
        dir_paths=args.db_dirs,
        dataset_mappings=dataset_mappings,
        log_transformation_c=args.c_logp1)
    config = data_config | eq_model_config
    save_config(SAVE_DIR, config)

    test_ratio = 0.10
    train_ratio = 0.70
    val_ratio = 0.20
    train_data, val_data, test_data = split_dataset(
        dataset, train_ratio, val_ratio, test_ratio, base_seed=args.seed)

    logger.info("Training samples (%d%%): %d", int(train_ratio * 100), len(train_data),)
    logger.info("Validation samples (%d%%): %d", int(val_ratio * 100), len(val_data),)
    logger.info("Test samples (%d%%): %d", int(test_ratio * 100), len(test_data),)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=len(test_data), shuffle=False)

    # ======================== #
    # Train model
    # ======================== #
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
        checkpoint_path=os.path.join(SAVE_DIR, "best_model.pt"),
    )

    with open(os.path.join(SAVE_DIR, "losses.npy"), 'wb') as f:
        np.save(f, train_losses)
        np.save(f, val_losses)
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model.pt"))
    logger.info("Saved to: %s", SAVE_DIR)

    plot_losses(
        train_losses, val_losses,
        filename=os.path.join(SAVE_DIR, "training.png"))

    # ======================== #
    # Test data set
    # ======================== #
    logger.info("Evaluating TEST SET...")

    y_test, y_pred, gamma_test, gamma_pred = test_model_eq_params(
        model, karhu_model, test_loader, dataset=dataset, device=DEVICE)

    classification_metrics = get_classification_scores(
        y_true=gamma_test, y_pred=gamma_pred, threshold=0.03)
    for k, v in classification_metrics.items():
        logger.info(f"{k}: {v:.5f}")

    regression_metrics = get_regression_scores(gamma_test, gamma_pred)
    for k, v in regression_metrics.items():
        logger.info(f"{k}: {v:.5f}")

    filename = os.path.join(SAVE_DIR, "pred_vs_true_testset.png")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))

    plot_pred_vs_true(gamma_test, gamma_pred, ax=axs[0],)
    plot_confusion_matrix(
        ax=axs[1], y_true=gamma_test,
        y_pred=gamma_pred, threshold=0.03)

    plt.tight_layout()
    fig.savefig(filename)
    logger.info(f"Figure saved: {filename}")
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
