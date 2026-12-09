"""
Train a model.
--c_logp1 0.01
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
# from torch import nn
from torch import optim
from torch.utils.data import DataLoader

# Import model from KARHU
from karhu.gmax import (
    GMaxPredictor, EquilibriumPredictor,
    train_model_eq, test_model_eq,
    load_model, load_ensemble_model
)
# Custom libraries
from karhu import setup_logger, setup_dataset, split_dataset
from karhu import (
    plot_losses, plot_pred_vs_true, plot_confusion_matrix,
    get_regression_scores, get_classification_scores,)

# Constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_NAME = f"model_{datetime.now():%Y%m%d_%H%M%S}"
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

    # Create argument parser
    parser = argparse.ArgumentParser(description="Train a CNN model")
    parser.add_argument("-e", "--epochs", type=int, help="Number of epochs for training")
    parser.add_argument("-m", "--model", type=str, help="ML model")
    parser.add_argument("-k", "--karhu_path", type=str, help="Path to the KARHU model")
    # parser.add_argument("--dataset_dir", type=str, required=True, help="Path to the training dataset directory",)
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True, help="Paths to the database directories",)
    
    # Optional arguments for second dataset mix
    parser.add_argument("--seed", type=int, default=42, help="Random seed.",)
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate.",)
    parser.add_argument("--batch_size", type=int, default=256, help="Size of batch (training and validation sets).",)
    parser.add_argument("--model_name", type=str, default="KARHU", help="Name of the model to MLFLOW.",)
    parser.add_argument("--castor", action="store_true", help="Use CASTOR growth rate.")
    parser.add_argument("--c_logp1", type=float, default=None, help="Constant logp1_transformation_c")

    args = parser.parse_args()
    logger.info(get_args_description(args))

    # New setup
    karhu_model_dir = args.karhu_path
    # eq_model_config = {
    #     "conv_input_sizes": (64, 64, 64, 128),
    #     "scalar_inputs": 6,
    #     "conv_kernel_sizes": (7, 5, 3),
    #     "out_channels": 16,
    #     "pool_kernel_size": 2,
    #     "fc_hidden_dims": 128,
    #     "conv_dropout": 0.0,
    #     "fc_dropout": 0.0,
    # }
    # karhu_model_config = {
    #     "conv_input_sizes": (64, 64, 64, 128),
    #     "scalar_inputs": 2,
    #     "conv_kernel_sizes": (7, 5, 3),
    #     "out_channels": 32,
    #     "pool_kernel_size": 2,
    #     "fc_hidden_dims": (256, 128),
    #     "conv_dropout": 0.0,
    #     "fc_dropout": 0.0,
    # }

    eq_model_config = {
        "n_profile_channels": 4,        # ne, Te, Ti, psi
        "profile_size": 64,
        "shape_size": 128,
        "scalar_inputs": 6,             # b_mag, r_mag, Ip, beta_n, zeff, eps
        "conv_kernel_sizes": (7, 5, 3),
        "profile_out_channels": 64,
        "shape_out_channels": 32,
        "pool_kernel_size": 2,
        "fc_hidden_dims": (256,),
        "decoder_channels": (64, 32, 16),   # 3 stages: 8 -> 16 -> 32 -> 64
        "n_outputs": 3,                 # p, qs, rbphi
        "conv_dropout": 0.1,
        "fc_dropout": 0.1,
    }
    karhu_model_config = {
        "n_profile_channels": 4,
        "profile_size": 64,
        "shape_size": 128,
        "scalar_inputs": 2,
        "conv_kernel_sizes": (7, 5, 3),
        # "conv_kernel_sizes": (21, 15, 7),
        "profile_out_channels": 64,
        "shape_out_channels": 32,
        "pool_kernel_size": 2,
        "fc_hidden_dims": (128, 128, 64),
        "conv_dropout": 0.0,
        "fc_dropout": 0.1,
    }

    model = EquilibriumPredictor(eq_model_config)

    # karhu_models, karhu_model_config = load_ensemble_model(ensemble_dir)
    # karhu_model = karhu_models[0]

    karhu_model, karhu_model_config = load_model(karhu_model_dir)

    epochs = args.epochs
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # ======================== #
    # Setup data
    # ======================== #

    # Load dataset(s)
    dataset_mappings = {
        "psi": "profiles/psi",
        "qs": "profiles/qs",
        "p": "profiles/p0",
        "rbphi": "profiles/rbphi",
        "shape": "profiles/boundary_polar",
        "gamma": "scalars/max_gr_mishka",
        "beta_n": "scalars/betan",
        "ne": "profiles/ne",
        "Te": "profiles/Te",
        "Ti": "profiles/Ti",
        "pr": "profiles/preal",
        "r_mag": "scalars/rmag",
        "b_mag": "scalars/bmag",
        "ip": "scalars/ip",
        "beta_n": "scalars/betan",
        "zeff": "scalars/zeff",
        "eps": "scalars/eps",
    }
    dataset, data_config = setup_dataset(
        dir_paths=args.db_dirs,
        dataset_mappings=dataset_mappings,
        log_transformation_c=args.c_logp1)
    config = data_config | eq_model_config
    save_config(SAVE_DIR, config)

    # Ratios for splitting data set
    test_ratio = 0.10
    train_ratio = 0.70
    val_ratio = 0.20
    train_data, val_data, test_data = split_dataset(
        dataset, train_ratio, val_ratio, test_ratio, base_seed=args.seed)

    logger.info("Training samples (%d%%): %d", int(train_ratio * 100), len(train_data),)
    logger.info("Validation samples (%d%%): %d", int(val_ratio * 100), len(val_data),)
    logger.info("Test samples (%d%%): %d", int(test_ratio * 100), len(test_data),)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=len(test_data), shuffle=False)

    # ======================== #
    # Train model
    # ======================== #

    # Train equilibrium model
    train_losses, val_losses = train_model_eq(
        model=model,
        karhu_model=karhu_model,
        optimizer=optimizer,
        criterion=model.loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        early_stopping=True,
        early_stopping_min_delta=0.00001,
        early_stopping_patience=20,
        checkpoint_path=os.path.join(SAVE_DIR, "best_model.pt"),
    )

    # Save model
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model.pt"))
    logger.info("Saved to: %s", SAVE_DIR)

    # Plot losses and save fig
    plot_losses(
        train_losses, val_losses,
        filename=os.path.join(SAVE_DIR, "training.png"))

    # ======================== #
    # Test data set
    # ======================== #
    logger.info("Evaluating TEST SET...")

    y_test, y_pred, gamma_test, gamma_pred = test_model_eq(
        model, karhu_model, test_loader, dataset=dataset, device=DEVICE)

    classification_metrics = get_classification_scores(
        y_true=gamma_test, y_pred=gamma_pred, threshold=0.03)
    for k, v in classification_metrics.items():
        logger.info(f"{k}: {v:.5f}")

    regression_metrics = get_regression_scores(gamma_test, gamma_pred)
    for k, v in regression_metrics.items():
        logger.info(f"{k}: {v:.5f}")

    # Plot prediction results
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
