"""
Train a model. Set environment variables for MLFlow first.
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

from karhu import setup_logger
from karhu.gmax import (GMaxPredictor, train_model, test_model)
from karhu import (
    setup_dataset, split_dataset,
    plot_losses, get_regression_scores,
    plot_pred_vs_true, plot_confusion_matrix,
    get_classification_scores,
)


# Constants
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# SAVE_NAME   = f"model_{datetime.now():%Y%m%d_%H%M%S}"
# SAVE_DIR    = os.path.join(SCRIPT_DIR, "../models", SAVE_NAME)


def main():
    """ Main function to train a model."""
    start_time = datetime.now()

    # Create argument parser
    parser = argparse.ArgumentParser(description="Train a CNN model")
    parser.add_argument("-e", "--epochs", type=int, help="Number of epochs for training", required=True)
    parser.add_argument("-m", "--model", type=str, help="ML model")
    parser.add_argument("--ensemble_id", type=int, required=True)
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True, help="Paths to the database directories",)

    # Optional arguments for second dataset mix
    parser.add_argument("--seed", type=int, default=42, help="Random seed.",)
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate.",)
    parser.add_argument("--beta1", type=float, default=0.9, help="Beta1.",)
    parser.add_argument("--beta2", type=float, default=0.999, help="Beta2.",)
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay.",)
    parser.add_argument("--batch_size", type=int, default=256, help="Size of batch (training and validation sets).",)
    parser.add_argument("--model_name", type=str, default="KARHU-ensemble", help="Name of the model to MLFLOW.",)
    parser.add_argument("--training_split", type=float, default=0.7, help="Fraction of the data used in training vs validation.")
    parser.add_argument("--c_logp1", type=float, default=None, help="Constant logp1_transformation_c")
    parser.add_argument("--profile_size", type=int, default=64, help="Number of points in the profiles.")
    parser.add_argument("--extra_test_dataset", type=str, required=False, default=None, help="Path to the test dataset directory",)

    args = parser.parse_args()

    slurm_id = os.environ.get("SLURM_JOB_ID", "noslurm")
    SAVE_NAME = (f"model_{slurm_id}_ens{args.ensemble_id}"
                 + os.environ.get("KARHU_RUN_TAG", ""))
    SAVE_DIR = os.path.join(SCRIPT_DIR, "../../models", SAVE_NAME)
    os.makedirs(SAVE_DIR, exist_ok=False)

    setup_logger(os.path.join(SAVE_DIR, "training.log"), "DEBUG")
    logger = logging.getLogger(__name__)
    logger.info("Starting.")
    logger.info("Device: %s", DEVICE)
    logger.info("System Version: %s", sys.version)
    logger.info("PyTorch Version: %s", torch.__version__)
    logger.info("NumPy Version: %s", np.__version__)
    logger.info(get_args_description(args))

    # Setup model configuration
    # model_config = {
    #     "conv_input_sizes": (64, 64, 64, 128),
    #     "scalar_inputs": 2,
    #     "conv_kernel_sizes": (7, 5, 3),
    #     "out_channels": 16,
    #     "pool_kernel_size": 2,
    #     "fc_hidden_dims": (128, 64),
    #     "conv_dropout": 0.1,
    #     "fc_dropout": 0.2,
    # }
    model_config = {
        "n_profile_channels": 3,
        "profile_size": args.profile_size,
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

    # Load data
    dataset_mappings = {
        # "psi": "profiles/psi",
        "qs": "profiles/qs",
        "p": "profiles/p0",
        "rbphi": "profiles/rbphi",
        "shape": "profiles/boundary_polar",
        "gamma": "scalars/max_gr_mishka",
        "beta_n": "scalars/betan",
        # "r_mag": "scalars/rmag",
        # "b_mag": "scalars/bmag",
        "eps": "scalars/eps"
    }
    dataset, data_config = setup_dataset(
        dir_paths=args.db_dirs,
        dataset_mappings=dataset_mappings,
        log_transformation_c=args.c_logp1)
    config = data_config | model_config
    save_config(SAVE_DIR, config)

    # The test set is fixed by --seed; train/val split varies per member.
    test_ratio = 0.10
    train_ratio = args.training_split
    val_ratio = 1.0 - test_ratio - train_ratio

    ens_id = args.ensemble_id
    ens_seed = args.seed + ens_id

    logger.info(f"==== Training ensemble member {ens_id} ====")

    # Different seed per ensemble member
    torch.manual_seed(ens_seed)
    np.random.seed(ens_seed)

    # Create model
    model = GMaxPredictor(model_config).to(DEVICE)
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay
    )

    train_data, val_data, test_data = split_dataset(
        dataset, train_ratio, val_ratio, test_ratio,
        base_seed=args.seed, ensemble_seed=ens_seed)
    logger.info(
        "Samples: train %d, val %d, test %d",
        len(train_data), len(val_data), len(test_data))

    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False)

    # ======================== #
    # Train model
    # ======================== #

    train_losses, val_losses = train_model(
        model,
        optimizer,
        model.loss_fn,
        train_loader,
        val_loader,
        epochs=args.epochs,
        early_stopping=True,
        early_stopping_min_delta=1e-5,
        early_stopping_patience=70,
        dataset_mappings=dataset_mappings,
        checkpoint_path=os.path.join(SAVE_DIR, "best_model.pt"),
    )

    # Save member
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "model.pt"))
    plot_losses(
        train_losses,
        val_losses,
        filename=os.path.join(SAVE_DIR, "training.png")
    )

    # ======================== #
    # Test set evaluation
    # ======================== #
    test_loader = DataLoader(
        test_data,
        batch_size=len(test_data),
        shuffle=False
    )

    y_test, y_pred = test_model(
        model,
        test_loader,
        dataset=dataset,
        device=DEVICE
    )
    np.save(os.path.join(SAVE_DIR, "y_test.npy"), y_test)
    np.save(os.path.join(SAVE_DIR, "y_pred.npy"), y_pred)

    classification_metrics = get_classification_scores(
        y_true=y_test, y_pred=y_pred, threshold=0.03)
    for k, v in classification_metrics.items():
        logger.info(f"{k}: {v:.5f}")

    regression_metrics = get_regression_scores(y_test, y_pred)
    for k, v in regression_metrics.items():
        logger.info(f"{k}: {v:.5f}")

    # Plot prediction results
    filename = os.path.join(SAVE_DIR, "pred_vs_true_testset.png")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))

    plot_pred_vs_true(y_test, y_pred, ax=axs[0],)
    plot_confusion_matrix(
        ax=axs[1], y_true=y_test,
        y_pred=y_pred, threshold=0.03)

    plt.tight_layout()
    fig.savefig(filename)
    logger.info(f"Figure saved: {filename}")
    # ======================== #
    # EXTRA test data set
    # ======================== #
    if args.extra_test_dataset is not None:
        logger.info("Setting up EXTRA test dataset...")
        extra_dataset, _ = setup_dataset(
            dir_paths=[args.extra_test_dataset],
            dataset_mappings=dataset_mappings,
            log_transformation_c=args.c_logp1,
            scaling_params=dataset.scaling_params)
        logger.info(
            f"Evaluating EXTRA test dataset {args.extra_test_dataset} "
            f"({len(extra_dataset)} samples).")
        extra_loader = DataLoader(
            extra_dataset, batch_size=len(extra_dataset), shuffle=False)
        y_test, y_pred = test_model(
            model, extra_loader, dataset=extra_dataset, device=DEVICE)
        np.save(os.path.join(SAVE_DIR, "y_test_extra.npy"), y_test)
        np.save(os.path.join(SAVE_DIR, "y_pred_extra.npy"), y_pred)

        classification_metrics = get_classification_scores(
            y_true=y_test, y_pred=y_pred, threshold=0.03)
        for k, v in classification_metrics.items():
            logger.info(f"{k}: {v:.5f}")
        for k, v in get_regression_scores(y_test, y_pred).items():
            logger.info(f"{k}: {v:.5f}")

        filename = os.path.join(SAVE_DIR, "pred_vs_true_testset_EXTRA.png")
        fig, axs = plt.subplots(1, 2, figsize=(9, 4))
        plot_pred_vs_true(y_test, y_pred, ax=axs[0],)
        plot_confusion_matrix(
            ax=axs[1], y_true=y_test,
            y_pred=y_pred, threshold=0.03)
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
    main()
