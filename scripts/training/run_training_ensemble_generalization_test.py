"""
Generalization test: train an ensemble on a random subset of at most
--n_samples samples from each directory in --db_dirs (all samples if a
directory has fewer). Members are trained in a loop, then evaluated on the
held-out test split and, optionally, on --extra_test_dataset.
"""

import argparse
import os
import sys
import json
import logging
from datetime import datetime
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
# import mlflow
# from dotenv import load_dotenv

# Custom libraries
from karhu import setup_logger
from karhu.gmax import GMaxPredictor, train_model, test_model
from karhu import (
    setup_dataset, split_dataset,
    plot_losses, plot_pred_vs_true, plot_pred_vs_true_colored,
    plot_uncertainty_vs_error, plot_coverage_curve, plot_uncertainty_histogram,
    plot_confusion_matrix, get_classification_scores,
    get_regression_scores)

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

    # Create argument parser
    parser = argparse.ArgumentParser(description="Train a CNN model")
    parser.add_argument("-e", "--epochs", type=int, help="Number of epochs for training", required=True)
    parser.add_argument("-m", "--model", type=str, help="ML model")
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True, help="Paths to the database directories",)

    # Optional arguments for second dataset mix
    parser.add_argument("--seed", type=int, default=42, help="Random seed.",)
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate.",)
    parser.add_argument("--beta1", type=float, default=0.9, help="Beta1.",)
    parser.add_argument("--beta2", type=float, default=0.999, help="Beta2.",)
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay.",)
    parser.add_argument("--batch_size", type=int, default=256, help="Size of batch (training and validation sets).",)
    parser.add_argument("--model_name", type=str, default="KARHU", help="Name of the model to MLFLOW.",)
    parser.add_argument("--n_samples", type=int, required=True, help="Max number of randomly drawn samples per db_dir.")
    parser.add_argument("--ensemble_size", type=int, default=3, help="Number of models in the ensemble.")
    parser.add_argument("--training_split", type=float, default=0.7, help="Fraction of the data used in training vs validation.")
    parser.add_argument("--c_logp1", type=float, default=None, help="Constant logp1_transformation_c")
    parser.add_argument("--profile_size", type=int, default=64, help="Number of points in the profiles.")
    parser.add_argument("--extra_test_dataset", type=str, required=False, default=None, help="Path to the test dataset directory",)

    args = parser.parse_args()
    logger.info(get_args_description(args))
    epochs = args.epochs

    # Setup model configuration
    # model_config = {
    #     "conv_input_sizes": (64, 64, 64, 128),
    #     "scalar_inputs": 2,
    #     "conv_kernel_sizes": (7, 5, 3),
    #     "out_channels": 32,
    #     "pool_kernel_size": 2,
    #     "fc_hidden_dims": (256, 128),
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
        log_transformation_c=args.c_logp1,
        max_samples_per_dir=args.n_samples,
        subsample_seed=args.seed)
    config = data_config | model_config
    save_config(SAVE_DIR, config)

    # Ratios for splitting data set. The test set is the same for all
    # members (fixed by --seed); the train/val split varies per member.
    test_ratio = 0.10
    train_ratio = args.training_split
    val_ratio = 1.0 - test_ratio - train_ratio

    ensemble_preds = []
    ensemble_metrics = []
    members = []

    for ens_id in range(args.ensemble_size):
        logger.info(
            f"==== Training ensemble member {ens_id + 1}/{args.ensemble_size} ====")

        # Different seed per ensemble member
        ens_seed = args.seed + ens_id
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

        member_dir = os.path.join(SAVE_DIR, f"ensemble_{ens_id}")
        os.makedirs(member_dir, exist_ok=True)

        train_losses, val_losses = train_model(
            model,
            optimizer,
            model.loss_fn,
            train_loader,
            val_loader,
            epochs=epochs,
            early_stopping=True,
            early_stopping_min_delta=1e-5,
            early_stopping_patience=20,
            dataset_mappings=dataset_mappings,
            checkpoint_path=os.path.join(member_dir, "best_model.pt"),
        )

        torch.save(model.state_dict(), os.path.join(member_dir, "model.pt"))
        with open(os.path.join(member_dir, "losses.npy"), 'wb') as f:
            np.save(f, train_losses)
            np.save(f, val_losses)
        plot_losses(
            train_losses,
            val_losses,
            filename=os.path.join(member_dir, "training.png")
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
        
        classification_metrics = get_classification_scores(
            y_true=y_test, y_pred=y_pred, threshold=0.03)
        for k, v in classification_metrics.items():
            logger.info(f"{k}: {v:.5f}")

        regression_metrics = get_regression_scores(y_test, y_pred)
        for k, v in regression_metrics.items():
            logger.info(f"{k}: {v:.5f}")

        # Plot prediction results
        filename = os.path.join(member_dir, "pred_vs_true_testset.png")
        fig, axs = plt.subplots(1, 2, figsize=(9, 4))

        plot_pred_vs_true(y_test, y_pred, ax=axs[0],)
        plot_confusion_matrix(
            ax=axs[1], y_true=y_test,
            y_pred=y_pred, threshold=0.03)

        plt.tight_layout()
        fig.savefig(filename)
        logger.info(f"Figure saved: {filename}")

        members.append(model)
        ensemble_preds.append(y_pred)
        metrics = get_regression_scores(y_test, y_pred)
        ensemble_metrics.append(metrics)

        logger.info(
            f"Member {ens_id} metrics: "
            + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )

    # ======================== #
    # Ensemble evaluation
    # ======================== #
    logger.info("==== Evaluating ensemble ====")

    ensemble_preds = np.stack(ensemble_preds, axis=0)
    y_pred_mean = ensemble_preds.mean(axis=0)
    y_pred_std = ensemble_preds.std(axis=0)  # epistemic uncertainty
    mean_uncertainty = y_pred_std.mean()
    median_uncertainty = np.median(y_pred_std)

    logger.info(f"ENSEMBLE mean predictive std: {mean_uncertainty:.5f}")
    logger.info(f"ENSEMBLE median predictive std: {median_uncertainty:.5f}")

    # mlflow.log_metric("ensemble_uncertainty_mean_std", mean_uncertainty)
    # mlflow.log_metric("ensemble_uncertainty_median_std", median_uncertainty)

    ensemble_scores = get_regression_scores(y_test, y_pred_mean)
    for k, v in ensemble_scores.items():
        logger.info(f"ENSEMBLE {k}: {v:.5f}")
        # mlflow.log_metric(f"ensemble_{k}", v)

    # Plot prediction results
    filename = os.path.join(SAVE_DIR, "pred_vs_true_testset.png")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))

    plot_pred_vs_true(y_test, y_pred_mean, y_pred_std, ax=axs[0],)
    plot_pred_vs_true_colored(
        y_test,
        y_pred_mean,
        y_pred_std,
        ax=axs[1])
    plot_confusion_matrix(
        ax=axs[2], y_true=y_test,
        y_pred=y_pred_mean, threshold=0.03)

    plt.tight_layout()
    fig.savefig(filename)
    logger.info(f"Figure saved: {filename}")

    # Plot prediction results
    filename = os.path.join(SAVE_DIR, "ensemble_uncertanty.png")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    abs_error = np.abs(y_pred_mean - y_test)
    plot_uncertainty_vs_error(y_pred_std, abs_error, ax=axs[0])
    plot_coverage_curve(y_test, y_pred_mean, y_pred_std, ax=axs[1])
    plot_uncertainty_histogram(y_pred_std, ax=axs[2])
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

        extra_preds = []
        for member in members:
            y_extra, y_pred_extra = test_model(
                member, extra_loader, dataset=extra_dataset, device=DEVICE)
            extra_preds.append(y_pred_extra)
        extra_preds = np.stack(extra_preds, axis=0)
        y_extra_mean = extra_preds.mean(axis=0)
        y_extra_std = extra_preds.std(axis=0)

        logger.info(
            f"EXTRA ENSEMBLE mean predictive std: {y_extra_std.mean():.5f}")
        classification_metrics = get_classification_scores(
            y_true=y_extra, y_pred=y_extra_mean, threshold=0.03)
        for k, v in classification_metrics.items():
            logger.info(f"EXTRA ENSEMBLE {k}: {v:.5f}")
        for k, v in get_regression_scores(y_extra, y_extra_mean).items():
            logger.info(f"EXTRA ENSEMBLE {k}: {v:.5f}")

        filename = os.path.join(SAVE_DIR, "pred_vs_true_testset_EXTRA.png")
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        plot_pred_vs_true(y_extra, y_extra_mean, y_extra_std, ax=axs[0],)
        plot_pred_vs_true_colored(
            y_extra, y_extra_mean, y_extra_std, ax=axs[1])
        plot_confusion_matrix(
            ax=axs[2], y_true=y_extra,
            y_pred=y_extra_mean, threshold=0.03)
        plt.tight_layout()
        fig.savefig(filename)
        logger.info(f"Figure saved: {filename}")

    # Plot ensemble losses
    fig, axs = plt.subplots(2, 1, figsize=(10, 10))
    for ens_id in range(args.ensemble_size):
        member_dir = os.path.join(SAVE_DIR, f"ensemble_{ens_id}")
        with open(os.path.join(member_dir, "losses.npy"), 'rb') as f:
            train_losses = np.load(f)
            val_losses = np.load(f)
            axs[0].plot(train_losses, label=f"{ens_id}")
            axs[1].plot(val_losses, label=f"{ens_id}")
    axs[0].set_yscale("log")
    axs[1].set_yscale("log")
    axs[0].set_ylabel("Training Loss (log)")
    axs[1].set_ylabel("Validation Loss (log)")
    axs[0].set_xlabel("Epochs")
    axs[1].set_xlabel("Epochs")
    axs[0].legend()
    axs[1].legend()
    axs[0].grid(True)
    axs[1].grid(True)
    plt.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR, "ensemble_losses.png"))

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
