"""
Train ONE EquilibriumPredictorParams model, paired with member
--ensemble_id of a GMaxPredictor ensemble (parallel version of
run_training_eq_params_ensemble.py, meant for SLURM array jobs).
The gmax member is frozen; the train/val split uses the same
ensemble seed as in run_training_ensemble.py (seed + ensemble_id).

Example:
    python run_training_eq_params_ensemble_parallel.py --db_dirs <dir> \
        -e 100 -k ../../models/<gmax_ensemble_dir> --ensemble_id 0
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
    plot_losses, plot_pred_vs_true, plot_confusion_matrix,
    get_regression_scores, get_classification_scores,)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_gmax_member(ensemble_dir, index):
    """Load member `index` (sorted directory order) of a gmax ensemble."""
    with open(os.path.join(ensemble_dir, "model_config.json"),
              "r", encoding="utf-8") as f:
        model_config = json.load(f)
    member_dirs = sorted(
        d for d in os.listdir(ensemble_dir)
        if os.path.isfile(os.path.join(ensemble_dir, d, "model.pt")))
    if index >= len(member_dirs):
        raise ValueError(
            f"ensemble_id {index} >= number of gmax members "
            f"({len(member_dirs)}).")
    model = GMaxPredictor(model_config)
    model.load_state_dict(torch.load(
        os.path.join(ensemble_dir, member_dirs[index], "model.pt"),
        weights_only=True))
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return member_dirs[index], model, model_config


def main():
    start_time = datetime.now()

    parser = argparse.ArgumentParser(
        description="Train one eq_params model for one gmax ensemble member")
    parser.add_argument("-e", "--epochs", type=int, required=True, help="Number of epochs for training")
    parser.add_argument("-k", "--karhu_path", type=str, required=True, help="Path to the gmax ensemble directory")
    parser.add_argument("--ensemble_id", type=int, required=True)
    parser.add_argument("--db_dirs", type=str, nargs="+", required=True, help="Paths to the database directories",)
    parser.add_argument("--seed", type=int, default=42, help="Random seed.",)
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate.",)
    parser.add_argument("--batch_size", type=int, default=256, help="Size of batch (training and validation sets).",)
    parser.add_argument("--profile_size", type=int, default=128, help="Number of points in the profiles.")
    parser.add_argument("--c_logp1", type=float, default=None, help="Constant logp1_transformation_c")
    args = parser.parse_args()

    slurm_id = os.environ.get("SLURM_JOB_ID", "noslurm")
    save_name = (f"model_eq_{slurm_id}_ens{args.ensemble_id}"
                 + os.environ.get("KARHU_RUN_TAG", ""))
    save_dir = os.path.join(SCRIPT_DIR, "../../models", save_name)
    os.makedirs(save_dir, exist_ok=False)

    setup_logger(os.path.join(save_dir, "training.log"), "DEBUG")
    logger = logging.getLogger(__name__)
    logger.info("Starting.")
    logger.info("Device: %s", DEVICE)
    logger.info("System Version: %s", sys.version)
    logger.info("PyTorch Version: %s", torch.__version__)
    logger.info("NumPy Version: %s", np.__version__)
    logger.info(get_args_description(args))

    member_name, karhu_model, karhu_config = load_gmax_member(
        args.karhu_path, args.ensemble_id)
    if karhu_config["profile_size"] != args.profile_size:
        raise ValueError("profile_size does not match the gmax ensemble.")
    logger.info("Using gmax member: %s", member_name)

    eq_model_config = {
        "model_type": "eq_params",
        "profile_size": args.profile_size,
        "shape_size": 128,
        "scalar_inputs": len(EquilibriumPredictorParams.SCALAR_PARAMS),
        "conv_kernel_sizes": (7, 5, 3),
        "shape_out_channels": 32,
        "pool_kernel_size": 2,
        "fc_hidden_dims": (256,),
        "decoder_channels": (64, 32, 16),
        "n_outputs": 3,                     # p, qs, rbphi
        "conv_dropout": 0.1,
        "fc_dropout": 0.1,
    }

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
    save_config(save_dir, data_config | eq_model_config)

    ens_seed = args.seed + args.ensemble_id
    torch.manual_seed(ens_seed)
    np.random.seed(ens_seed)

    model = EquilibriumPredictorParams(eq_model_config).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    train_data, val_data, test_data = split_dataset(
        dataset, 0.70, 0.20, 0.10,
        base_seed=args.seed, ensemble_seed=ens_seed)
    logger.info("Samples: train %d, val %d, test %d",
                len(train_data), len(val_data), len(test_data))
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(
        test_data, batch_size=len(test_data), shuffle=False)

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
        checkpoint_path=os.path.join(save_dir, "best_model.pt"),
    )
    torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
    with open(os.path.join(save_dir, "losses.npy"), "wb") as f:
        np.save(f, train_losses)
        np.save(f, val_losses)
    plot_losses(train_losses, val_losses,
                filename=os.path.join(save_dir, "training.png"))

    # Test set evaluation (shared by all members)
    _, _, gamma_test, gamma_pred = test_model_eq_params(
        model, karhu_model, test_loader, dataset=dataset, device=DEVICE)
    np.save(os.path.join(save_dir, "y_test.npy"), gamma_test)
    np.save(os.path.join(save_dir, "y_pred.npy"), gamma_pred)

    for k, v in get_classification_scores(
            y_true=gamma_test, y_pred=gamma_pred, threshold=0.03).items():
        logger.info(f"{k}: {v:.5f}")
    for k, v in get_regression_scores(gamma_test, gamma_pred).items():
        logger.info(f"{k}: {v:.5f}")

    filename = os.path.join(save_dir, "pred_vs_true_testset.png")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    plot_pred_vs_true(gamma_test, gamma_pred, ax=axs[0],)
    plot_confusion_matrix(
        ax=axs[1], y_true=gamma_test, y_pred=gamma_pred, threshold=0.03)
    plt.tight_layout()
    fig.savefig(filename)
    logger.info(f"Figure saved: {filename}")
    logger.info("Total runtime: %s", datetime.now() - start_time)


def get_args_description(args):
    """Get a description of the input arguments."""
    desc = ["\n=== Input arguments ==="]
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
