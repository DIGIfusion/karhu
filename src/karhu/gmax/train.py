"""
 python -u scripts/training/run_training_eq.py -e 10 -m test-eq --db_dirs /scratch/project_2009007/ambrunc/dev_karhu
/karhu-training/db_psi075_1d2/db_aug/ /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi075_1d2/db_diiid/ /scratch/project_2009007/ambru
nc/dev_karhu/karhu-training/db_psi075_1d2/db_jet/ /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi075_1d2/db_jt60sa/ /scratch/project_
2009007/ambrunc/dev_karhu/karhu-training/db_psi075_1d2/db_mastu/ /scratch/project_2009007/ambrunc/dev_karhu/karhu-training/db_psi075_1d2/db_tcv/
"""
import time
import logging
import numpy as np
import torch

from karhu.addon_stopping import EarlyStopping
from .model import get_ensemble_prediction


logger = logging.getLogger(__name__)


def train_model(
    model,
    optimizer,
    criterion,
    train_loader,
    val_loader,
    dataset_mappings: dict,
    epochs=200,
    device: str = "cpu",
    early_stopping: bool = False,
    early_stopping_patience: int = 3,
    early_stopping_min_delta: float = 1e-3,
    checkpoint_path: str = None,
):
    """Train the model with the given parameters.
    Args:
        model: The model to be trained.
        optimizer: The optimizer for the model.
        criterion: The loss function.
        train_loader: DataLoader for the training data.
        val_loader: DataLoader for the validation data.
        epochs (int): Number of epochs to train the model.
        device (str): Device to use for training ('cpu' or 'cuda').
        early_stopping (bool): Whether to use early stopping.
        early_stopping_patience (int): Number of epochs with no
            improvement after which training will be stopped.
        early_stopping_min_delta (float): Minimum change in the
            monitored quantity to qualify as an improvement.
    Returns:
        tuple: Training and validation losses for each epoch.
    """
    start_time = time.time()
    train_losses, val_losses = [], []
    if early_stopping:
        logger.info(
            f"Early stopping constraints: patience={early_stopping_patience}, "
            + f"min_delta={early_stopping_min_delta}"
        )
        # Early stopping
        early_stopper = EarlyStopping(
            patience=early_stopping_patience, delta=early_stopping_min_delta,
            checkpoint_path=checkpoint_path)

    loss_dict_epoch = {}
    for epoch in range(epochs):
        start_time_epoch = time.time()
        # Training phase
        model.train()
        running_loss = 0.0
        for data in train_loader:
            # Move inputs and labels to the device
            (
                # input_psi,
                input_p, input_qs, input_rbphi,
                # input_dp, input_FdF,
                input_shape,
                eps, beta_n,
                labels
             ) = model.get_input_from_batch_data(
                data, device, dataset_mappings)

            optimizer.zero_grad()
            outputs = model(
                # input_psi, 
                input_p, input_qs, input_rbphi,
                # input_dp, input_FdF,
                input_shape,
                eps, beta_n)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)
        # mlflow.log_metric("train_loss", train_loss, step=epoch)
        loss_dict_epoch[str(epoch)] = running_loss

        # Validation phase
        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                # Move inputs and labels to the device
                (
                    # input_psi,
                    input_p, input_qs, input_rbphi,
                    # input_dp, input_FdF,
                    input_shape,
                    eps, beta_n, labels
                ) = (
                    model.get_input_from_batch_data(data, device))
                optimizer.zero_grad()
                outputs = model(
                    # input_psi,
                    input_p, input_qs, input_rbphi,
                    # input_dp, input_FdF,
                    input_shape,
                    eps, beta_n)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * labels.size(0)
        val_loss = running_loss / len(val_loader.dataset)
        val_losses.append(val_loss)
        # mlflow.log_metric("val_loss", val_loss, step=epoch)
        logger.info(
            f"Epoch {epoch+1}/{epochs} - "
            + f"Train loss: {train_loss:.6f}, "
            + f"Validation loss: {val_loss:.6f}, "
            + f"Seconds: {time.time()-start_time_epoch:.2f}"
        )

        if early_stopping:   # and epoch > 200:
            early_stopper(val_loss, model, epoch=epoch)
            if early_stopper.early_stop:
                logger.info("Early stopping")
                break

    # Load the best model
    if early_stopping:
        early_stopper.load_best_model(model)

    logger.info(f"Total training time (s): {time.time()-start_time:.2f}")
    return train_losses, val_losses


def test_model(model, test_loader, dataset, device: str = "cpu",):
    """ Get model prediction given a dataloader. """
    model.eval()
    y_tests, y_preds = [], []
    with torch.no_grad():
        for data in test_loader:
            (
                # input_psi,
                input_p, input_qs, input_rbphi,
                # input_dp, input_FdF,
                input_shape,
                eps, beta_n, labels) = (
                model.get_input_from_batch_data(data, device)
            )
            y_pred = model(
                # input_psi,
                input_p, input_qs, input_rbphi,
                # input_dp, input_FdF,
                input_shape,
                eps,
                beta_n)
            y_tests.append(labels.cpu().numpy())
            y_preds.append(y_pred.cpu().numpy())

    y_test = np.maximum(0.0, np.concatenate(y_tests, axis=0))
    y_pred = np.maximum(0.0, np.concatenate(y_preds, axis=0))

    y_pred = dataset.descale_minmax(
        y_pred,
        dataset.scaling_params["gamma"][0],
        dataset.scaling_params["gamma"][1],
    )
    y_test = dataset.descale_minmax(
        y_test,
        dataset.scaling_params["gamma"][0],
        dataset.scaling_params["gamma"][1],
    )

    if dataset.transformed:
        y_pred = dataset._detransform(y_pred, c=dataset.c)
        y_test = dataset._detransform(y_test, c=dataset.c)

    return y_test, y_pred


def test_ensemble(models, test_loader, dataset, device: str = "cpu",):
    """
    Get model prediction given a dataloader.
    The data loader is assumed to have been initialized with batch_size
    the same size as the give dataset.
    """
    ensemble_preds = []
    y_test_ref = []

    i = 0
    for model in models:
        for data in test_loader:
            (
                # input_psi,
                input_p, input_qs, input_rbphi,
                #  input_dp, input_FdF,
                input_shape,
                eps, beta_n, labels) = (
                model.get_input_from_batch_data(data, device)
            )
            y_pred = model(
                # input_psi,
                input_p, input_qs, input_rbphi,
                # input_dp, input_FdF,
                input_shape,
                eps, beta_n)
            y_test = labels
        print(y_test.shape, y_pred.shape)
        y_pred = torch.clamp(y_pred, min=0.0)

        y_pred = y_pred.detach().numpy().flatten()
        y_test = y_test.detach().numpy().flatten()

        y_test_ref.append(y_test)
        ensemble_preds.append(y_pred)
        i += 1

    y_test_ref = y_test_ref[0]
    ensemble_preds = np.stack(ensemble_preds, axis=0)
    print(y_test_ref.shape, ensemble_preds.shape)

    y_pred_mean = ensemble_preds.mean(axis=0)

    y_test_ref = np.clip(y_test_ref, a_min=0.0, a_max=None)

    y_pred_std = ensemble_preds.std(axis=0)  # epistemic uncertainty

    y_pred_mean = dataset.descale_minmax(
        y_pred_mean,
        dataset.scaling_params["gamma"][0],
        dataset.scaling_params["gamma"][1],
    )
    y_pred_std = dataset.descale_minmax(
        y_pred_std,
        dataset.scaling_params["gamma"][0],
        dataset.scaling_params["gamma"][1],
    )
    y_test_ref = dataset.descale_minmax(
        y_test_ref,
        dataset.scaling_params["gamma"][0],
        dataset.scaling_params["gamma"][1],
    )

    if dataset.transformed:
        y_pred_mean = dataset._detransform(y_pred_mean, c=dataset.c)
        y_pred_std = dataset._detransform(y_pred_std, c=dataset.c)
        y_test_ref = dataset._detransform(y_test_ref, c=dataset.c)

    return y_test_ref, y_pred_mean, y_pred_std


def train_model_eq(
    model,
    karhu_model,
    optimizer,
    criterion,
    train_loader,
    val_loader,
    epochs=200,
    device: str = "cpu",
    early_stopping: bool = False,
    early_stopping_patience: int = 3,
    early_stopping_min_delta: float = 1e-3,
    checkpoint_path: str = None,
):
    """Train the model with the given parameters.
    Args:
        model: The model to be trained.
        optimizer: The optimizer for the model.
        criterion: The loss function.
        train_loader: DataLoader for the training data.
        val_loader: DataLoader for the validation data.
        epochs (int): Number of epochs to train the model.
        device (str): Device to use for training ('cpu' or 'cuda').
        early_stopping (bool): Whether to use early stopping.
        early_stopping_patience (int): Number of epochs with no
            improvement after which training will be stopped.
        early_stopping_min_delta (float): Minimum change in the
            monitored quantity to qualify as an improvement.
    Returns:
        tuple: Training and validation losses for each epoch.
    """
    train_losses, val_losses = [], []
    if early_stopping:
        print(
            f"Early stopping constraints: patience={early_stopping_patience}, "
            + f"min_delta={early_stopping_min_delta}"
        )
        # Early stopping
        early_stopper = EarlyStopping(
            patience=early_stopping_patience,
            delta=early_stopping_min_delta,
            checkpoint_path=checkpoint_path)

    loss_dict_epoch = {}
    for epoch in range(epochs):
        start_time = time.time()
        # Training phase
        model.train()
        running_loss = 0.0
        for data in train_loader:
            # Move inputs and labels to the device
            (
                # input_psi,
                input_ne, input_Te, input_Ti, input_shape,
                b_mag, r_mag, Ip, beta_n, zeff, eps, labels, gamma2) = (
                model.get_input_from_batch_data(data, device)
            )
            optimizer.zero_grad()

            outputs = model(
                # input_psi,
                input_ne, input_Te, input_Ti, input_shape,
                b_mag, r_mag, Ip, beta_n, zeff, eps)

            karhu_inputs = [
                # input_psi,
                outputs[:, 0].reshape((-1, 1, 64)),
                outputs[:, 1].reshape((-1, 1, 64)),
                outputs[:, 2].reshape((-1, 1, 64)),
                input_shape,
                eps,
                beta_n
            ]
            # logger.info(f"{gamma2.shape, eps.shape, beta_n.shape}")

            gamma_pred = karhu_model(*karhu_inputs)
            # gamma_pred = model_karhu(
            #     outputs[:, 0].reshape((-1, 1, 64)),
            #     outputs[:, 1].reshape((-1, 1, 64)),
            #     outputs[:, 2].reshape((-1, 1, 64)),
            #     input_shape,
            #     b_mag,
            #     r_mag
            #     # beta_n
            # )
            # gamma_pred = torch.tensor(np.expand_dims(gamma_pred.astype(np.float32), axis=1))
            # logger.info(f"{gamma_pred.shape, gamma2.shape}")
            loss = criterion(gamma2, gamma_pred)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * gamma2.size(0)
        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)
        loss_dict_epoch[str(epoch)] = running_loss

        # Validation phase
        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                # Move inputs and labels to the device
                (
                    # input_psi, 
                    input_ne, input_Te, input_Ti, input_shape,
                    b_mag, r_mag, Ip, beta_n, zeff, eps, labels, gamma2) = (
                    model.get_input_from_batch_data(data, device)
                )
                optimizer.zero_grad()

                outputs = model(
                    # input_psi,
                    input_ne, input_Te, input_Ti, input_shape,
                    b_mag, r_mag, Ip, beta_n, zeff, eps)

                karhu_inputs = [
                    # input_psi,
                    outputs[:, 0].reshape((-1, 1, 64)),
                    outputs[:, 1].reshape((-1, 1, 64)),
                    outputs[:, 2].reshape((-1, 1, 64)),
                    input_shape,
                    eps,
                    beta_n
                ]
                gamma_pred = karhu_model(*karhu_inputs)
                loss = criterion(gamma_pred, gamma2)
                # running_loss += loss.item() * labels.size(0)
                running_loss += loss.item() * gamma2.size(0)
        val_loss = running_loss / len(val_loader.dataset)
        val_losses.append(val_loss)

        logger.info(
            f"Epoch {epoch+1}/{epochs} - "
            + f"Train loss: {train_loss:.6f}, "
            + f"Validation loss: {val_loss:.6f}, "
            + f"Seconds: {time.time()-start_time:.2f}"
        )

        if early_stopping:   # and epoch > 200:
            early_stopper(val_loss, model, epoch=epoch)
            if early_stopper.early_stop:
                print("Early stopping")
                break

    # Load the best model
    if early_stopping:
        early_stopper.load_best_model(model)

    return train_losses, val_losses


def test_model_eq(
        model, karhu_model, test_loader, dataset, device: str = "cpu"):

    model.eval()
    y_tests, y_preds, gamma2s, gamma_preds = [], [], [], []
    with torch.no_grad():
        for data in test_loader:
            (
                # input_psi,
                input_ne, input_Te, input_Ti, input_shape,
                b_mag, r_mag, Ip, beta_n, zeff, eps, labels, gamma2) = (
                model.get_input_from_batch_data(data, device)
            )

            y_pred = model(
                # input_psi,
                input_ne, input_Te, input_Ti, input_shape,
                b_mag, r_mag, Ip, beta_n, zeff, eps)

            karhu_inputs = [
                # input_psi,
                y_pred[:, 0].reshape((-1, 1, 64)),
                y_pred[:, 1].reshape((-1, 1, 64)),
                y_pred[:, 2].reshape((-1, 1, 64)),
                input_shape,
                eps,
                beta_n
            ]
            gamma_pred = karhu_model(*karhu_inputs)

            y_tests.append(labels.cpu().numpy())
            y_preds.append(y_pred.cpu().numpy())
            gamma2s.append(gamma2.cpu().numpy())
            gamma_preds.append(gamma_pred.cpu().numpy())

    y_test = np.concatenate(y_tests, axis=0)
    y_pred = np.concatenate(y_preds, axis=0)
    gamma2 = np.concatenate(gamma2s, axis=0)
    gamma_pred = np.concatenate(gamma_preds, axis=0)

    for i, name in enumerate(("p", "qs", "rbphi")):
        lo, hi = dataset.scaling_params[name]
        y_pred[:, i] = dataset.descale_minmax(y_pred[:, i], lo, hi)

    lo, hi = dataset.scaling_params["gamma"]
    gamma2 = dataset.descale_minmax(gamma2, lo, hi)
    gamma_pred = dataset.descale_minmax(gamma_pred, lo, hi)

    if dataset.transformed:
        gamma2 = dataset._detransform(gamma2, c=dataset.c)
        gamma_pred = dataset._detransform(gamma_pred, c=dataset.c)

    return (y_test, y_pred, gamma2, gamma_pred)


def ensemble_predict(ensemble, x):
    """
    Epistemic uncertainty (uncertainty due to lack of knowledge or data).

    ensemble:
        List of models
    x:
        Input
    """
    with torch.no_grad():
        preds = torch.stack([model(*x) for model in ensemble])
        mean_pred = preds.mean(dim=0)
        std_pred = preds.std(dim=0)
        mean_pred = torch.clamp(mean_pred, min=0.0)
    return mean_pred, std_pred


def _gmax_from_eq_outputs(
        karhu_model, outputs, input_shape, scalar_params, scalar_names):
    """Feed the (p, qs, rbphi) predicted by an equilibrium model to a
    gmax model that does not use psi. eps and beta_n are taken from
    scalar_params (columns named by scalar_names)."""
    i_eps = scalar_names.index("eps")
    i_beta = scalar_names.index("betan")
    eps = scalar_params[:, i_eps:i_eps + 1]
    beta_n = scalar_params[:, i_beta:i_beta + 1]
    n = outputs.shape[-1]
    return karhu_model(
        outputs[:, 0].reshape((-1, 1, n)),
        outputs[:, 1].reshape((-1, 1, n)),
        outputs[:, 2].reshape((-1, 1, n)),
        input_shape, eps, beta_n)


def train_model_eq_params(
    model,
    karhu_model,
    optimizer,
    criterion,
    train_loader,
    val_loader,
    epochs=200,
    device: str = "cpu",
    early_stopping: bool = False,
    early_stopping_patience: int = 3,
    early_stopping_min_delta: float = 1e-3,
    checkpoint_path: str = None,
):
    """Train an EquilibriumPredictorParams through a (frozen) gmax model
    that does not use psi. The loss is computed on gamma, as in
    train_model_eq.
    Returns:
        tuple: Training and validation losses for each epoch.
    """
    train_losses, val_losses = [], []
    if early_stopping:
        logger.info(
            f"Early stopping constraints: patience={early_stopping_patience}, "
            + f"min_delta={early_stopping_min_delta}")
        early_stopper = EarlyStopping(
            patience=early_stopping_patience,
            delta=early_stopping_min_delta,
            checkpoint_path=checkpoint_path)

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        for data in train_loader:
            input_shape, scalar_params, labels, gamma = (
                model.get_input_from_batch_data(data, device))
            optimizer.zero_grad()
            outputs = model(input_shape, scalar_params)
            gamma_pred = _gmax_from_eq_outputs(
                karhu_model, outputs, input_shape, scalar_params,
                model.SCALAR_PARAMS)
            loss = criterion(gamma_pred, gamma)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * gamma.size(0)
        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                input_shape, scalar_params, labels, gamma = (
                    model.get_input_from_batch_data(data, device))
                outputs = model(input_shape, scalar_params)
                gamma_pred = _gmax_from_eq_outputs(
                    karhu_model, outputs, input_shape, scalar_params,
                    model.SCALAR_PARAMS)
                loss = criterion(gamma_pred, gamma)
                running_loss += loss.item() * gamma.size(0)
        val_loss = running_loss / len(val_loader.dataset)
        val_losses.append(val_loss)

        logger.info(
            f"Epoch {epoch+1}/{epochs} - "
            + f"Train loss: {train_loss:.6f}, "
            + f"Validation loss: {val_loss:.6f}, "
            + f"Seconds: {time.time()-start_time:.2f}")

        if early_stopping:
            early_stopper(val_loss, model, epoch=epoch)
            if early_stopper.early_stop:
                logger.info("Early stopping")
                break

    if early_stopping:
        early_stopper.load_best_model(model)

    return train_losses, val_losses


def test_model_eq_params(
        model, karhu_model, test_loader, dataset, device: str = "cpu"):
    """Returns (y_test, y_pred, gamma_test, gamma_pred). The profiles
    y_pred are descaled; gamma is descaled and detransformed."""
    model.eval()
    y_tests, y_preds, gamma_tests, gamma_preds = [], [], [], []
    with torch.no_grad():
        for data in test_loader:
            input_shape, scalar_params, labels, gamma = (
                model.get_input_from_batch_data(data, device))
            y_pred = model(input_shape, scalar_params)
            gamma_pred = _gmax_from_eq_outputs(
                karhu_model, y_pred, input_shape, scalar_params,
                model.SCALAR_PARAMS)
            y_tests.append(labels.cpu().numpy())
            y_preds.append(y_pred.cpu().numpy())
            gamma_tests.append(gamma.cpu().numpy())
            gamma_preds.append(gamma_pred.cpu().numpy())

    y_test = np.concatenate(y_tests, axis=0)
    y_pred = np.concatenate(y_preds, axis=0)
    gamma_test = np.concatenate(gamma_tests, axis=0)
    gamma_pred = np.concatenate(gamma_preds, axis=0)

    for i, name in enumerate(("p", "qs", "rbphi")):
        lo, hi = dataset.scaling_params[name]
        y_pred[:, i] = dataset.descale_minmax(y_pred[:, i], lo, hi)

    lo, hi = dataset.scaling_params["gamma"]
    gamma_test = dataset.descale_minmax(gamma_test, lo, hi)
    gamma_pred = dataset.descale_minmax(gamma_pred, lo, hi)
    if dataset.transformed:
        gamma_test = dataset._detransform(gamma_test, c=dataset.c)
        gamma_pred = dataset._detransform(gamma_pred, c=dataset.c)

    return (y_test, y_pred, gamma_test, gamma_pred)
