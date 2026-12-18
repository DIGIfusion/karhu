import os
import re
import json
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


def load_model(
    model_dir: str
) -> tuple[torch.nn.Module, dict[str, np.ndarray]]:
    """ The model directory should contain
    - model.pt containing the weights
    - model_config.json containing the scaling parameters and interpolation
      axes for the inputs and outputs
    """

    # Load model config
    with open(
        os.path.join(model_dir, "model_config.json",),
        "r", encoding="utf-8",
    ) as f:
        model_config = json.load(f)

    # Load model
    model = GMaxPredictor(model_config)
    model.load_state_dict(
        torch.load(os.path.join(model_dir, "model.pt"), weights_only=True,)
    )
    model.eval()
    return model, model_config


def load_ensemble_model(
    ensemble_dir: str,
) -> tuple[list[torch.nn.Module], dict[str, np.ndarray]]:
    """ The model directory should contain
    - model.pt containing the weights
    - model_config.json containing the scaling parameters and interpolation
      axes for the inputs and outputs
    """
    # Load model config
    with open(
        os.path.join(ensemble_dir, "model_config.json",),
        "r", encoding="utf-8",
    ) as f:
        model_config = json.load(f)

    models = []
    model_dirs = [
        d for d in os.listdir(ensemble_dir)
        if os.path.isdir(os.path.join(ensemble_dir, d))
    ]

    for model_dir in model_dirs:

        # Load model
        model = GMaxPredictor(model_config)
        model.load_state_dict(
            torch.load(
                os.path.join(ensemble_dir, model_dir, "model.pt"),
                weights_only=True,)
        )
        model.eval()
        models.append(model)

    return models, model_config


def get_ensemble_prediction(models: list, model_inputs):
    """
    Given a list of models and a set of inputs, get the mean prediction
    and the standard deviation of the preditions. Note that the output
    is normalized and needs to be scaled back.
    """
    ensemble_preds = []

    for model in models:
        with torch.no_grad():
            y_pred_norm = model(*model_inputs)
        ensemble_preds.append(y_pred_norm)

    ensemble_preds = np.stack(ensemble_preds, axis=0)
    y_pred_mean = ensemble_preds.mean(axis=0)
    y_pred_std = ensemble_preds.std(axis=0)
    return y_pred_mean, y_pred_std


class ConvTower(nn.Module):
    """Three conv + pool blocks. Returns flattened features."""

    def __init__(self, in_channels, out_channels, kernel_sizes,
                 pool_kernel_size, input_size, dropout, padding_mode="zeros"):
        super().__init__()
        chans = [in_channels, out_channels, out_channels, out_channels]
        self.convs = nn.ModuleList(
            nn.Conv1d(chans[i], chans[i + 1], kernel_size=k, stride=1,
                      padding=k // 2, padding_mode=padding_mode)
            for i, k in enumerate(kernel_sizes)
        )
        self.pool = nn.MaxPool1d(pool_kernel_size, stride=pool_kernel_size)
        self.dropout = nn.Dropout1d(p=dropout)

        length = input_size
        for _ in kernel_sizes:
            length = (length - pool_kernel_size) // pool_kernel_size + 1
        self.out_dim = out_channels * length

    def forward(self, x):
        for conv in self.convs:
            x = self.dropout(self.pool(F.leaky_relu(conv(x))))
        return torch.flatten(x, start_dim=1)


# class GMaxPredictor(nn.Module):
#     """
#     GMaxPredictor model for predicting gmax from input sequences.
#     The model consists of several convolutional layers followed by
#     fully connected layers. The input consists of 5 sequences and
#     2 additional features.
#     """

#     def __init__(self, model_config: dict,):
#         super().__init__()

#         self.conv_input_sizes = model_config["conv_input_sizes"]
#         self.scalar_inputs = model_config["scalar_inputs"]
#         self.out_channels = model_config["out_channels"]
#         self.conv_kernel_sizes = model_config["conv_kernel_sizes"]
#         self.pool_kernel_size = model_config["pool_kernel_size"]
#         self.fc_hidden_dims = model_config["fc_hidden_dims"]
#         self.pool_kernel_size = model_config["pool_kernel_size"]
#         self.pool = nn.MaxPool1d(
#             kernel_size=self.pool_kernel_size, stride=2, padding=0)

#         # --- Dropout layers ---
#         self.conv_dropout = nn.Dropout1d(p=model_config["conv_dropout"])
#         self.fc_dropout = nn.Dropout(p=model_config["fc_dropout"])

#         # First 4 input conv layers (1 channel in)
#         self.input_convs = nn.ModuleList(
#             [
#                 nn.Conv1d(
#                     1,
#                     self.out_channels,
#                     kernel_size=self.conv_kernel_sizes[0],
#                     stride=1,
#                     padding=self.conv_kernel_sizes[0] // 2,
#                 )
#                 for _ in range(len(self.conv_input_sizes))
#             ]
#         )

#         # Next 2 conv layers repeated 2 times each
#         self.conv1s = nn.ModuleList(
#             [
#                 nn.Conv1d(
#                     self.out_channels,
#                     self.out_channels,
#                     kernel_size=self.conv_kernel_sizes[1],
#                     stride=1,
#                     padding=self.conv_kernel_sizes[1] // 2,
#                 )
#                 for _ in range(len(self.conv_input_sizes))
#             ]
#         )

#         self.conv2s = nn.ModuleList(
#             [
#                 nn.Conv1d(
#                     self.out_channels,
#                     self.out_channels,
#                     kernel_size=self.conv_kernel_sizes[2],
#                     stride=1,
#                     padding=self.conv_kernel_sizes[2] // 2,
#                 )
#                 for _ in range(len(self.conv_input_sizes))
#             ]
#         )

#         # Compute output size after 3 poolings
#         self.flatten_dims = []
#         for size in self.conv_input_sizes:
#             conv_output = size // (2**3)
#             self.flatten_dims.append(self.out_channels * conv_output)

#         self.total_flatten_dim = sum(self.flatten_dims)

#         # Fully connected layers
#         self.fc1 = nn.Linear(
#             self.total_flatten_dim
#             + self.scalar_inputs, self.fc_hidden_dims[0])
#         self.fc2 = nn.Linear(self.fc_hidden_dims[0], self.fc_hidden_dims[1])
#         self.fc3 = nn.Linear(self.fc_hidden_dims[1], 1)

#         self.loss_fn = nn.MSELoss()

#     def forward(
#             self, input_psi, input_p, input_qs, input_rbphi, input_shape, eps, beta_n):
#         inputs = [input_psi, input_p, input_qs, input_rbphi, input_shape]
#         features = []
#         scalars = torch.stack([eps, beta_n], dim=1)

#         for i in range(len(inputs)):
#             x = F.leaky_relu(self.input_convs[i](inputs[i]))
#             x = self.pool(x)
#             x = self.conv_dropout(x)

#             x = F.leaky_relu(self.conv1s[i](x))
#             x = self.pool(x)
#             x = self.conv_dropout(x)

#             x = F.leaky_relu(self.conv2s[i](x))
#             x = self.pool(x)
#             x = self.conv_dropout(x)

#             features.append(torch.flatten(x, start_dim=1))

#         x = torch.cat(features, dim=1)

#         # Concatenate scalars
#         scalars = scalars.view(scalars.size(0), -1)
#         x = torch.cat([x, scalars], dim=1)

#         x = F.leaky_relu(self.fc1(x))
#         x = self.fc_dropout(x)
#         x = F.leaky_relu(self.fc2(x))
#         x = self.fc_dropout(x)
#         x = self.fc3(x)

#         return x

class GMaxPredictor(nn.Module):
    def __init__(self, model_config: dict):
        super().__init__()
        c = model_config

        # Stacked profiles (psi, p, qs, rbphi) share one tower
        self.profile_tower = ConvTower(
            in_channels=c["n_profile_channels"],          # 4
            out_channels=c["profile_out_channels"],       # e.g. 64
            kernel_sizes=c["conv_kernel_sizes"],
            pool_kernel_size=c["pool_kernel_size"],
            input_size=c["profile_size"],                 # 64
            dropout=c["conv_dropout"],
        )
        # Shape has its own tower (different grid size)
        self.shape_tower = ConvTower(
            in_channels=1,
            out_channels=c["shape_out_channels"],         # e.g. 32
            kernel_sizes=c["conv_kernel_sizes"],
            pool_kernel_size=c["pool_kernel_size"],
            input_size=c["shape_size"],                   # 128
            dropout=c["conv_dropout"],
            padding_mode="circular",  # remove if shape is not a closed curve
        )
        self.scalar_mlp = nn.Sequential(
            nn.Linear(c["scalar_inputs"], 64), nn.LeakyReLU(),
            nn.Linear(64, 64), nn.LeakyReLU(),
        )
        in_dim = self.profile_tower.out_dim + self.shape_tower.out_dim + 64
        dims = [in_dim, *c["fc_hidden_dims"]]
        self.fcs = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])
        )
        self.out = nn.Linear(dims[-1], 1)
        self.fc_dropout = nn.Dropout(p=c["fc_dropout"])

        self.loss_fn = nn.MSELoss()

    def forward(self,
            # input_psi,
            input_p, input_qs, input_rbphi,
            # input_dp, input_FdF,
            input_shape, eps, beta_n):
        # each profile: (B, 1, 64) -> (B, 4, 64)
        profiles = [input_p, input_qs, input_rbphi]
        profiles = torch.cat(profiles, dim=1)
        scalars = torch.stack([eps.reshape(-1), beta_n.reshape(-1)], dim=1)  # (B, 2)
        x = torch.cat([
            self.profile_tower(profiles),
            self.shape_tower(input_shape),
            self.scalar_mlp(scalars)], dim=1)

        for fc in self.fcs:
            x = self.fc_dropout(F.leaky_relu(fc(x)))
        return self.out(x)

    def get_input_from_batch_data(self, data, device, dataset_mappings=None):
        """
        data:
            Batch from DataLoader
        decive:
            cpu or gpu
        """
        (
            # input_psi, 
            input_p, input_qs, input_rbphi,
            # input_dp, input_FdF,
            input_shape,
            # b_mag, r_mag,
            eps, beta_n,
            labels
        ) = (
            # data["psi"].to(device),
            data["p"].to(device),
            data["qs"].to(device),
            data["rbphi"].to(device),
            # data["dp"].to(device),
            # data["FdF"].to(device),
            data["shape"].to(device),
            # data["b_mag"].to(device),
            # data["r_mag"].to(device),
            data["eps"].to(device),
            data["beta_n"].to(device),
            data["gamma"].to(device),
        )
        return (
            # input_psi,
            input_p, input_qs, input_rbphi,
            # input_dp, input_FdF,
            input_shape,
            # b_mag, r_mag,
            eps, beta_n,
            labels
        )


# class EquilibriumPredictor(nn.Module):
#     """
#     TODO.
#     """

#     def __init__(self, model_config: dict,):
#         super().__init__()

#         self.conv_input_sizes = model_config["conv_input_sizes"]
#         self.scalar_inputs = model_config["scalar_inputs"]
#         self.out_channels = model_config["out_channels"]
#         self.conv_kernel_sizes = model_config["conv_kernel_sizes"]
#         self.pool_kernel_size = model_config["pool_kernel_size"]
#         self.fc_hidden_dims = model_config["fc_hidden_dims"]
#         self.pool_kernel_size = model_config["pool_kernel_size"]
#         self.pool = nn.MaxPool1d(
#             kernel_size=self.pool_kernel_size, stride=2, padding=0)

#         # --- Dropout layers ---
#         self.conv_dropout = nn.Dropout1d(p=model_config["conv_dropout"])
#         self.fc_dropout = nn.Dropout(p=model_config["fc_dropout"])

#         # First 4 input conv layers (1 channel in)
#         self.input_convs = nn.ModuleList(
#             [
#                 nn.Conv1d(
#                     1,
#                     self.out_channels,
#                     kernel_size=self.conv_kernel_sizes[0],
#                     stride=1,
#                     padding=self.conv_kernel_sizes[0] // 2,
#                 )
#                 for _ in range(len(self.conv_input_sizes))
#             ]
#         )

#         # Next 2 conv layers repeated 2 times each
#         self.conv1s = nn.ModuleList(
#             [
#                 nn.Conv1d(
#                     self.out_channels,
#                     self.out_channels,
#                     kernel_size=self.conv_kernel_sizes[1],
#                     stride=1,
#                     padding=self.conv_kernel_sizes[1] // 2,
#                 )
#                 for _ in range(len(self.conv_input_sizes))
#             ]
#         )

#         self.conv2s = nn.ModuleList(
#             [
#                 nn.Conv1d(
#                     self.out_channels,
#                     self.out_channels,
#                     kernel_size=self.conv_kernel_sizes[2],
#                     stride=1,
#                     padding=self.conv_kernel_sizes[2] // 2,
#                 )
#                 for _ in range(len(self.conv_input_sizes))
#             ]
#         )

#         # Compute output size after 3 poolings
#         self.flatten_dims = []
#         for size in self.conv_input_sizes:
#             conv_output = size // (2**3)
#             self.flatten_dims.append(self.out_channels * conv_output)

#         self.total_flatten_dim = sum(self.flatten_dims)

#         # Fully connected layers
#         self.fc1 = nn.Linear(
#             self.total_flatten_dim + self.scalar_inputs, self.fc_hidden_dims)
#         # self.fc2 = nn.Linear(self.fc_hidden_dims[0], self.fc_hidden_dims[1])
#         # self.fc3 = nn.Linear(self.fc_hidden_dims[1], 1)
#         self.tconv1 = nn.ConvTranspose1d(
#             self.fc_hidden_dims,  16,  kernel_size=5, stride=1)
#         self.tconv2 = nn.ConvTranspose1d(16, 12, kernel_size=5, stride=1)
#         self.tconv3 = nn.ConvTranspose1d(12, 6, kernel_size=5, stride=1)
#         self.tconv4 = nn.ConvTranspose1d(6, 3, kernel_size=5, stride=1)

#         self.loss_fn = nn.MSELoss()

#     def forward(
#         self, input_ne, input_Te, input_Ti, input_shape,
#         b_mag, r_mag, Ip, beta_n, zeff, eps
#     ):
#         inputs = [input_ne, input_Te, input_Ti, input_shape]
#         features = []
#         scalars = torch.stack([b_mag, r_mag, Ip, beta_n, zeff, eps], dim=1)

#         for i in range(len(inputs)):
#             x = F.leaky_relu(self.input_convs[i](inputs[i]))
#             x = self.pool(x)
#             x = self.conv_dropout(x)

#             x = F.leaky_relu(self.conv1s[i](x))
#             x = self.pool(x)
#             x = self.conv_dropout(x)

#             x = F.leaky_relu(self.conv2s[i](x))
#             x = self.pool(x)
#             x = self.conv_dropout(x)

#             features.append(torch.flatten(x, start_dim=1))

#         x = torch.cat(features, dim=1)

#         # Concatenate scalars
#         scalars = scalars.view(scalars.size(0), -1)
#         x = torch.cat([x, scalars], dim=1)
#         x = F.leaky_relu(self.fc1(x))
#         x = x.reshape((-1, 128, 1))
#         x = F.leaky_relu(self.tconv1(x))
#         x = F.leaky_relu(self.tconv2(x))
#         x = F.leaky_relu(self.tconv3(x))
#         x = self.tconv4(x)
#         x = F.interpolate(x, size=64)

#         return x

#     def get_input_from_batch_data(self, data, device):
#         """
#         data:
#             Batch from DataLoader
#         decive:
#             cpu or gpu
#         """
#         (input_psi, input_ne, input_Te, input_Ti, input_shape,
#          b_mag, r_mag, Ip, beta_n, zeff, eps, p, qs, rbphi,
#          gamma) = (
#             data["psi"].to(device),
#             data["ne"].to(device),
#             data["Te"].to(device),
#             data["Ti"].to(device),
#             data["shape"].to(device),
#             data["b_mag"].to(device),
#             data["r_mag"].to(device),
#             data["ip"].to(device),
#             data["beta_n"].to(device),
#             data["zeff"].to(device),
#             data["eps"].to(device),
#             data["p"].to(device),
#             data["qs"].to(device),
#             data["rbphi"].to(device),
#             data["gamma"].to(device),
#         )
#         labels = torch.cat((p, qs, rbphi), dim=1)
#         return (
#             input_psi, input_ne, input_Te, input_Ti, input_shape,
#             b_mag, r_mag, Ip, beta_n, zeff, eps, labels, gamma)



class EquilibriumPredictor(nn.Module):
    """
    Predicts the profiles (p, qs, rbphi) on the psi_N grid from
    (ne, Te, Ti), the plasma shape and global scalars.

    Encoder: same layout as GMaxPredictor
        - profile tower: ne, Te, Ti stacked as channels
        - shape tower (circular padding)
        - scalar MLP
    Decoder: fc layers -> (B, C, L) -> transposed convs, each doubling the
    length, -> 1D conv head. Output is (B, 3, profile_size), channel order
    (p, qs, rbphi), matching the labels from get_input_from_batch_data.
    """

    def __init__(self, model_config: dict):
        super().__init__()
        c = model_config

        self.profile_tower = ConvTower(
            in_channels=c["n_profile_channels"],          # 3: ne, Te, Ti
            out_channels=c["profile_out_channels"],       # e.g. 64
            kernel_sizes=c["conv_kernel_sizes"],
            pool_kernel_size=c["pool_kernel_size"],
            input_size=c["profile_size"],                 # 64
            dropout=c["conv_dropout"],
        )
        self.shape_tower = ConvTower(
            in_channels=1,
            out_channels=c["shape_out_channels"],         # e.g. 32
            kernel_sizes=c["conv_kernel_sizes"],
            pool_kernel_size=c["pool_kernel_size"],
            input_size=c["shape_size"],                   # 128
            dropout=c["conv_dropout"],
            padding_mode="circular",
        )
        self.scalar_mlp = nn.Sequential(
            nn.Linear(c["scalar_inputs"], 64), nn.LeakyReLU(),   # 6 scalars
            nn.Linear(64, 64), nn.LeakyReLU(),
        )

        # --- decoder geometry ---
        chs = list(c["decoder_channels"])                 # e.g. (64, 32, 16)
        self.n_up = len(chs)
        if c["profile_size"] % (2 ** self.n_up) != 0:
            raise ValueError(
                "profile_size must be divisible by 2**len(decoder_channels)")
        self.dec_in_ch = chs[0]
        self.latent_len = c["profile_size"] // (2 ** self.n_up)
        latent_dim = self.dec_in_ch * self.latent_len

        # --- fully connected bottleneck ---
        in_dim = (self.profile_tower.out_dim + self.shape_tower.out_dim + 64)
        dims = [in_dim, *c["fc_hidden_dims"], latent_dim]
        self.fcs = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])
        )
        self.fc_dropout = nn.Dropout(p=c["fc_dropout"])

        # --- upsampling decoder: each stage doubles the length ---
        ups = []
        in_ch = chs[0]
        for out_ch in chs:
            ups.append(nn.ConvTranspose1d(
                in_ch, out_ch, kernel_size=4, stride=2, padding=1))
            in_ch = out_ch
        self.ups = nn.ModuleList(ups)
        self.out_conv = nn.Conv1d(
            chs[-1], c["n_outputs"], kernel_size=3, padding=1)   # 3: p, qs, rbphi

        self.loss_fn = nn.MSELoss()

    def forward(
            self,
            # input_psi,
            input_ne, input_Te, input_Ti, input_shape,
            b_mag, r_mag, Ip, beta_n, zeff, eps):
        # each profile: (B, 1, 64) -> (B, 3, 64)
        profiles = torch.cat([
            # input_psi,
            input_ne, input_Te, input_Ti], dim=1)
        scalars = torch.stack(
            [t.reshape(-1) for t in (b_mag, r_mag, Ip, beta_n, zeff, eps)],
            dim=1)                                        # (B, 6)

        x = torch.cat([
            self.profile_tower(profiles),
            self.shape_tower(input_shape),
            self.scalar_mlp(scalars)], dim=1)

        last = len(self.fcs) - 1
        for i, fc in enumerate(self.fcs):
            x = F.leaky_relu(fc(x))
            if i < last:                       # no dropout on the latent
                x = self.fc_dropout(x)

        x = x.view(-1, self.dec_in_ch, self.latent_len)
        for up in self.ups:
            x = F.leaky_relu(up(x))
        return self.out_conv(x)                # (B, 3, profile_size)

    def get_input_from_batch_data(self, data, device):
        """
        data:
            Batch from DataLoader
        device:
            cpu or gpu
        """
        (
            # input_psi, 
            input_ne, input_Te, input_Ti, input_shape,
            b_mag, r_mag, Ip, beta_n, zeff, eps, p, qs, rbphi,
            gamma) = (
            # data["psi"].to(device),
            data["ne"].to(device),
            data["Te"].to(device),
            data["Ti"].to(device),
            data["shape"].to(device),
            data["b_mag"].to(device),
            data["r_mag"].to(device),
            data["ip"].to(device),
            data["beta_n"].to(device),
            data["zeff"].to(device),
            data["eps"].to(device),
            data["p"].to(device),
            data["qs"].to(device),
            data["rbphi"].to(device),
            data["gamma"].to(device),
        )
        labels = torch.cat((p, qs, rbphi), dim=1)
        return (
            # input_psi, 
            input_ne, input_Te, input_Ti, input_shape,
            b_mag, r_mag, Ip, beta_n, zeff, eps, labels, gamma)


class EquilibriumPredictorParams(nn.Module):
    """
    Variant of EquilibriumPredictor that takes the parametrised pedestal
    profiles (scalars group) instead of the ne and Te profiles.

    Inputs: the plasma shape and a single scalar_params vector (B, 16)
    ordered as SCALAR_PARAMS. The 16 scalars are the 10 pedestal parameters for ne and Te
    and the 6 global scalars (b_mag, r_mag, ip, beta_n, zeff, eps),
    so model_config["scalar_inputs"] is 16.
    No profile tower or psi grid is needed. Decoder and output are as in
    EquilibriumPredictor: (B, 3, profile_size), channel order
    (p, qs, rbphi).
    """

    # Keys of the batch data making up scalar_params, in order
    SCALAR_PARAMS = (
        "te_sep", "te_pedestal_mid", "te_pedestal_width",
        "te_pedestal_pos", "te_pedestal_height",
        "ne_sep", "ne_pedestal_mid", "ne_pedestal_width",
        "ne_pedestal_pos", "ne_pedestal_height",
        "bmag", "rmag", "ip", "betan", "zeff", "eps")

    def __init__(self, model_config: dict):
        super().__init__()
        c = model_config

        self.shape_tower = ConvTower(
            in_channels=1,
            out_channels=c["shape_out_channels"],         # e.g. 32
            kernel_sizes=c["conv_kernel_sizes"],
            pool_kernel_size=c["pool_kernel_size"],
            input_size=c["shape_size"],                   # 128
            dropout=c["conv_dropout"],
            padding_mode="circular",
        )
        n_scalars = c["scalar_inputs"]                    # 16
        self.scalar_mlp = nn.Sequential(
            nn.Linear(n_scalars, 64), nn.LeakyReLU(),
            nn.Linear(64, 64), nn.LeakyReLU(),
        )

        chs = list(c["decoder_channels"])                 # e.g. (64, 32, 16)
        self.n_up = len(chs)
        if c["profile_size"] % (2 ** self.n_up) != 0:
            raise ValueError(
                "profile_size must be divisible by 2**len(decoder_channels)")
        self.dec_in_ch = chs[0]
        self.latent_len = c["profile_size"] // (2 ** self.n_up)
        latent_dim = self.dec_in_ch * self.latent_len

        in_dim = self.shape_tower.out_dim + 64
        dims = [in_dim, *c["fc_hidden_dims"], latent_dim]
        self.fcs = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])
        )
        self.fc_dropout = nn.Dropout(p=c["fc_dropout"])

        ups = []
        in_ch = chs[0]
        for out_ch in chs:
            ups.append(nn.ConvTranspose1d(
                in_ch, out_ch, kernel_size=4, stride=2, padding=1))
            in_ch = out_ch
        self.ups = nn.ModuleList(ups)
        self.out_conv = nn.Conv1d(
            chs[-1], c["n_outputs"], kernel_size=3, padding=1)

        self.loss_fn = nn.MSELoss()

    def forward(self, input_shape, scalar_params):
        """scalar_params: (B, 16) tensor ordered as SCALAR_PARAMS."""
        x = torch.cat([
            self.shape_tower(input_shape),
            self.scalar_mlp(scalar_params)], dim=1)

        last = len(self.fcs) - 1
        for i, fc in enumerate(self.fcs):
            x = F.leaky_relu(fc(x))
            if i < last:                       # no dropout on the latent
                x = self.fc_dropout(x)

        x = x.view(-1, self.dec_in_ch, self.latent_len)
        for up in self.ups:
            x = F.leaky_relu(up(x))
        return self.out_conv(x)                # (B, 3, profile_size)

    def get_input_from_batch_data(self, data, device):
        """
        data:
            Batch from DataLoader. Needs the keys of SCALAR_PARAMS plus
            shape, p, qs, rbphi, gamma.
        device:
            cpu or gpu
        Returns (input_shape, scalar_params, labels, gamma).
        """
        scalar_params = torch.stack(
            [data[k].to(device).reshape(-1) for k in self.SCALAR_PARAMS],
            dim=1)
        labels = torch.cat(
            (data["p"].to(device), data["qs"].to(device),
             data["rbphi"].to(device)), dim=1)
        return (
            data["shape"].to(device), scalar_params,
            labels, data["gamma"].to(device))


def predict_gmax_from_equilibrium(
        eq_model, gmax_model, 
        # input_psi, 
        input_ne,
        input_Te, input_Ti, input_shape,
        b_mag, r_mag, Ip, beta_n, zeff, eps):
    """Chain the two models: kinetic profiles -> equilibrium -> gmax."""
    profiles = eq_model(input_ne, input_Te, input_Ti, input_shape,
                        b_mag, r_mag, Ip, beta_n, zeff, eps)   # (B, 3, 64)
    p, qs, rbphi = profiles[:, 0:1], profiles[:, 1:2], profiles[:, 2:3]
    return gmax_model(
        # input_psi,
        p, qs, rbphi, input_shape, eps, beta_n)


def load_model_eq(
    model_dir: str
) -> tuple[torch.nn.Module, dict[str, np.ndarray]]:
    """ The model directory should contain
    - model.pt containing the weights
    - model_config.json containing the scaling parameters and
      interpolation axes for the inputs and outputs
    """

    # Load model config
    with open(
            os.path.join(model_dir, "model_config.json",), "r",
            encoding="utf-8",) as f:
        model_config = json.load(f)

    # Load model
    model = EquilibriumPredictor(model_config)
    model.load_state_dict(
        torch.load(os.path.join(model_dir, "model.pt"), weights_only=True,)
    )
    model.eval()
    return model, model_config


def load_ensemble_model_eq(
        ensemble_dir: str
) -> tuple[list[torch.nn.Module], dict[str, np.ndarray]]:
    """ The model directory should contain
    - model.pt containing the weights
    - model_config.json containing the scaling parameters and
      interpolation axes for the inputs and outputs
    """
    # Load model config
    with open(
            os.path.join(ensemble_dir, "model_config.json",), "r",
            encoding="utf-8",) as f:
        model_config = json.load(f)

    models = []
    model_dirs = [
        d for d in os.listdir(ensemble_dir)
        if os.path.isdir(os.path.join(ensemble_dir, d))
    ]

    for model_dir in model_dirs:
        # Load model
        model = EquilibriumPredictor(model_config)
        model.load_state_dict(
            torch.load(
                os.path.join(ensemble_dir, model_dir, "model.pt"),
                weights_only=True,)
        )
        model.eval()
        models.append(model)

    return models, model_config


def load_model_eq_params(
    model_dir: str
) -> tuple[torch.nn.Module, dict[str, np.ndarray]]:
    """ The model directory should contain
    - model.pt containing the weights
    - model_config.json containing the scaling parameters and
      interpolation axes for the inputs and outputs
    """
    with open(
            os.path.join(model_dir, "model_config.json",), "r",
            encoding="utf-8",) as f:
        model_config = json.load(f)

    model = EquilibriumPredictorParams(model_config)
    model.load_state_dict(
        torch.load(os.path.join(model_dir, "model.pt"), weights_only=True,)
    )
    model.eval()
    return model, model_config


def _find_member_dirs(root: str) -> list[str]:
    """Member dirs (containing model.pt) under root, up to two levels deep,
    sorted by the trailing ensemble index."""
    if os.path.isfile(os.path.join(root, "model.pt")):
        return [root]
    found = []
    for d in os.listdir(root):
        p = os.path.join(root, d)
        if not os.path.isdir(p):
            continue
        if os.path.isfile(os.path.join(p, "model.pt")):
            found.append(p)
        else:
            found += [
                os.path.join(p, s) for s in os.listdir(p)
                if os.path.isfile(os.path.join(p, s, "model.pt"))]

    def idx(path):
        m = re.findall(r"ens(?:emble_)?(\d+)", path)
        return int(m[-1]) if m else 0

    return sorted(found, key=idx)


def _get_gmax_name(member_dir: str, root: str) -> str | None:
    """Read 'Using gmax member: <name>' from the eq member's training.log
    (member dir, then its parent, then the root)."""
    for d in (member_dir, os.path.dirname(member_dir), root):
        log = os.path.join(d, "training.log")
        if os.path.isfile(log):
            with open(log, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    m = re.search(r"Using gmax member:\s*(\S+)", line)
                    if m:
                        return m.group(1)
    return None


def _load_members(dirs, root, model_cls):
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
        m.load_state_dict(
            torch.load(os.path.join(d, "model.pt"), weights_only=True))
        m.eval()
        models.append(m)
    return models, config


def load_ensemble_model_eq_params(
    gmax_root: str,
    eq_root: str,
) -> tuple[list[torch.nn.Module], list[torch.nn.Module], dict, dict]:
    """Load a GMaxPredictor ensemble and an EquilibriumPredictorParams
    ensemble as matched pairs.

    Each eq member is paired with the gmax member named in the line
    "Using gmax member: <name>" of its training.log. If no such line exists,
    members are paired by ensemble index (requires equal member counts).

    Roots can contain either ensemble_*/model.pt members with a shared
    model_config.json, or per-member folders model_*_ensX/model.pt.

    Returns (gmax_models, eq_models, gmax_config, eq_config); element i of
    both lists form a pair. Gmax parameters are frozen.
    """
    eq_dirs = _find_member_dirs(eq_root)
    gmax_all = _find_member_dirs(gmax_root)
    if not eq_dirs or not gmax_all:
        raise ValueError("No model.pt members found in gmax_root or eq_root")
    gmax_by_name = {os.path.basename(d): d for d in gmax_all}

    gmax_dirs = []
    for i, d in enumerate(eq_dirs):
        name = _get_gmax_name(d, eq_root)
        if name is None:
            if len(gmax_all) != len(eq_dirs):
                raise ValueError(
                    f"No 'Using gmax member' line for {d} and member "
                    "counts differ")
            logger.warning(
                "No 'Using gmax member' line for %s; pairing by index", d)
            name = os.path.basename(gmax_all[i])
        if name not in gmax_by_name:
            raise ValueError(
                f"gmax member '{name}' (used by {d}) not in {gmax_root}")
        gmax_dirs.append(gmax_by_name[name])
    if len(set(gmax_dirs)) != len(gmax_dirs):
        logger.warning("Some gmax members are used by more than one eq model")

    eq_models, eq_config = _load_members(
        eq_dirs, eq_root, EquilibriumPredictorParams)
    gmax_models, gmax_config = _load_members(
        gmax_dirs, gmax_root, GMaxPredictor)
    for m in gmax_models:
        for p in m.parameters():
            p.requires_grad_(False)
    return gmax_models, eq_models, gmax_config, eq_config


def gmax_from_eq_outputs(
        gmax_model, outputs, input_shape, scalar_params, scalar_names):
    """Feed the (p, qs, rbphi) predicted by an equilibrium model to a
    gmax model that does not use psi. eps and beta_n are taken from
    scalar_params (columns named by scalar_names)."""
    i_eps = scalar_names.index("eps")
    i_beta = scalar_names.index("betan")
    eps = scalar_params[:, i_eps:i_eps + 1]
    beta_n = scalar_params[:, i_beta:i_beta + 1]
    n = outputs.shape[-1]
    return gmax_model(
        outputs[:, 0].reshape((-1, 1, n)),
        outputs[:, 1].reshape((-1, 1, n)),
        outputs[:, 2].reshape((-1, 1, n)),
        input_shape, eps, beta_n)


def predict_ensemble_eq_params(
        shape, scalars, gmax_models, eq_models, eq_config):
    """Predict the growth rate (original units) for a batch of equilibria
    with matched gmax/eq ensembles from load_ensemble_model_eq_params.

    Args:
        shape: boundary rho(theta), unscaled, array-like (B, N) or (B, 1, N).
        scalars: dict of unscaled scalar inputs, each array-like (B,) or
            (B, 1), keyed by eq_models[0].SCALAR_PARAMS names.
        gmax_models, eq_models: matched lists from the loader.
        eq_config: eq model config (holds scaling_params and, if used,
            log_transformation_c).

    Returns:
        (mean, std, members): ensemble mean and std over members, shape
        (B,), and the per-member predictions, shape (n_members, B).
    """
    sp = eq_config["scaling_params"]
    names = eq_models[0].SCALAR_PARAMS
    c = eq_config.get("log_transformation_c")

    def scale(x, key):
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        lo, hi = sp[key]
        return x if lo == hi else (x - lo) / (hi - lo)

    shape = scale(shape, "shape")
    if shape.dim() == 2:
        shape = shape.unsqueeze(1)
    scalar_params = torch.stack(
        [scale(scalars[k], k).reshape(-1) for k in names], dim=1)

    preds = []
    with torch.no_grad():
        for gmax_model, eq_model in zip(gmax_models, eq_models):
            outputs = eq_model(shape, scalar_params)
            gamma = gmax_from_eq_outputs(
                gmax_model, outputs, shape, scalar_params, names)
            gamma = gamma.reshape(-1).cpu().numpy()
            lo, hi = sp["gamma"]
            gamma = gamma * (hi - lo) + lo
            if c is not None:
                gamma = c * np.expm1(gamma)
            preds.append(np.maximum(gamma, 0.0))
    preds = np.stack(preds, axis=0)
    return preds.mean(axis=0), preds.std(axis=0), preds
