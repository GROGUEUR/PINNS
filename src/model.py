"""Réseau θ̂(x, y, τ) : MLP tanh (sprint 2), hard constraints (sprint 3), paramétrique (sprint 4).

Sprints 2, 3 et 4 — auteur A, relecteur B.
Sprint 4 : PINN paramétrique θ̂(x, y, τ, R, cx, cy) et champ complet pour la démo.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.config import CFG, Config
from src.geometry import theta_initial


def to_symmetric_range(xyt: torch.Tensor) -> torch.Tensor:
    """Remet les entrées de [0, 1] dans [−1, 1] : z = 2·xyt − 1.

    tanh est centrée en 0 et quasi linéaire autour de 0 : des entrées centrées évitent
    de démarrer dans la zone saturée de tanh, où les gradients s'écrasent.

    Args:
        xyt: points, forme (N, d), chaque colonne dans [0, 1], sans dimension.

    Returns:
        Tenseur (N, d) dans [−1, 1].
    """
    return 2.0 * xyt - 1.0


class MLP(nn.Module):
    """Perceptron multicouche θ̂(x, y, τ) : 3 → hidden_layers → 1, activation tanh.

    - tanh plutôt que ReLU : le résidu contient des dérivées secondes, or celle de ReLU
      est nulle presque partout, donc le laplacien du réseau serait nul.
    - Dernière couche linéaire, sans activation : la sortie θ n'est pas bornée par
      construction, c'est la perte qui la ramène dans [0, 1].

    Args:
        hidden_layers: largeurs des couches cachées, (64, 64, 64, 64) par défaut.
        n_inputs: nombre d'entrées, toutes dans [0, 1] : 3 pour (x, y, τ), 6 pour le PINN
            paramétrique (x, y, τ, R, cx, cy).
    """

    def __init__(self, hidden_layers: tuple[int, ...] = CFG.HIDDEN_LAYERS, n_inputs: int = 3) -> None:
        super().__init__()
        sizes = (n_inputs, *hidden_layers, 1)  # ex. (3, 64, 64, 64, 64, 1) : entrées (x, y, τ), sortie θ
        layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            layers.append(nn.Linear(n_in, n_out))
        self.layers = nn.ModuleList(layers)  # ModuleList : PyTorch enregistre les poids de chaque couche
        self.activation = nn.Tanh()
        self._init_xavier()

    def _init_xavier(self) -> None:
        """Init Xavier (Glorot) normale, biais nuls (AGENTS § 6, comme Raissi et al. 2019).

        Variance 2 / (n_in + n_out) : l'amplitude du signal reste du même ordre d'une
        couche à l'autre, ni écrasée ni amplifiée, ce qui garde tanh hors saturation.
        """
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """θ̂ aux points xyt.

        Args:
            xyt: points, forme (N, n_inputs), colonnes [x, y, τ, …] dans [0, 1], sans dimension.

        Returns:
            θ̂, forme (N, 1), sans dimension (θ = 0 à T_amb, θ = 1 à T_obj).
        """
        h = to_symmetric_range(xyt)            # (N, n_inputs) dans [−1, 1]
        for layer in self.layers[:-1]:
            h = self.activation(layer(h))      # (N, largeur) : couche cachée = linéaire puis tanh
        return self.layers[-1](h)              # (N, 1) : sortie linéaire


class HardConstraintPINN(nn.Module):
    """θ̂ = θ₀_ε(x, y) + τ · x(1−x) · y(1−y) · N(x, y, τ) : IC et BC exactes par construction.

    - À τ = 0, le second terme s'annule : θ̂ = θ₀_ε, l'IC (Éq. 2) est exacte.
    - Sur un mur, x ∈ {0, 1} ou y ∈ {0, 1}, donc x(1−x)·y(1−y) = 0 : θ̂ = θ₀_ε ≈ 0
      (l'objet est loin des murs, θ₀_ε y vaut 0 en float32), la BC (Éq. 3) est exacte.
    Seul L_res reste à minimiser ; L_IC et L_BC valent 0 et servent de contrôle dans le journal.

    Args:
        cfg: configuration (HIDDEN_LAYERS pour N ; forme, rayon, centre et ε de l'objet pour θ₀_ε).
    """

    def __init__(self, cfg: Config = CFG) -> None:
        super().__init__()
        self.net = MLP(cfg.HIDDEN_LAYERS)  # N(x, y, τ) : même MLP que la baseline, comparaison équitable
        self.cfg = cfg                     # θ₀_ε dépend de l'objet décrit dans la config

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """θ̂ aux points xyt.

        Args:
            xyt: points, forme (N, 3), colonnes [x, y, τ] dans [0, 1], sans dimension.

        Returns:
            θ̂, forme (N, 1), sans dimension.
        """
        x, y, tau = xyt[:, 0:1], xyt[:, 1:2], xyt[:, 2:3]  # (N, 1) chacun
        theta0 = theta_initial(x, y, self.cfg)             # (N, 1) : même θ₀_ε que L_IC et le DF
        walls = x * (1.0 - x) * y * (1.0 - y)              # (N, 1) : nul sur les 4 murs, 1/16 au centre
        return theta0 + tau * walls * self.net(xyt)        # (N, 1)


def params_to_unit_range(params: torch.Tensor, cfg: Config = CFG) -> torch.Tensor:
    """Ramène les paramètres de l'objet dans [0, 1] : (p − p_min) / (p_max − p_min).

    Le rayon (0.05 à 0.2) et le centre (0.3 à 0.7) n'occupent qu'une petite partie de
    [0, 1] : sans remise à l'échelle, le réseau les verrait presque constants.

    Args:
        params: paramètres, forme (N, 3), colonnes [R, cx, cy], sans dimension.
        cfg: configuration (plages PARAM_*).

    Returns:
        Tenseur (N, 3) dans [0, 1].
    """
    low = torch.tensor([cfg.PARAM_R_MIN, cfg.PARAM_CENTER_MIN, cfg.PARAM_CENTER_MIN], device=params.device)
    high = torch.tensor([cfg.PARAM_R_MAX, cfg.PARAM_CENTER_MAX, cfg.PARAM_CENTER_MAX], device=params.device)
    return (params - low) / (high - low)  # (N, 3) : low et high (3,) sont diffusés sur les N lignes


class ParametricPINN(nn.Module):
    """θ̂(x, y, τ, R, cx, cy) : un seul réseau pour tous les objets des plages PARAM_* (sprint 4).

    Une fois entraîné, il donne le champ de n'importe quel objet de la plage en une seule
    inférence, sans réentraînement : c'est ce qui rend la démo instantanée.

    Args:
        cfg: configuration (HIDDEN_LAYERS, plages PARAM_*, forme de l'objet).
    """

    def __init__(self, cfg: Config = CFG) -> None:
        super().__init__()
        self.net = MLP(cfg.HIDDEN_LAYERS, n_inputs=6)
        self.cfg = cfg

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """θ̂ aux points donnés.

        Args:
            points: forme (N, 6), colonnes [x, y, τ, R, cx, cy], sans dimension.

        Returns:
            θ̂, forme (N, 1), sans dimension.
        """
        params01 = params_to_unit_range(points[:, 3:6], self.cfg)         # (N, 3) dans [0, 1]
        return self.net(torch.cat([points[:, 0:3], params01], dim=1))      # (N, 1)


def predict_param_field(
    model: nn.Module, radius: float, cx: float, cy: float, t_star: np.ndarray, cfg: Config = CFG
) -> np.ndarray:
    """Champ θ̂ d'un objet sur la grille du DF, à plusieurs instants, en un seul batch (démo, sprint 4).

    Pour la démo Gradio (AGENTS § 6) : on calcule tout le champ quand un paramètre change ;
    le slider du temps ne fait ensuite qu'indexer le tableau renvoyé.

    Args:
        model: PINN paramétrique, entrée (N, 6).
        radius, cx, cy: objet choisi, sans dimension, dans les plages PARAM_*.
        t_star: instants adimensionnés t*, forme (n_t,), par exemple les t_save du DF.
        cfg: configuration (FD_N, T_STAR_MAX, DEVICE).

    Returns:
        Tableau (n_t, FD_N, FD_N), avec field[k, i, j] = θ̂(x_i, y_j, t*_k) (convention de initial_condition_grid).
    """
    coords = torch.linspace(0.0, 1.0, cfg.FD_N, device=cfg.DEVICE)                     # (FD_N,)
    tau = torch.as_tensor(t_star, dtype=torch.float32, device=cfg.DEVICE) / cfg.T_STAR_MAX  # τ = t*/t*_max
    tau_grid, x_grid, y_grid = torch.meshgrid(tau, coords, coords, indexing="ij")      # (n_t, FD_N, FD_N) chacun
    xyt = torch.stack([x_grid.reshape(-1), y_grid.reshape(-1), tau_grid.reshape(-1)], dim=1)  # (n_t·FD_N², 3)
    params = torch.tensor([[radius, cx, cy]], device=cfg.DEVICE).expand(xyt.shape[0], 3)     # même objet partout
    with torch.no_grad():                                                              # inférence : pas de graphe
        theta = model(torch.cat([xyt, params], dim=1))                                 # (n_t·FD_N², 1)
    return theta.reshape(tau.shape[0], cfg.FD_N, cfg.FD_N).cpu().numpy()


def build_model(cfg: Config = CFG) -> nn.Module:
    """Construit le réseau décrit par la config et le place sur cfg.DEVICE.

    Point d'entrée unique, utilisé par l'entraînement et par le rechargement d'un
    checkpoint : les deux construisent ainsi exactement la même architecture.

    Args:
        cfg: configuration (MODE, HIDDEN_LAYERS, DEVICE, et l'objet en mode « hard »).

    Returns:
        Réseau θ̂(x, y, τ), sur cfg.DEVICE.
    """
    if cfg.MODE == "hard":
        return HardConstraintPINN(cfg).to(cfg.DEVICE)
    if cfg.MODE == "param":
        return ParametricPINN(cfg).to(cfg.DEVICE)
    return MLP(cfg.HIDDEN_LAYERS).to(cfg.DEVICE)  # "soft" (les autres modes sont refusés par Config)
