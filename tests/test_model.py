"""Tests de src/model.py : forme de sortie, architecture, entrées dans [−1, 1], init Xavier, tanh."""

import math
from dataclasses import replace

import pytest
import torch

from src.config import CFG, set_seeds
from src.geometry import theta_initial
from src.model import (
    MLP,
    HardConstraintPINN,
    ParametricPINN,
    build_model,
    params_to_unit_range,
    predict_param_field,
    to_symmetric_range,
)
from src.sampling import sample_bc_points, sample_object_params


def _nombre_de_parametres(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_sortie_de_forme_n_1() -> None:
    # Toujours (N, 1) : une sortie (N,) provoquerait un broadcasting (N, N) dans les pertes.
    assert MLP()(torch.rand(17, 3)).shape == (17, 1)


def test_architecture_personnalisee_compte_les_bons_parametres() -> None:
    # 3 → 5 → 7 → 1 : (3·5 + 5) + (5·7 + 7) + (7·1 + 1) = 20 + 42 + 8 = 70
    assert _nombre_de_parametres(MLP(hidden_layers=(5, 7))) == 70


def test_build_model_suit_la_config() -> None:
    cfg = replace(CFG, HIDDEN_LAYERS=(5, 7))
    model = build_model(cfg)
    assert _nombre_de_parametres(model) == 70
    assert next(model.parameters()).device.type == torch.device(cfg.DEVICE).type


def test_entrees_remises_dans_moins_un_un() -> None:
    xyt = torch.tensor([[0.0, 0.5, 1.0]])
    assert torch.equal(to_symmetric_range(xyt), torch.tensor([[-1.0, 0.0, 1.0]]))


def test_forward_recentre_les_entrees_puis_applique_tanh() -> None:
    # Réseau 3 → 3 → 1 réglé à la main : couche cachée = identité, sortie = 1re composante.
    # On attend θ̂ = tanh(2x − 1) : 0 pour x = 0.5, tanh(1) ≈ 0.7616 pour x = 1.
    model = MLP(hidden_layers=(3,))
    with torch.no_grad():
        model.layers[0].weight.copy_(torch.eye(3))
        model.layers[0].bias.zero_()
        model.layers[1].weight.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
        model.layers[1].bias.zero_()
    out = model(torch.tensor([[0.5, 0.3, 0.3], [1.0, 0.3, 0.3]]))
    assert out[0, 0].item() == pytest.approx(0.0, abs=1e-7)
    assert out[1, 0].item() == pytest.approx(math.tanh(1.0), abs=1e-6)


def test_init_xavier_normal_et_biais_nuls() -> None:
    set_seeds(0)
    hidden = MLP().layers[1]  # couche 64 → 64 : Xavier normal donne σ = √(2 / (64 + 64)) = 0.125
    assert torch.all(hidden.bias == 0)
    # L'init par défaut de PyTorch donnerait σ ≈ 0.072 et des biais non nuls.
    assert hidden.weight.std().item() == pytest.approx(0.125, rel=0.1)


def test_tanh_donne_un_laplacien_non_nul() -> None:
    # Raison du choix de tanh (AGENTS § 6) : avec ReLU, ∂²θ/∂x² serait nul presque partout.
    set_seeds(0)
    model = MLP()
    xyt = torch.rand(64, 3, requires_grad=True)
    theta = model(xyt)
    theta_x = torch.autograd.grad(theta.sum(), xyt, create_graph=True)[0][:, 0]
    theta_xx = torch.autograd.grad(theta_x.sum(), xyt)[0][:, 0]
    assert theta_xx.abs().max().item() > 1e-3


# ---------------------------------------------------------------- Hard constraints (sprint 3)

def test_hard_constraints_imposent_l_ic_exactement() -> None:
    # Critère AGENTS § 8 : θ̂(x, y, 0) = θ₀_ε(x, y) à 1e-6 près, quels que soient les poids.
    set_seeds(0)
    cfg = replace(CFG, MODE="hard")
    model = HardConstraintPINN(cfg)
    xyt = torch.rand(200, 3)
    xyt[:, 2] = 0.0
    theta0 = theta_initial(xyt[:, 0:1], xyt[:, 1:2], cfg)
    assert torch.allclose(model(xyt), theta0, atol=1e-6)


def test_hard_constraints_imposent_la_bc_exactement() -> None:
    # Critère AGENTS § 8 : θ̂ = 0 sur les 4 murs, à tout instant τ, à 1e-6 près.
    set_seeds(0)
    cfg = replace(CFG, MODE="hard")
    model = HardConstraintPINN(cfg)
    walls = sample_bc_points(cfg, n=400)  # x ∈ {0, 1} ou y ∈ {0, 1}, τ uniforme
    assert model(walls).abs().max().item() < 1e-6


def test_hard_constraints_laissent_le_reseau_agir_a_l_interieur() -> None:
    # Le facteur τ·x(1−x)·y(1−y) ne doit pas tout annuler : pour τ > 0 et loin des murs, θ̂ ≠ θ₀_ε.
    set_seeds(0)
    cfg = replace(CFG, MODE="hard")
    model = HardConstraintPINN(cfg)
    xyt = torch.tensor([[0.3, 0.6, 0.5]])
    theta0 = theta_initial(xyt[:, 0:1], xyt[:, 1:2], cfg)
    assert (model(xyt) - theta0).abs().item() > 1e-4


def test_build_model_choisit_la_variante_selon_le_mode() -> None:
    assert isinstance(build_model(replace(CFG, MODE="soft")), MLP)
    hard = build_model(replace(CFG, MODE="hard"))
    assert isinstance(hard, HardConstraintPINN)
    assert _nombre_de_parametres(hard) == 12_801  # même réseau N que la baseline : comparaison équitable


# ---------------------------------------------------------------- PINN paramétrique (sprint 4)

def test_mlp_a_six_entrees_compte_les_bons_parametres() -> None:
    # 6 → 5 → 1 : (6·5 + 5) + (5·1 + 1) = 35 + 6 = 41
    model = MLP(hidden_layers=(5,), n_inputs=6)
    assert _nombre_de_parametres(model) == 41
    assert model(torch.rand(4, 6)).shape == (4, 1)


def test_parametres_ramenes_dans_zero_un() -> None:
    low = [CFG.PARAM_R_MIN, CFG.PARAM_CENTER_MIN, CFG.PARAM_CENTER_MIN]
    high = [CFG.PARAM_R_MAX, CFG.PARAM_CENTER_MAX, CFG.PARAM_CENTER_MAX]
    params = torch.tensor([low, high])
    assert torch.allclose(params_to_unit_range(params, CFG), torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))


def test_pinn_parametrique_sortie_n_1_et_mode_param() -> None:
    cfg = replace(CFG, MODE="param")
    model = build_model(cfg)
    assert isinstance(model, ParametricPINN)
    points = torch.cat([torch.rand(9, 3), sample_object_params(9, cfg)], dim=1)  # (9, 6)
    assert model(points).shape == (9, 1)


def test_pinn_parametrique_depend_de_l_objet() -> None:
    # Même (x, y, τ), deux objets différents : la prédiction doit changer.
    set_seeds(0)
    model = ParametricPINN(replace(CFG, MODE="param"))
    xyt = torch.tensor([[0.45, 0.5, 0.3], [0.45, 0.5, 0.3]])
    params = torch.tensor([[0.05, 0.3, 0.3], [0.2, 0.6, 0.6]])
    theta = model(torch.cat([xyt, params], dim=1))
    assert (theta[0] - theta[1]).abs().item() > 1e-4


def test_champ_parametrique_sur_la_grille_du_df() -> None:
    # Le champ pré-calculé pour la démo (101 × 101 × n_t, en un batch) doit valoir θ̂ point par point.
    set_seeds(0)
    cfg = replace(CFG, MODE="param", FD_N=11)
    model = ParametricPINN(cfg)
    t_star = torch.tensor([0.0, 0.05, 0.1]).numpy()
    field = predict_param_field(model, 0.12, 0.4, 0.6, t_star, cfg)
    assert field.shape == (3, 11, 11)
    # Convention grid[i, j] = θ(x_i, y_j) avec x_i = i·dx (comme initial_condition_grid) ; t* = 0.05 ⇒ τ = 0.5.
    point = torch.tensor([[0.3, 0.7, 0.5, 0.12, 0.4, 0.6]])
    with torch.no_grad():
        assert field[1, 3, 7] == pytest.approx(model(point).item(), abs=1e-6)
