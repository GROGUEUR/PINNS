"""Tests de src/sampling.py : formes, bornes, BC sur les murs, biais temporel, densification IC."""

import math
from dataclasses import replace

import pytest
import torch

from src.config import CFG, set_seeds
from src.geometry import distance_to_center
from src.sampling import (
    CollocationPoints,
    sample_bc_points,
    sample_collocation_points,
    sample_ic_points,
    sample_object_params,
    sample_param_points,
    sample_residual_points,
    sample_tau,
)


def _dans_le_cube_unite(xyt: torch.Tensor) -> bool:
    return bool(torch.all(xyt >= 0) and torch.all(xyt <= 1))


# ---------------------------------------------------------------- IC

def test_ic_forme_et_tau_nul() -> None:
    ic = sample_ic_points(CFG)
    assert ic.shape == (CFG.N_IC, 3)
    assert torch.all(ic[:, 2:3] == 0)  # τ = 0 pour tous les points IC


def test_ic_dans_la_piece() -> None:
    assert _dans_le_cube_unite(sample_ic_points(CFG))


def test_ic_densifie_pres_du_bord_de_l_objet() -> None:
    ic = sample_ic_points(CFG)
    d = distance_to_center(ic[:, 0:1], ic[:, 1:2], CFG)
    dans_la_bande = (d - CFG.OBJECT_RADIUS).abs() <= CFG.ic_edge_band
    # Au moins la part demandée est dans la bande (les points uniformes en ajoutent un peu).
    assert dans_la_bande.float().mean().item() >= CFG.IC_EDGE_FRACTION


def test_ic_sans_densification_est_uniforme() -> None:
    cfg = replace(CFG, IC_EDGE_FRACTION=0.0)
    ic = sample_ic_points(cfg)
    d = distance_to_center(ic[:, 0:1], ic[:, 1:2], cfg)
    dans_la_bande = (d - cfg.OBJECT_RADIUS).abs() <= cfg.ic_edge_band
    assert dans_la_bande.float().mean().item() < 0.15  # aire de la bande ≈ 4 % de la pièce


# ---------------------------------------------------------------- BC

def test_bc_forme_et_bornes() -> None:
    bc = sample_bc_points(CFG)
    assert bc.shape == (CFG.N_BC, 3)
    assert _dans_le_cube_unite(bc)


def test_bc_points_exactement_sur_les_murs() -> None:
    bc = sample_bc_points(CFG)
    x, y = bc[:, 0], bc[:, 1]
    sur_un_mur = (x == 0) | (x == 1) | (y == 0) | (y == 1)
    assert torch.all(sur_un_mur)


def test_bc_repartis_a_parts_egales_sur_les_4_murs() -> None:
    bc = sample_bc_points(CFG)
    x, y = bc[:, 0], bc[:, 1]
    for mur in ((x == 0), (x == 1), (y == 0), (y == 1)):
        assert mur.sum().item() == CFG.N_BC // 4


def test_bc_tau_couvre_tout_l_horizon() -> None:
    tau = sample_bc_points(CFG)[:, 2]
    assert tau.min().item() < 0.05 and tau.max().item() > 0.95


# ---------------------------------------------------------------- Résidu

def test_res_forme_et_bornes() -> None:
    res = sample_residual_points(CFG)
    assert res.shape == (CFG.N_RES, 3)
    assert _dans_le_cube_unite(res)


def test_res_tau_concentre_pres_de_zero() -> None:
    tau = sample_residual_points(CFG)[:, 2]
    # Avec τ = u², P(τ < 0.05) = √0.05 ≈ 22 %, contre 5 % pour un tirage uniforme.
    assert (tau < 0.05).float().mean().item() > 0.15


def test_sample_tau_suit_u_puissance_exposant() -> None:
    n = 20_000
    assert sample_tau(n, replace(CFG, TAU_EXPONENT=1.0)).mean().item() == pytest.approx(0.5, abs=0.02)
    assert sample_tau(n, replace(CFG, TAU_EXPONENT=2.0)).mean().item() == pytest.approx(1 / 3, abs=0.02)
    assert sample_tau(n, CFG).shape == (n, 1)


def test_taille_personnalisee() -> None:
    assert sample_residual_points(CFG, n=123).shape == (123, 3)


# ---------------------------------------------------------------- Ensemble

def test_sample_collocation_points_regroupe_les_trois_familles() -> None:
    pts = sample_collocation_points(CFG)
    assert isinstance(pts, CollocationPoints)
    assert pts.ic.shape == (CFG.N_IC, 3)
    assert pts.bc.shape == (CFG.N_BC, 3)
    assert pts.res.shape == (CFG.N_RES, 3)


def test_tirage_reproductible_avec_set_seeds() -> None:
    set_seeds(7)
    a = sample_collocation_points(CFG)
    set_seeds(7)
    b = sample_collocation_points(CFG)
    assert torch.equal(a.ic, b.ic) and torch.equal(a.bc, b.bc) and torch.equal(a.res, b.res)


# ---------------------------------------------------------------- PINN paramétrique (sprint 4)

def _params_dans_les_plages(params: torch.Tensor, cfg=CFG) -> bool:
    """params : (N, 3), colonnes [R, cx, cy], dans les plages PARAM_* de la config."""
    radius, centers = params[:, 0], params[:, 1:3]
    radius_ok = torch.all(radius >= cfg.PARAM_R_MIN) and torch.all(radius <= cfg.PARAM_R_MAX)
    centers_ok = torch.all(centers >= cfg.PARAM_CENTER_MIN) and torch.all(centers <= cfg.PARAM_CENTER_MAX)
    return bool(radius_ok and centers_ok)


def test_parametres_d_objet_dans_les_plages() -> None:
    set_seeds(0)
    params = sample_object_params(1000, CFG)
    assert params.shape == (1000, 3)
    assert _params_dans_les_plages(params)
    # Uniformes : la moyenne du rayon est proche du milieu de la plage (0.125).
    assert params[:, 0].mean().item() == pytest.approx((CFG.PARAM_R_MIN + CFG.PARAM_R_MAX) / 2, abs=0.01)


def test_points_parametriques_six_colonnes_et_un_objet_par_point() -> None:
    cfg = replace(CFG, N_RES=300, N_IC=200, N_BC=200)
    set_seeds(0)
    points = sample_param_points(cfg)
    assert points.res.shape == (300, 6)
    assert points.ic.shape == (200, 6)
    assert points.bc.shape == (200, 6)
    for family in points:
        assert _dans_le_cube_unite(family[:, 0:3])
        assert _params_dans_les_plages(family[:, 3:6], cfg)
    assert torch.all(points.ic[:, 2] == 0)                 # IC : τ = 0
    on_wall = (points.bc[:, 0:2] == 0) | (points.bc[:, 0:2] == 1)
    assert torch.all(on_wall.any(dim=1))                   # BC : x ∈ {0, 1} ou y ∈ {0, 1}
    assert points.res[:, 3].unique().numel() == 300        # un objet différent par point


def test_ic_parametrique_densifiee_autour_de_l_objet_de_chaque_point() -> None:
    # Comme pour l'objet fixe, l'IC doit avoir des points là où θ₀_ε vaut 1 ou varie :
    # dans l'objet élargi d ≤ R + 3ε, mesuré pour l'objet propre à chaque point.
    cfg = replace(CFG, N_RES=100, N_IC=2000, N_BC=100)
    set_seeds(0)
    ic = sample_param_points(cfg).ic
    d = distance_to_center(ic[:, 0:1], ic[:, 1:2], cfg, ic[:, 4:5], ic[:, 5:6])
    pres_de_l_objet = (d <= ic[:, 3:4] + cfg.ic_edge_band).float().mean().item()
    # La part densifiée est tirée dans le carré qui entoure l'objet élargi ; le disque en couvre π/4.
    assert pres_de_l_objet >= (math.pi / 4) * cfg.IC_EDGE_FRACTION
    # Sans densification, l'objet élargi ne couvre que ≈ 8 % de la pièce en moyenne.
    uniforme = replace(cfg, IC_EDGE_FRACTION=0.0)
    set_seeds(0)
    ic = sample_param_points(uniforme).ic
    d = distance_to_center(ic[:, 0:1], ic[:, 1:2], uniforme, ic[:, 4:5], ic[:, 5:6])
    assert (d <= ic[:, 3:4] + uniforme.ic_edge_band).float().mean().item() < 0.15
