"""Tests de src/config.py : cohérence des constantes, garde-fous et reproductibilité."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch

from src.config import CFG, config_from_dict, config_to_dict, set_seeds


def test_temps_caracteristique_vaut_50000_s() -> None:
    # L²/α = 1 / 2e-5 = 50 000 s, et t_max = 0.1 × 50 000 = 5 000 s (ROADMAP § 0)
    assert CFG.t_char_s == pytest.approx(50_000.0)
    assert CFG.t_max_s == pytest.approx(5_000.0)


def test_pas_de_temps_df_respecte_la_cfl() -> None:
    # Schéma FTCS 2D stable ssi dt* ≤ dx²/4 (AGENTS.md § 7)
    assert CFG.fd_dt_star <= CFG.fd_dx**2 / 4


def test_facteur_cfl_trop_grand_est_refuse() -> None:
    with pytest.raises(ValueError):
        replace(CFG, FD_CFL_FACTOR=0.3)


def test_objet_hors_de_la_piece_est_refuse() -> None:
    with pytest.raises(ValueError):
        replace(CFG, OBJECT_CX=0.95)  # 0.95 + R = 1.05 > 1


def test_forme_inconnue_est_refusee() -> None:
    with pytest.raises(ValueError):
        replace(CFG, OBJECT_SHAPE="triangle")


def test_config_est_figee() -> None:
    # Personne ne doit pouvoir modifier CFG en place ; on passe par replace().
    with pytest.raises(FrozenInstanceError):
        CFG.EPS_IC = 0.02  # type: ignore[misc]


def test_set_seeds_rend_les_tirages_reproductibles() -> None:
    set_seeds(123)
    a_torch, a_np = torch.rand(3), np.random.rand(3)
    set_seeds(123)
    b_torch, b_np = torch.rand(3), np.random.rand(3)
    assert torch.equal(a_torch, b_torch)
    assert np.array_equal(a_np, b_np)


def test_n_bc_non_multiple_de_4_est_refuse() -> None:
    with pytest.raises(ValueError):
        replace(CFG, N_BC=4001)


def test_bande_ic_est_un_multiple_de_epsilon() -> None:
    assert CFG.ic_edge_band == pytest.approx(CFG.IC_EDGE_BAND_EPS * CFG.EPS_IC)


def test_config_dict_aller_retour() -> None:
    cfg = replace(CFG, OBJECT_SHAPE="pave", HIDDEN_LAYERS=(8, 8), EPS_IC=0.02)
    fields = config_to_dict(cfg)
    # torch.load(weights_only=True), le défaut de torch ≥ 2.6, refuse les objets Path
    assert isinstance(fields["CHECKPOINT_DIR"], str)
    assert isinstance(fields["RESULTS_DIR"], str)
    assert config_from_dict(fields) == cfg


def test_mode_par_defaut_soft_et_mode_inconnu_refuse() -> None:
    # Les checkpoints du sprint 2 n'ont pas de champ MODE : ils doivent se recharger en « soft ».
    assert CFG.MODE == "soft"
    with pytest.raises(ValueError):
        replace(CFG, MODE="mixte")


def test_plages_parametriques_qui_feraient_deborder_l_objet_refusees() -> None:
    # Centre à 0.15 et rayon jusqu'à 0.2 : l'objet sortirait de la pièce (IC contraire à la BC).
    with pytest.raises(ValueError):
        replace(CFG, PARAM_CENTER_MIN=0.15)
    with pytest.raises(ValueError):
        replace(CFG, PARAM_R_MIN=0.3)  # plage vide : R_MIN > R_MAX
