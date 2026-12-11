"""Tests de src/train.py : Adam puis L-BFGS font baisser la perte, checkpoints rechargeables, CLI."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.config import CFG, Config, set_seeds
import src.train
from src.model import HardConstraintPINN, ParametricPINN, build_model
from src.sampling import sample_collocation_points, sample_param_points
from src.train import load_checkpoint, main, save_checkpoint, train_adam, train_lbfgs

# Petite configuration : quelques centaines de points pour que les tests restent rapides (~1 s).
PETIT = replace(CFG, N_RES=200, N_IC=100, N_BC=100, ADAM_ITERS=60, LOG_EVERY=10_000)


def _entrainer(cfg: Config) -> tuple[torch.nn.Module, torch.Tensor]:
    set_seeds(0)
    points = sample_collocation_points(cfg)
    model = build_model(cfg)
    history = train_adam(model, points, cfg)
    return model, history


def test_adam_fait_baisser_la_perte() -> None:
    _, history = _entrainer(PETIT)
    assert history.shape == (PETIT.ADAM_ITERS, 4)  # colonnes [L, L_IC, L_BC, L_res]
    # Mesuré avec cette graine : L passe de 0.225 à 0.135 en 40 pas (ratio 0.6). Sans optimizer.step(),
    # ou avec un gradient de mauvais signe, le ratio vaudrait 1 ou plus.
    assert history[-1, 0] < 0.75 * history[0, 0]


def test_historique_respecte_les_poids_de_la_config() -> None:
    # L = w_IC·L_IC + w_BC·L_BC + w_res·L_res (Éq. 4) avec les poids de la config, pas des 1 en dur.
    cfg = replace(PETIT, ADAM_ITERS=5, W_IC=2.0, W_BC=3.0, W_RES=5.0)
    _, history = _entrainer(cfg)
    total, ic, bc, res = history.unbind(dim=1)
    assert torch.allclose(total, 2 * ic + 3 * bc + 5 * res)


def test_checkpoint_aller_retour(tmp_path: Path) -> None:
    cfg = replace(PETIT, ADAM_ITERS=5, HIDDEN_LAYERS=(16, 16), OBJECT_SHAPE="pave")
    model, history = _entrainer(cfg)
    path = tmp_path / "essai.pt"
    save_checkpoint(path, model, cfg, history, train_time_s=1.5)

    loaded, cfg_loaded, ckpt = load_checkpoint(path)
    xyt = torch.rand(20, 3)
    with torch.no_grad():
        assert torch.equal(loaded(xyt), model(xyt))
    assert cfg_loaded == cfg  # même architecture, même objet : l'évaluation compare au bon DF
    assert torch.equal(ckpt["history"], history)
    assert ckpt["train_time_s"] == 1.5
    assert not loaded.training  # rechargé en mode évaluation


def test_main_ecrit_un_checkpoint_rechargeable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)  # CHECKPOINT_DIR est relatif : rien n'est écrit dans le dépôt
    # --lbfgs-iters 0 : depuis le sprint 3, main enchaîne L-BFGS (3 000 it. par défaut) après Adam.
    path = main(["--adam-iters", "2", "--lbfgs-iters", "0", "--name", "essai"])
    assert path == Path("checkpoints") / "essai.pt"
    _, cfg_loaded, ckpt = load_checkpoint(path)
    assert cfg_loaded.ADAM_ITERS == 2  # l'option de la ligne de commande est bien appliquée
    assert ckpt["history"].shape == (2, 4)


# ---------------------------------------------------------------- L-BFGS et modes (sprint 3)

def test_lbfgs_fait_baisser_la_perte_apres_adam() -> None:
    cfg = replace(PETIT, LBFGS_MAX_ITER=20)
    set_seeds(0)
    points = sample_collocation_points(cfg)
    model = build_model(cfg)
    adam_history = train_adam(model, points, cfg)
    lbfgs_history = train_lbfgs(model, points, cfg)
    # Une ligne par évaluation de la perte. PyTorch s'arrête après max_eval = 1,25 × 20 = 25 évaluations,
    # mais ne le vérifie qu'en fin d'itération : la dernière recherche linéaire peut en ajouter 25 (max_ls).
    assert lbfgs_history.shape[1] == 4
    assert 1 <= lbfgs_history.shape[0] <= 25 + 25
    # Sans optimizer.step(closure), ou avec une closure qui ne recalcule pas la perte, L ne bougerait pas.
    assert lbfgs_history[-1, 0] < 0.9 * adam_history[-1, 0]


def test_main_enchaine_adam_puis_lbfgs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = main(["--adam-iters", "3", "--lbfgs-iters", "2", "--name", "essai"])
    _, cfg_loaded, ckpt = load_checkpoint(path)
    assert cfg_loaded.LBFGS_MAX_ITER == 2
    # Historique = 3 lignes Adam, puis au moins une évaluation L-BFGS : L-BFGS commence à la ligne ADAM_ITERS.
    assert ckpt["history"].shape[0] > 3


def test_main_mode_hard_annule_les_pertes_ic_et_bc(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = main(["--mode", "hard", "--adam-iters", "2", "--lbfgs-iters", "0", "--name", "essai"])
    model, cfg_loaded, ckpt = load_checkpoint(path)
    assert cfg_loaded.MODE == "hard"
    assert isinstance(model, HardConstraintPINN)  # le checkpoint reconstruit la bonne variante
    assert ckpt["history"].shape == (2, 4)        # --lbfgs-iters 0 : pas de L-BFGS
    # IC et BC exactes par construction : L_IC et L_BC sont nulles à chaque itération.
    assert ckpt["history"][:, 1].abs().max() < 1e-10
    assert ckpt["history"][:, 2].abs().max() < 1e-10


def test_resume_poursuit_un_checkpoint_adam_avec_lbfgs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    adam_path = main(["--adam-iters", "3", "--lbfgs-iters", "0", "--name", "adam"])
    _, _, adam_ckpt = load_checkpoint(adam_path)

    path = main(["--resume", str(adam_path), "--lbfgs-iters", "2", "--name", "suite"])
    _, cfg_loaded, ckpt = load_checkpoint(path)
    assert cfg_loaded.ADAM_ITERS == 3          # config du checkpoint repris, pas celle de la ligne de commande
    assert cfg_loaded.LBFGS_MAX_ITER == 2
    # Les 3 lignes Adam sont reprises telles quelles, L-BFGS ajoute les siennes à la suite.
    assert torch.equal(ckpt["history"][:3], adam_ckpt["history"])
    assert ckpt["history"].shape[0] > 3
    assert ckpt["history"][-1, 0] < adam_ckpt["history"][-1, 0]  # L-BFGS part bien des poids appris
    assert ckpt["train_time_s"] > adam_ckpt["train_time_s"]       # temps cumulé des deux phases


def test_resume_refuse_un_checkpoint_deja_passe_par_lbfgs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = main(["--adam-iters", "2", "--lbfgs-iters", "2", "--name", "complet"])
    with pytest.raises(ValueError):
        main(["--resume", str(path), "--lbfgs-iters", "2"])


# ---------------------------------------------------------------- PINN paramétrique (sprint 4)

def test_mode_param_tire_de_nouveaux_objets_a_chaque_pas_adam(monkeypatch) -> None:
    # ROADMAP § 3, sprint 4 : « on tire les paramètres au hasard à chaque batch ».
    # On espionne le vrai tirage pour compter les appels (il s'exécute normalement).
    appels = []

    def espion(cfg: Config):
        appels.append(1)
        return sample_param_points(cfg)

    monkeypatch.setattr(src.train, "sample_param_points", espion)
    cfg = replace(PETIT, MODE="param", ADAM_ITERS=5)
    set_seeds(0)
    model = build_model(cfg)
    train_adam(model, sample_param_points(cfg), cfg)
    assert len(appels) == 4  # le 1er pas utilise les points reçus, les 4 suivants en retirent


def test_main_mode_param_ecrit_un_pinn_parametrique(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = main(["--mode", "param", "--adam-iters", "2", "--lbfgs-iters", "1", "--name", "essai"])
    model, cfg_loaded, ckpt = load_checkpoint(path)
    assert cfg_loaded.MODE == "param"
    assert isinstance(model, ParametricPINN)
    assert ckpt["history"].shape[0] > 2  # L-BFGS a tourné sur des points à 6 colonnes


def test_option_shape_choisit_la_forme_de_l_objet(tmp_path: Path, monkeypatch) -> None:
    # La démo propose disque et pavé : un PINN paramétrique par forme.
    monkeypatch.chdir(tmp_path)
    path = main(["--mode", "param", "--shape", "pave", "--adam-iters", "1", "--lbfgs-iters", "0", "--name", "essai"])
    _, cfg_loaded, _ = load_checkpoint(path)
    assert cfg_loaded.OBJECT_SHAPE == "pave"


def test_journal_lisible_quand_la_sortie_est_redirigee_sous_windows(tmp_path: Path) -> None:
    # Sous Windows, une sortie redirigée (« > log.txt ») est encodée en cp1252, sans θ, τ ni ≤ :
    # un seul de ces caractères dans un print ou une aide arrêterait l'entraînement.
    racine = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(racine)}
    for args in (["--help"], ["--mode", "param", "--adam-iters", "1", "--lbfgs-iters", "1", "--name", "essai"]):
        run = subprocess.run([sys.executable, "-m", "src.train", *args], cwd=tmp_path, env=env, capture_output=True)
        assert run.returncode == 0, run.stderr.decode("cp1252", errors="replace")


def test_options_de_l_objet_pour_le_plan_b(tmp_path: Path, monkeypatch) -> None:
    # Plan B de la démo (ROADMAP, sprint 4) : quelques PINN à objet fixe, chacun son objet.
    monkeypatch.chdir(tmp_path)
    path = main(["--radius", "0.15", "--cx", "0.4", "--cy", "0.6", "--adam-iters", "1", "--lbfgs-iters", "0", "--name", "essai"])
    _, cfg_loaded, _ = load_checkpoint(path)
    assert (cfg_loaded.OBJECT_RADIUS, cfg_loaded.OBJECT_CX, cfg_loaded.OBJECT_CY) == (0.15, 0.4, 0.6)
