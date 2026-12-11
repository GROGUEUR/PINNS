"""Entraînement du PINN : Adam avec décroissance du pas, puis L-BFGS ; journal, checkpoints.

Sprint 2 (Adam), sprint 3 (L-BFGS, mode « hard », reprise), sprint 4 (mode « param ») — auteur A, relecteur B.

Usage :
    python -m src.train --mode soft                          # Adam ADAM_ITERS it., puis L-BFGS
    python -m src.train --mode hard                          # idem, IC et BC imposées par construction
    python -m src.train --mode param                         # PINN paramétrique (sprint 4), disque
    python -m src.train --mode param --shape pave            # idem pour le pavé
    python -m src.train --mode soft --lbfgs-iters 0          # Adam seul (baseline du sprint 2)
    python -m src.train --resume checkpoints/baseline_soft.pt   # L-BFGS seul, à la suite d'un Adam déjà fait
    python -m src.train --radius 0.15 --cx 0.4 --cy 0.6      # autre objet fixe (plan B de la démo)
    python -m src.train --adam-iters 500 --lbfgs-iters 50    # essai rapide

Les points de collocation sont tirés une seule fois puis gardés fixes, comme dans Raissi
et al. (2019) : c'est la baseline à laquelle se compare le RAD (B), et L-BFGS l'exige.
Le checkpoint contient l'historique Adam suivi de celui de L-BFGS : L-BFGS commence à la
ligne cfg.ADAM_ITERS.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from src.config import CFG, Config, config_from_dict, config_to_dict, set_seeds
from src.model import build_model
from src.physics import compute_losses, total_loss
from src.sampling import CollocationPoints, sample_collocation_points, sample_param_points


def train_adam(model: nn.Module, points: CollocationPoints, cfg: Config = CFG) -> torch.Tensor:
    """Minimise la perte de l'Éq. 4 par Adam, chaque famille de points en un seul batch.

    Le pas décroît par paliers : lr ← lr × ADAM_LR_DECAY_RATE tous les ADAM_LR_DECAY_STEPS
    itérations (décroissance exponentielle de l'Expert's Guide, Wang et al. 2023).

    Args:
        model: réseau θ̂, entraîné en place.
        points: points IC, BC et résidu, fixes pendant tout l'entraînement ; en mode « param »,
            ceux du premier pas seulement (de nouveaux objets sont tirés à chaque pas suivant).
        cfg: configuration (MODE, ADAM_*, poids W_*, LOG_EVERY, DEVICE).

    Returns:
        Historique des pertes, forme (ADAM_ITERS, 4), colonnes [L, L_IC, L_BC, L_res], sur CPU.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ADAM_LR)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.ADAM_LR_DECAY_STEPS, gamma=cfg.ADAM_LR_DECAY_RATE
    )
    # Pré-alloué sur le device du modèle : y copier les pertes n'impose aucune synchronisation
    # CPU/GPU, contrairement à un .item() à chaque pas (AGENTS § 5).
    history = torch.zeros(cfg.ADAM_ITERS, 4, device=cfg.DEVICE)
    start = time.perf_counter()

    for it in range(cfg.ADAM_ITERS):
        if cfg.MODE == "param" and it > 0:
            # PINN paramétrique : de nouveaux objets à chaque pas (ROADMAP, sprint 4), pour couvrir
            # toute la plage (R, cx, cy) au lieu de se spécialiser sur un seul tirage. Adam le tolère ;
            # L-BFGS, lui, travaillera ensuite sur des points figés.
            points = sample_param_points(cfg)
        optimizer.zero_grad()                                     # sinon les gradients s'additionnent entre les pas
        terms = compute_losses(model, points, cfg)                # L_IC, L_BC, L_res
        loss = total_loss(terms, cfg.W_IC, cfg.W_BC, cfg.W_RES)  # Éq. 4
        loss.backward()                                           # gradients de L par rapport aux poids
        optimizer.step()
        scheduler.step()                                          # compte les pas pour faire décroître le lr

        # detach : sans lui, history garderait en mémoire le graphe de calcul de chaque pas
        history[it] = torch.stack([loss, terms.ic, terms.bc, terms.res]).detach()  # (4,)
        if it % cfg.LOG_EVERY == 0 or it == cfg.ADAM_ITERS - 1:
            _log_progress("Adam", it, history[it], scheduler.get_last_lr()[0], time.perf_counter() - start)

    return history.cpu()


def train_lbfgs(model: nn.Module, points: CollocationPoints, cfg: Config = CFG) -> torch.Tensor:
    """Affine le réseau par L-BFGS (quasi-Newton), après Adam, sur les mêmes points figés.

    L-BFGS estime la courbure de la perte à partir des derniers gradients : il converge bien
    plus finement qu'Adam près d'un minimum, mais exige une perte déterministe. D'où le
    full-batch et les points figés (AGENTS § 6) : rééchantillonner ici fait échouer la
    recherche linéaire (piège § 7).

    Un seul appel à optimizer.step fait jusqu'à LBFGS_MAX_ITER itérations ; à chacune, la
    recherche linéaire de Wolfe rappelle la closure une ou plusieurs fois.

    Args:
        model: réseau θ̂, entraîné en place.
        points: les points IC, BC et résidu de la phase Adam.
        cfg: configuration (LBFGS_*, poids W_*, LOG_EVERY).

    Returns:
        Historique des pertes, forme (n_évaluations, 4), colonnes [L, L_IC, L_BC, L_res], sur CPU.
        Une ligne par évaluation de la perte : environ 1,25 × LBFGS_MAX_ITER au plus (max_eval de
        PyTorch, vérifié après chaque itération : la dernière recherche linéaire peut le dépasser de 25).
    """
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=cfg.LBFGS_LR,                         # 1 : la recherche linéaire choisit elle-même la longueur du pas
        max_iter=cfg.LBFGS_MAX_ITER,
        history_size=cfg.LBFGS_HISTORY_SIZE,     # nombre de paires (pas, variation du gradient) gardées pour la courbure
        line_search_fn=cfg.LBFGS_LINE_SEARCH,    # Wolfe fort : garantit une baisse suffisante de la perte à chaque pas
    )
    history = []  # liste de tenseurs (4,) : on ne connaît pas d'avance le nombre d'évaluations
    start = time.perf_counter()

    def closure() -> torch.Tensor:
        """Recalcule la perte et ses gradients : L-BFGS l'appelle à chaque essai de pas."""
        optimizer.zero_grad()
        terms = compute_losses(model, points, cfg)
        loss = total_loss(terms, cfg.W_IC, cfg.W_BC, cfg.W_RES)  # Éq. 4, mêmes poids qu'avec Adam
        loss.backward()
        history.append(torch.stack([loss, terms.ic, terms.bc, terms.res]).detach())  # (4,)
        n_eval = len(history) - 1
        if n_eval % cfg.LOG_EVERY == 0:
            _log_progress("L-BFGS", n_eval, history[-1], cfg.LBFGS_LR, time.perf_counter() - start)
        return loss

    optimizer.step(closure)
    return torch.stack(history).cpu()  # (n_évaluations, 4)


def _log_progress(phase: str, it: int, losses: torch.Tensor, lr: float, elapsed_s: float) -> None:
    """Affiche une ligne de journal : seule lecture des pertes côté CPU, tous les LOG_EVERY pas.

    Args:
        phase: "Adam" ou "L-BFGS".
        it: numéro de l'itération (Adam) ou de l'évaluation de la perte (L-BFGS).
        losses: pertes de l'itération, forme (4,), [L, L_IC, L_BC, L_res].
        lr: pas d'apprentissage courant.
        elapsed_s: temps écoulé depuis le début de la phase, en secondes.
    """
    total, ic, bc, res = losses.tolist()
    print(
        f"{phase:6s} {it:6d} | L {total:.3e} | IC {ic:.3e} | BC {bc:.3e} | res {res:.3e} "
        f"| lr {lr:.2e} | {elapsed_s:7.1f} s",
        flush=True,  # le journal s'affiche en direct, même redirigé vers un fichier
    )


def save_checkpoint(path: Path, model: nn.Module, cfg: Config, history: torch.Tensor, train_time_s: float) -> None:
    """Sauvegarde tout ce qu'il faut pour réévaluer le réseau sans le réentraîner.

    Args:
        path: fichier .pt de destination ; son dossier est créé si besoin.
        model: réseau entraîné.
        cfg: configuration de l'entraînement (architecture, objet, ε, horizon…).
        history: pertes renvoyées par train_adam, forme (n_iter, 4).
        train_time_s: durée de l'entraînement, en secondes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),  # poids et biais de chaque couche
        "config": config_to_dict(cfg),      # pour reconstruire le même réseau et le même θ₀_ε
        "history": history,
        "train_time_s": train_time_s,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: Path) -> tuple[nn.Module, Config, dict]:
    """Recharge un checkpoint écrit par save_checkpoint, prêt pour l'évaluation (scripts/evaluate.py).

    Args:
        path: fichier .pt.

    Returns:
        (model, cfg, checkpoint) : réseau en mode évaluation sur le device courant, sa
        configuration, et le dictionnaire brut (clés history et train_time_s notamment).
    """
    # weights_only=True : ne recharge que des données (tenseurs, nombres, str), jamais du code
    checkpoint = torch.load(path, map_location=CFG.DEVICE, weights_only=True)
    # DEVICE dépend de la machine, pas de l'expérience : on garde celui de la machine courante
    cfg = replace(config_from_dict(checkpoint["config"]), DEVICE=CFG.DEVICE)
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, cfg, checkpoint


def sample_points(cfg: Config) -> CollocationPoints:
    """Tire les points adaptés au mode : 6 colonnes [x, y, τ, R, cx, cy] en « param », 3 sinon.

    Args:
        cfg: configuration (MODE, nombres de points).

    Returns:
        Points IC, BC et résidu.
    """
    if cfg.MODE == "param":
        return sample_param_points(cfg)
    return sample_collocation_points(cfg)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Lit la ligne de commande.

    Args:
        argv: liste d'arguments ; None (usage normal) lit ceux de la ligne de commande.

    Returns:
        Namespace avec les champs mode, shape, radius, cx, cy, adam_iters, lbfgs_iters, resume et name.
    """
    parser = argparse.ArgumentParser(description="Entraîne le PINN de diffusion thermique 2D.")
    parser.add_argument("--mode", choices=["soft", "hard", "param"], default="soft",
                        help="soft : IC et BC imposées par la perte (Éq. 4) ; hard : par construction du réseau ; "
                             "param : PINN paramétrique theta(x, y, tau, R, cx, cy), pertes soft")
    parser.add_argument("--shape", choices=["disque", "pave"], default=CFG.OBJECT_SHAPE,
                        help=f"forme de l'objet (défaut : {CFG.OBJECT_SHAPE}) ; la démo a besoin d'un PINN paramétrique par forme")
    parser.add_argument("--radius", type=float, default=CFG.OBJECT_RADIUS,
                        help=f"rayon (ou demi-côté) de l'objet, sans dimension (défaut : {CFG.OBJECT_RADIUS}) ; ignoré en mode param")
    parser.add_argument("--cx", type=float, default=CFG.OBJECT_CX, help=f"abscisse du centre (défaut : {CFG.OBJECT_CX})")
    parser.add_argument("--cy", type=float, default=CFG.OBJECT_CY, help=f"ordonnée du centre (défaut : {CFG.OBJECT_CY})")
    parser.add_argument("--adam-iters", type=int, default=CFG.ADAM_ITERS,
                        help=f"nombre d'itérations Adam (défaut : {CFG.ADAM_ITERS})")
    parser.add_argument("--lbfgs-iters", type=int, default=CFG.LBFGS_MAX_ITER,
                        help=f"itérations L-BFGS après Adam, 0 pour s'en passer (défaut : {CFG.LBFGS_MAX_ITER})")
    parser.add_argument("--resume", default=None,
                        help="checkpoint Adam seul à poursuivre par L-BFGS ; --mode, l'objet et --adam-iters sont alors ignorés")
    parser.add_argument("--name", default=None,
                        help="nom du checkpoint, sans extension (défaut : <mode>_adam<N>_lbfgs<M>)")
    return parser.parse_args(argv)


def _train_adam_from_scratch(args: argparse.Namespace) -> tuple[nn.Module, Config, CollocationPoints, torch.Tensor, float]:
    """Tire les points, construit le réseau et fait la phase Adam (cas sans --resume).

    Args:
        args: options de la ligne de commande (mode, objet, adam_iters, lbfgs_iters).

    Returns:
        (model, cfg, points, adam_history, adam_time_s) : réseau entraîné, config de l'expérience,
        points du premier pas (ceux que L-BFGS reprendra), historique (ADAM_ITERS, 4), durée en s.
    """
    cfg = replace(CFG, MODE=args.mode, OBJECT_SHAPE=args.shape,
                  OBJECT_RADIUS=args.radius, OBJECT_CX=args.cx, OBJECT_CY=args.cy,
                  ADAM_ITERS=args.adam_iters, LBFGS_MAX_ITER=args.lbfgs_iters)  # replace relance les garde-fous
    set_seeds(cfg.SEED)
    points = sample_points(cfg)  # tirés une fois, figés ensuite (Raissi 2019 ; L-BFGS l'exige)
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Mode {cfg.MODE} | objet {cfg.OBJECT_SHAPE} | {n_params} paramètres | Adam {cfg.ADAM_ITERS} it. "
          f"| L-BFGS <= {cfg.LBFGS_MAX_ITER} it. | device {cfg.DEVICE}", flush=True)
    start = time.perf_counter()
    adam_history = train_adam(model, points, cfg)
    return model, cfg, points, adam_history, time.perf_counter() - start


def _resume_adam_checkpoint(path: Path, lbfgs_iters: int) -> tuple[nn.Module, Config, CollocationPoints, torch.Tensor, float]:
    """Recharge un checkpoint où seul Adam a tourné, pour le poursuivre par L-BFGS (option --resume).

    Évite de refaire les 2 h d'Adam : la phase L-BFGS d'une variante reprend la baseline.
    On garde la config du checkpoint : avec la même graine, sample_points retire alors
    exactement les points de la phase Adam.

    Args:
        path: checkpoint écrit par main avec --lbfgs-iters 0 (ou par le sprint 2).
        lbfgs_iters: nombre maximal d'itérations L-BFGS à faire.

    Returns:
        (model, cfg, points, adam_history, adam_time_s), comme _train_adam_from_scratch ; cfg est
        la config du checkpoint, avec LBFGS_MAX_ITER mis à jour.
    """
    model, cfg, checkpoint = load_checkpoint(path)
    history = checkpoint["history"]
    # Adam écrit une ligne par itération : une ligne de plus signifie que L-BFGS est déjà passé.
    if history.shape[0] != cfg.ADAM_ITERS:
        raise ValueError(f"{path} n'est pas un checkpoint Adam seul : "
                         f"{history.shape[0]} lignes d'historique pour {cfg.ADAM_ITERS} itérations Adam")
    model.train()  # load_checkpoint le rend en mode évaluation
    cfg = replace(cfg, LBFGS_MAX_ITER=lbfgs_iters)
    set_seeds(cfg.SEED)
    points = sample_points(cfg)  # même graine, même config : les points de la phase Adam
    print(f"Reprise de {path} | mode {cfg.MODE} | L-BFGS <= {cfg.LBFGS_MAX_ITER} it. | device {cfg.DEVICE}", flush=True)
    return model, cfg, points, history, checkpoint["train_time_s"]


def main(argv: list[str] | None = None) -> Path:
    """Entraîne le PINN (Adam puis L-BFGS) et écrit son checkpoint dans CHECKPOINT_DIR.

    Args:
        argv: arguments de la ligne de commande ; None en usage normal.

    Returns:
        Chemin du checkpoint écrit.
    """
    args = parse_args(argv)
    if args.resume is None:
        model, cfg, points, adam_history, adam_time_s = _train_adam_from_scratch(args)
    else:
        model, cfg, points, adam_history, adam_time_s = _resume_adam_checkpoint(Path(args.resume), args.lbfgs_iters)

    lbfgs_history = torch.zeros(0, 4)  # (0, 4) : rien à ajouter si L-BFGS est désactivé
    lbfgs_time_s = 0.0
    if cfg.LBFGS_MAX_ITER > 0:
        start = time.perf_counter()
        lbfgs_history = train_lbfgs(model, points, cfg)
        lbfgs_time_s = time.perf_counter() - start

    history = torch.cat([adam_history, lbfgs_history])  # (ADAM_ITERS + n_évaluations, 4) : L-BFGS commence à la ligne ADAM_ITERS
    name = args.name if args.name is not None else f"{cfg.MODE}_adam{cfg.ADAM_ITERS}_lbfgs{cfg.LBFGS_MAX_ITER}"
    path = cfg.CHECKPOINT_DIR / f"{name}.pt"
    save_checkpoint(path, model, cfg, history, adam_time_s + lbfgs_time_s)
    print(f"Checkpoint écrit : {path} | Adam {adam_time_s:.0f} s | L-BFGS {lbfgs_time_s:.0f} s "
          f"({lbfgs_history.shape[0]} évaluations) | L finale {history[-1, 0].item():.3e}", flush=True)
    return path


if __name__ == "__main__":
    main()
