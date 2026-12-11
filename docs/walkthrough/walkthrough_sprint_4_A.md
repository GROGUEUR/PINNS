# Walkthrough — Sprint 4, binôme A (PINN paramétrique)

> Date : 2026-12-11. Auteur : A (avec l'assistant IA). Relecteur : B.
> But de ce document : que B puisse ré-expliquer chaque ligne de A à voix haute (« explain-back »),
> et que A retrouve en 5 minutes ce qu'il a fait et pourquoi, avant l'oral.
> À lire après `walkthrough_sprint_3_A.md` : le choix « soft » du paramétrique vient de ses mesures.

## 1. Périmètre (ROADMAP § 3, sprint 4, colonne A)

| Livrable | Fichier | État |
|---|---|---|
| Entrée (x, y, τ, R, cx, cy) → θ, paramètres remis à l'échelle | `src/model.py` (`ParametricPINN`, `params_to_unit_range`) | fait, 4 tests |
| IC lissée dépendant des paramètres | `src/geometry.py` (`theta_initial_param`), `src/physics.py` (`initial_target`) | fait, 4 tests |
| Paramètres tirés au hasard, un objet par point | `src/sampling.py` (`sample_object_params`, `sample_param_points`) | fait, 3 tests |
| Nouveaux objets à chaque pas Adam | `src/train.py` (`train_adam`) | fait, 1 test |
| Ligne de commande `--mode param`, `--shape` | `src/train.py` | fait, 2 tests |
| Champ complet pour la démo, en un batch | `src/model.py` (`predict_param_field`) | fait, 1 test |
| Plan B : objets fixes au choix | `src/train.py` (`--radius`, `--cx`, `--cy`) | fait, 1 test |
| Plages qui tiennent dans la pièce | `src/config.py` (garde-fou) | fait, 1 test |
| Entraînements (disque, pavé) | — | **à lancer sur skinner** (§ 10) |

Non touché, car colonne B : `app.py`, `scripts/evaluate.py`.

## 2. Ordre dans lequel le travail a été fait

1. **Choix soft plutôt que hard** pour le paramétrique, d'après l'essai du sprint 3 (§ 8 ci-dessous).
2. TDD, du bas vers le haut : `theta_initial_param`, puis le tirage 6D, puis `ParametricPINN` et
   `predict_param_field`, puis la cible de L_IC, puis `train_adam` et `main`.
3. Mesures de coût (une itération, le tirage, le champ complet), puis rédaction.

## 3. `src/geometry.py`

### `distance_to_center` (lignes 19–47) : centre optionnel

Deux arguments en plus, `cx` et `cy`, `None` par défaut. `None` signifie « le centre de la config », donc tous
les appels du sprint 1 restent valides. Avec des tenseurs (N, 1), chaque point a son propre centre :
`x - cx` est une soustraction élément par élément.

### `theta_initial_param` (lignes 67–91)

```python
d = distance_to_center(x, y, cfg, cx, cy)
return 0.5 * (1.0 - torch.tanh((d - radius) / cfg.EPS_IC))
```

La formule de `theta_initial`, avec le rayon et le centre en arguments. `theta_initial` (lignes 50–64)
l'appelle désormais avec les valeurs de la config : **une seule formule** pour θ₀_ε dans tout le dépôt, donc
la même pour le PINN fixe, le paramétrique et le DF. Le test
`test_theta_initial_param_redonne_theta_initial_avec_l_objet_de_la_config` vérifie l'égalité exacte.

## 4. `src/sampling.py`

### `sample_object_params` (lignes 151–164)

```python
u = torch.rand(n, 3, device=cfg.DEVICE)
radius = cfg.PARAM_R_MIN + (cfg.PARAM_R_MAX - cfg.PARAM_R_MIN) * u[:, 0:1]
centers = cfg.PARAM_CENTER_MIN + (cfg.PARAM_CENTER_MAX - cfg.PARAM_CENTER_MIN) * u[:, 1:3]
```

Loi uniforme sur [a, b] : a + (b − a)·u. Rayon dans [0,05 ; 0,2], centre dans [0,3 ; 0,7]². `u[:, 0:1]`
garde la forme (n, 1).

### `_sample_around_objects` (lignes 167–183)

```python
half_side = params[:, 0:1] + cfg.ic_edge_band
u = torch.rand(params.shape[0], 2, device=cfg.DEVICE)
return params[:, 1:3] + half_side * (2.0 * u - 1.0)
```

Un point par objet, uniforme dans le carré de centre (cx, cy) et de demi-côté R + 3ε. Ce carré contient
**le cœur** de l'objet (θ₀_ε = 1) **et** la bande où θ₀_ε passe de 1 à 0. `2u − 1` est uniforme dans [−1, 1].

- **Pourquoi pas la méthode du sprint 1** (rejet dans la bande |d − R| ≤ 3ε) ? D'abord, chaque point a ici son
  propre objet ; ensuite, au sprint 2, cette bande avait laissé le cœur de l'objet presque sans points
  (43 sur 5 000), d'où le dôme à 142 °C au centre (`walkthrough_sprint_2_A.md` § 9). Le carré couvre le cœur.
- **Pas de rejet** : un seul tirage vectorisé, sans boucle.
- **Le carré reste dans la pièce** : c'est le garde-fou de `Config` (§ 7).

### `sample_param_points` (lignes 186–211)

Trois familles de forme (N, 6), colonnes [x, y, τ, R, cx, cy] :

| Famille | (x, y, τ) | (R, cx, cy) |
|---|---|---|
| IC (N_IC) | 50 % autour de l'objet du point, 50 % uniformes ; τ = 0 | un objet par point |
| BC (N_BC) | `sample_bc_points` du sprint 1 (murs, τ uniforme) | un objet par point |
| Résidu (N_RES) | `sample_residual_points` du sprint 1 (τ = u²) | un objet par point |

On réutilise les tirages du sprint 1 pour (x, y, τ) : les mêmes lois, déjà testées.

## 5. `src/model.py`

### `MLP` (lignes 32–78) : `n_inputs`

`sizes = (n_inputs, *hidden_layers, 1)` : 3 entrées par défaut (aucun changement pour soft et hard), 6 pour le
paramétrique. 6 → [64]×4 → 1 fait 12 993 paramètres, soit 192 de plus que la baseline (3 colonnes de 64
poids en plus dans la première couche).

### `params_to_unit_range` (lignes 113–128)

```python
low = torch.tensor([cfg.PARAM_R_MIN, cfg.PARAM_CENTER_MIN, cfg.PARAM_CENTER_MIN], device=params.device)
high = torch.tensor([cfg.PARAM_R_MAX, cfg.PARAM_CENTER_MAX, cfg.PARAM_CENTER_MAX], device=params.device)
return (params - low) / (high - low)
```

(p − p_min)/(p_max − p_min) envoie chaque paramètre dans [0, 1]. Le MLP applique ensuite `2z − 1`, comme pour
(x, y, τ). Sans cela, R ∈ [0,05 ; 0,2] deviendrait [−0,9 ; −0,6] après `2z − 1` : le réseau verrait le rayon
presque constant. `low` et `high` ont la forme (3,), qui est diffusée sur les N lignes de `params` (N, 3).

### `ParametricPINN` (lignes 131–156)

```python
params01 = params_to_unit_range(points[:, 3:6], self.cfg)
return self.net(torch.cat([points[:, 0:3], params01], dim=1))
```

Version **soft** : IC et BC passent par la perte, comme la baseline (§ 8). Le réseau reçoit
[x, y, τ, R̃, c̃x, c̃y], tout dans [0, 1].

### `predict_param_field` (lignes 159–183) : l'interface avec la démo de B

```python
tau_grid, x_grid, y_grid = torch.meshgrid(tau, coords, coords, indexing="ij")
xyt = torch.stack([x_grid.reshape(-1), y_grid.reshape(-1), tau_grid.reshape(-1)], dim=1)
params = torch.tensor([[radius, cx, cy]], device=cfg.DEVICE).expand(xyt.shape[0], 3)
with torch.no_grad():
    theta = model(torch.cat([xyt, params], dim=1))
return theta.reshape(tau.shape[0], cfg.FD_N, cfg.FD_N).cpu().numpy()
```

- **Un seul batch** de n_t × 101 × 101 points (520 251 pour 51 instants) : 0,7 à 0,9 s sur le portable (§ 9).
  C'est le pré-calcul de `AGENTS.md` § 6 : ensuite, le slider du temps ne fait qu'indexer `field[k]`.
- **`meshgrid(..., indexing="ij")`** : `field[k, i, j]` = θ̂(x_i, y_j, t*_k), la convention de
  `initial_condition_grid` et du DF de B. Le test vérifie une case précise, `field[1, 3, 7]`.
- **`expand`** répète l'objet sur toutes les lignes **sans copier la mémoire**.
- **`t_star / T_STAR_MAX`** : la démo raisonne en t* (comme le DF), le réseau attend τ.
- **`torch.no_grad()`** : pas de graphe, donc pas les ≈ 130 Mo d'activations à garder par couche.

### `build_model` (lignes 186–202)

`MODE == "param"` → `ParametricPINN`. Comme pour le mode hard, le checkpoint se recharge seul dans la bonne variante.

## 6. `src/physics.py` et `src/train.py`

### `initial_target` (`physics.py`, lignes 63–77)

```python
if xyt_ic.shape[1] == 6:
    return theta_initial_param(x, y, xyt_ic[:, 3:4], xyt_ic[:, 4:5], xyt_ic[:, 5:6], cfg)
return theta_initial(x, y, cfg)
```

La cible de L_IC est θ₀_ε de **l'objet de chaque point**. On décide d'après le nombre de colonnes : ainsi
`compute_losses`, `loss_bc` et `loss_res` n'ont pas changé.

### `pde_residual` : aucun changement

Il dérive par rapport à toutes les colonnes, mais ne lit que `grad[:, 0:1]`, `[:, 1:2]` et `[:, 2:3]`, puis
les dérivées secondes en x et y. R, cx, cy sont des constantes pour l'EDP : elles changent la solution, pas
l'équation. `test_residu_ne_derive_que_par_rapport_a_x_y_tau` le vérifie (ce test passait dès son écriture :
c'est un garde-fou du contrat « 6 colonnes », pas un test de fonctionnalité nouvelle).

### `train_adam` (`train.py`, lignes 37–79) : nouveaux objets à chaque pas

```python
if cfg.MODE == "param" and it > 0:
    points = sample_param_points(cfg)
```

- ROADMAP : « on tire les paramètres au hasard à chaque batch ». Avec des points figés, le réseau ne verrait que
  20 000 objets et 5 000 points IC, **un par objet** ; en 20 000 pas, il voit 10⁸ points IC.
- `it > 0` : le premier pas utilise les points reçus de `main`, ceux que L-BFGS reprendra.
- Coût : 6,5 ms par tirage, environ 1 % d'une itération.
- L-BFGS travaille ensuite sur **un** tirage figé (sa recherche linéaire l'exige, sprint 3).

## 7. `src/config.py` : ce qui a été ajouté

| Ligne | Ajout | Rôle |
|---|---|---|
| 78–81, 174–175 | `MODE` accepte `"param"` | PINN paramétrique |
| 197–198 | garde-fou « plage vide » | `PARAM_R_MIN < PARAM_R_MAX`, idem pour le centre |
| 199–201 | garde-fou « objet dans la pièce » | R_max + 3ε = 0,23 < centre min = 0,3 : le plus grand objet élargi tient toujours dans la pièce, donc le carré de densification de l'IC aussi, et l'IC ne contredit pas la BC |

Les plages `PARAM_*` existaient depuis le sprint 0 (ROADMAP : r ∈ [0,05 ; 0,2], centre ∈ [0,3 ; 0,7]).

## 8. Décisions prises par A, à valider par B (reportées dans `AGENTS.md` § 10)

| Décision | Alternative écartée | Pourquoi |
|---|---|---|
| Paramétrique **soft** | hard constraints (θ₀_ε paramétrique dans le réseau) | essai du sprint 3 : hard 22 fois pire que soft sur l'objet fixe (L2 rel. 12,7 contre 0,555) ; à revoir si le run hard sur skinner décolle |
| Un objet différent par point | un objet par batch | 20 000 objets vus par pas au lieu d'un ; même coût |
| Nouveaux objets à chaque pas Adam | points figés comme la baseline | couvrir l'espace 6D ; c'est ce que dit la ROADMAP |
| IC densifiée dans le carré autour de l'objet élargi | rejet dans la bande du bord (sprint 1) | couvre aussi le cœur, cause du dôme du sprint 2 ; pas de boucle |
| Même réseau [64]×4 | réseau plus large | à juger sur skinner : si l'erreur paramétrique est bien plus grande que celle du PINN fixe, essayer `replace(CFG, HIDDEN_LAYERS=(128,)*4)` |
| Un PINN paramétrique par forme (`--shape`) | la forme en 7e entrée | la forme n'est pas continue ; deux petits réseaux sont plus simples à expliquer |
| L-BFGS après Adam, comme les autres variantes | Adam seul | uniformité ; si L-BFGS sur-ajuste son tirage figé, `--lbfgs-iters 0` |

## 9. Mesures faites

**Aucun entraînement paramétrique n'a été lancé** (skinner, § 10). Mesures de coût sur le portable, CPU au
repos, 4 threads :

| Mesure | Valeur |
|---|---|
| Une itération Adam, 29 000 points à 6 colonnes | 0,500 s (soft à 3 colonnes : 0,363 s) |
| 20 000 itérations Adam | ≈ 2 h 50 |
| Tirage complet `sample_param_points` (à chaque pas) | 6,5 ms |
| `predict_param_field`, 51 × 101 × 101 = 520 251 points, un batch | 0,7 à 0,9 s |
| Essai de bout en bout, `--mode param --adam-iters 1 --lbfgs-iters 1` | checkpoint écrit, rechargé en `ParametricPINN` |
| Extrait du § 10 exécuté tel quel (réseau non entraîné, r = 0,15, centre (0,4 ; 0,6)) | DF 0,72 s, PINN 0,58 s, maximum de θ₀ du DF en (0,4 ; 0,6) : convention de grille cohérente |
| Tests | 88 passés |

## 10. Passage de relais

**Pour B (`app.py`)** :

```python
from dataclasses import replace
from pathlib import Path
from src.config import CFG
from src.geometry import initial_condition_grid
from src.model import predict_param_field
from src.train import load_checkpoint
from src.fd_solver import run_fd_solver

model, cfg, _ = load_checkpoint(Path("checkpoints/demo_param_disque.pt"))   # cfg.MODE == "param"
# Quand un slider change (r, cx, cy) :
obj = replace(cfg, OBJECT_RADIUS=r, OBJECT_CX=cx, OBJECT_CY=cy)              # même forme et même ε que le PINN
theta0_obj = initial_condition_grid(obj)                                    # (101, 101), convention [i, j] = (x_i, y_j)
t_save, X, Y, theta_df, _ = run_fd_solver(custom_theta_0=lambda X, Y: theta0_obj.copy())  # callable (X, Y) → grille
theta_pinn = predict_param_field(model, r, cx, cy, t_save, cfg)             # (51, 101, 101), < 1 s
# Le slider t indexe ensuite theta_pinn[k] et theta_df[k].
```

- `predict_param_field` attend des **t\*** (comme `t_save` du DF), pas des τ.
- Plages valides : r ∈ [0,05 ; 0,2], cx, cy ∈ [0,3 ; 0,7] (`CFG.PARAM_*`). En dehors, le réseau extrapole.
- `scripts/evaluate.py` envoie des points à 3 colonnes : il ne marche pas tel quel pour un checkpoint « param ».
  Pour l'évaluer, prendre 3 ou 4 objets, lancer le DF de chacun comme ci-dessus et comparer avec `metrics.py`.
- `run_fd_solver` prend la grille et le pas de temps dans `CFG`, et l'IC dans `custom_theta_0`, une **fonction**
  `(X, Y) → θ₀` : on lui passe une fonction qui renvoie la grille de l'objet. `.copy()` parce que le solveur
  écrit dans ce tableau (BC, pas de temps). Ses grilles `X, Y` sont en `indexing="ij"`, comme `initial_condition_grid`.

**Pour skinner** (après les sprints de B) :

```bash
mkdir -p logs
python -m src.train --mode param --shape disque --name demo_param_disque > logs/demo_param_disque.txt 2>&1
python -m src.train --mode param --shape pave   --name demo_param_pave   > logs/demo_param_pave.txt 2>&1
```

- Préfixe `demo_` : ces checkpoints sont versionnés (exception de `.gitignore`, `AGENTS.md` § 4). Environ
  400 Ko chacun, surtout à cause de l'historique des pertes.
- **Plan B** si l'erreur du paramétrique est trop grande : 3 ou 4 PINN à objet fixe, un par objet du menu de la
  démo, par exemple `python -m src.train --radius 0.15 --cx 0.4 --cy 0.6 --name demo_r015_c04_06`.

## 11. Questions d'examinateur, doigt sur la ligne

- **Pourquoi ramener R, cx, cy dans [0, 1] ?** Ils n'occupent qu'une petite partie de [0, 1] (R : 15 %). Après
  `2z − 1`, le réseau les verrait presque constants et apprendrait mal leur effet.
- **Pourquoi le résidu ne dérive-t-il pas par rapport à R ?** L'EDP porte sur x, y, t. R, cx, cy fixent l'IC,
  donc la solution, mais pas l'équation : pour un objet donné, ce sont des constantes.
- **Pourquoi un objet différent par point ?** À coût égal, le réseau voit 20 000 objets à chaque pas au lieu
  d'un : il doit apprendre la dépendance en (R, cx, cy), pas un objet particulier.
- **Pourquoi retirer les points à chaque pas Adam, mais pas pendant L-BFGS ?** Adam est une descente
  stochastique : changer de points à chaque pas revient à changer de mini-batch. L-BFGS compare des pertes entre
  itérations pour estimer la courbure : la perte doit rester la même fonction.
- **Pourquoi pas de hard constraints pour le paramétrique ?** Avec θ₀_ε dans le réseau, son laplacien (≈ 4 000
  près du bord) entre dans le résidu ; l'essai du sprint 3 donne une erreur 22 fois plus grande qu'en soft.
- **Pourquoi la démo est-elle instantanée ?** Un changement de paramètre déclenche une seule inférence de
  520 251 points (< 1 s) ; le slider t indexe ensuite un tableau déjà calculé.
- **Pourquoi `expand` et pas `repeat` ?** `expand` crée une vue qui répète l'objet sur les 520 251 lignes sans
  copier la mémoire ; `torch.cat` fait ensuite la seule copie nécessaire.
- **Que vaut l'IC d'un objet de rayon 0,05 au centre (0,3 ; 0,3) ?** `theta_initial_param` avec ces valeurs :
  ½[1 − tanh((d − 0,05)/0,01)], ≈ 1 au centre, ½ sur le cercle d = 0,05.
- **Peut-on mettre deux objets ?** Oui, sans réentraîner (bonus 1 de la ROADMAP) : l'EDP est linéaire et la
  BC homogène en θ, donc θ = θ₁ + θ₂ si les deux objets ne se chevauchent pas. Deux appels à
  `predict_param_field`, puis une somme.
