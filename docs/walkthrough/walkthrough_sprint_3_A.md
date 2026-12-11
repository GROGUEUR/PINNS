# Walkthrough — Sprint 3, binôme A (L-BFGS, hard constraints, reprise d'un checkpoint)

> Date : 2026-12-11. Auteur : A (avec l'assistant IA). Relecteur : B.
> But de ce document : que B puisse ré-expliquer chaque ligne de A à voix haute (« explain-back »),
> et que A retrouve en 5 minutes ce qu'il a fait et pourquoi, avant l'oral.

## 1. Périmètre (ROADMAP § 3, sprint 3, colonne A)

| Livrable | Fichier | État |
|---|---|---|
| L-BFGS après Adam, full-batch, points figés, closure | `src/train.py` (`train_lbfgs`) | fait, 2 tests |
| Hard constraints θ̂ = θ₀_ε + τ·x(1−x)·y(1−y)·N | `src/model.py` (`HardConstraintPINN`) | fait, 4 tests |
| Choix de la variante par la config | `src/config.py` (`MODE`) | fait, 1 test |
| Ligne de commande : `--mode hard`, `--lbfgs-iters`, `--resume` | `src/train.py` | fait, 4 tests |
| Mesure du temps d'entraînement | `src/train.py` (journal + `train_time_s`) | fait, Adam et L-BFGS séparés dans le journal |
| Entraînements complets (soft + L-BFGS, hard) | — | **à lancer sur skinner** (§ 10) |

Non touché, car colonne B : `weighting.py`, RAD, `scripts/ablation.py`, `scripts/evaluate.py`.

Commandes :

```bash
python -m pytest -q
python -m src.train --adam-iters 200 --lbfgs-iters 50                 # essai rapide, soft
python -m src.train --mode hard --adam-iters 200 --lbfgs-iters 50     # essai rapide, hard
python -m src.train --resume checkpoints/baseline_soft.pt --name soft_lbfgs   # L-BFGS à la suite de la baseline
```

## 2. Ordre dans lequel le travail a été fait

1. Relecture de `AGENTS.md`, `ROADMAP.md`, des walkthroughs du sprint 2 (A et B) et du code de B.
2. **Essai jetable soft contre hard** (hors dépôt, 2 000 itérations Adam sur un quart des points) avant
   d'écrire le mode hard : la formule verrouillée risquait de mal s'entraîner (§ 9).
3. TDD, chaque test vu en échec avant d'écrire le code : `MODE` dans la config, `HardConstraintPINN`,
   puis `train_lbfgs`, puis `main` (`--mode`, `--lbfgs-iters`, `--resume`).
4. Bug trouvé en lançant la ligne de commande avec la sortie redirigée sous Windows (§ 7, dernier test).
5. Rédaction de ce document et mise à jour de `docs/physics.md` § 11 et de `AGENTS.md` § 3 et § 10.

## 3. `src/train.py`, fonction par fonction

### `train_lbfgs` (lignes 82–125)

```python
optimizer = torch.optim.LBFGS(model.parameters(), lr=cfg.LBFGS_LR, max_iter=cfg.LBFGS_MAX_ITER,
                              history_size=cfg.LBFGS_HISTORY_SIZE, line_search_fn=cfg.LBFGS_LINE_SEARCH)
history = []

def closure() -> torch.Tensor:
    optimizer.zero_grad()
    terms = compute_losses(model, points, cfg)
    loss = total_loss(terms, cfg.W_IC, cfg.W_BC, cfg.W_RES)
    loss.backward()
    history.append(torch.stack([loss, terms.ic, terms.bc, terms.res]).detach())
    ...
    return loss

optimizer.step(closure)
```

- **Pourquoi une closure ?** L-BFGS ne fait pas un pas par appel comme Adam : à chaque itération, la
  recherche linéaire essaie plusieurs longueurs de pas et a besoin de **recalculer la perte et le gradient**
  pour chacune. La closure est la fonction qu'il rappelle pour cela.
- **Un seul `optimizer.step(closure)`** fait jusqu'à `LBFGS_MAX_ITER` = 3 000 itérations. PyTorch s'arrête
  aussi plus tôt si le gradient ou la variation de la perte deviennent minuscules.
- **`lr=1`** : avec `line_search_fn="strong_wolfe"`, c'est la recherche linéaire qui choisit la longueur du
  pas ; `lr` n'est que le premier essai. Les conditions de Wolfe fortes garantissent une baisse suffisante de la
  perte et une pente qui ne reste pas trop raide.
- **`history_size=50`** : L-BFGS garde les 50 dernières paires (pas, variation du gradient) pour estimer la
  courbure (l'inverse de la hessienne) sans jamais la stocker : c'est le « L » (*limited memory*).
- **Points figés, full-batch** : `points` ne change jamais pendant `train_lbfgs`. La recherche linéaire compare
  des pertes entre elles ; si les points changeaient, la perte ne serait plus la même fonction et la recherche
  échouerait (piège `AGENTS.md` § 7).
- **`history` est une liste**, pas un tenseur pré-alloué comme pour Adam : on ne sait pas d'avance combien
  d'évaluations la recherche linéaire fera. Une ligne par **évaluation** de la perte, pas par itération ; environ
  1,25 × `max_iter` au plus (`max_eval` de PyTorch, vérifié en fin d'itération : la dernière recherche linéaire
  peut le dépasser de 25 évaluations, `max_ls`).
- **Mêmes poids `W_*` qu'Adam** : la fonction minimisée ne change pas entre les deux phases.

### `_log_progress` (lignes 128–143)

Prend désormais `phase` (« Adam » ou « L-BFGS ») : le numéro affiché est une itération pour Adam, une
évaluation pour L-BFGS. Le `lr` affiché pour L-BFGS est constant (1), c'est normal.

### `sample_points` (lignes 186–197)

Choisit le tirage selon le mode : `sample_param_points` (6 colonnes) en « param » (sprint 4),
`sample_collocation_points` sinon. Utilisée à la fois au départ et à la reprise, pour que les deux
tirent exactement les mêmes points.

### `parse_args` (lignes 200–227)

| Option | Défaut | Rôle |
|---|---|---|
| `--mode` | `soft` | `soft`, `hard` ou `param` (sprint 4) |
| `--shape` | `disque` | forme de l'objet (sprint 4 : un PINN paramétrique par forme) |
| `--radius`, `--cx`, `--cy` | 0,1 ; 0,5 ; 0,5 | objet fixe (sprint 4, plan B de la démo) ; ignorés en mode `param` |
| `--adam-iters` | 20 000 | itérations Adam |
| `--lbfgs-iters` | 3 000 | itérations L-BFGS après Adam ; **0 = Adam seul** |
| `--resume` | aucun | checkpoint Adam seul à poursuivre par L-BFGS |
| `--name` | `<mode>_adam<N>_lbfgs<M>` | nom du checkpoint |

Le nom par défaut décrit l'expérience : `soft_adam20000_lbfgs3000.pt`.

### `_train_adam_from_scratch` (lignes 230–251)

Construit la config par `replace(CFG, MODE=..., OBJECT_SHAPE=..., OBJECT_RADIUS=..., ..., LBFGS_MAX_ITER=...)`
(ce qui relance les garde-fous de `Config`), puis, **dans cet ordre** : graines, tirage des points, réseau,
Adam. L'ordre compte : c'est lui qui rend la reprise exacte (ci-dessous).

### `_resume_adam_checkpoint` (lignes 254–280) : l'option `--resume`

```python
model, cfg, checkpoint = load_checkpoint(path)
if history.shape[0] != cfg.ADAM_ITERS:
    raise ValueError(...)
model.train()
cfg = replace(cfg, LBFGS_MAX_ITER=lbfgs_iters)
set_seeds(cfg.SEED)
points = sample_points(cfg)
```

- **But** : la baseline Adam a coûté 2 h. Pour la variante « + L-BFGS » de l'ablation, on repart de ses poids
  au lieu de refaire Adam.
- **Pourquoi les points sont-ils les mêmes ?** On reprend la config du checkpoint, on remet la même graine et on
  appelle le même tirage, dans le même ordre (graines puis points) qu'au départ. Le générateur aléatoire
  produit donc la même suite de nombres. Le réseau construit par `load_checkpoint` consomme des nombres
  aléatoires, mais avant `set_seeds`, donc sans effet.
- **Le garde-fou** : Adam écrit exactement une ligne d'historique par itération. Plus de lignes que
  `ADAM_ITERS` veut dire que L-BFGS est déjà passé ; on refuse plutôt que de mélanger deux historiques.
  `baseline_soft.pt` du sprint 2 (20 000 lignes, `ADAM_ITERS` = 20 000) est accepté.
- **Le checkpoint écrit** a la même forme qu'un entraînement d'une traite : historique Adam puis L-BFGS,
  `train_time_s` = durée d'Adam (lue dans l'ancien checkpoint) + durée de L-BFGS.

### `main` (lignes 283–311)

```python
if args.resume is None:
    model, cfg, points, adam_history, adam_time_s = _train_adam_from_scratch(args)
else:
    model, cfg, points, adam_history, adam_time_s = _resume_adam_checkpoint(...)
lbfgs_history = torch.zeros(0, 4)
if cfg.LBFGS_MAX_ITER > 0:
    lbfgs_history = train_lbfgs(model, points, cfg)
history = torch.cat([adam_history, lbfgs_history])
```

- `torch.zeros(0, 4)` : un historique vide de la bonne largeur. `torch.cat` fonctionne alors dans tous les cas,
  sans `if` de plus.
- **L-BFGS commence à la ligne `cfg.ADAM_ITERS`** de l'historique : c'est ce qu'il faut à `viz.py` pour
  marquer le passage Adam → L-BFGS sur les courbes de pertes.
- `--lbfgs-iters 0` saute L-BFGS : on n'appelle pas `torch.optim.LBFGS` avec `max_iter=0`, dont le
  comportement n'est pas documenté.

## 4. `src/model.py` : `HardConstraintPINN` (lignes 81–110)

```python
self.net = MLP(cfg.HIDDEN_LAYERS)
self.cfg = cfg
...
x, y, tau = xyt[:, 0:1], xyt[:, 1:2], xyt[:, 2:3]
theta0 = theta_initial(x, y, self.cfg)
walls = x * (1.0 - x) * y * (1.0 - y)
return theta0 + tau * walls * self.net(xyt)
```

- **IC exacte** : à τ = 0, le produit vaut 0, donc θ̂ = θ₀_ε, le **même** θ₀_ε que L_IC et que le DF de B.
- **BC exacte** : sur un mur, x(1−x)·y(1−y) = 0, donc θ̂ = θ₀_ε(mur). Le bord de l'objet est à 0,3 du mur
  le plus proche, soit 30 ε : tanh(30) vaut exactement 1 en float32, et θ₀_ε(mur) = 0.
- **`self.net` est le même MLP que la baseline** (12 801 paramètres) : la comparaison soft / hard ne change
  qu'une chose, la façon d'imposer IC et BC.
- **`self.cfg`** : θ₀_ε dépend de l'objet (forme, rayon, centre, ε). La config n'est pas un paramètre
  appris ; `state_dict` ne contient que les poids de `net`, préfixés `net.`.
- **On ne change rien dans `physics.py` ni dans `train_adam`** : L_IC et L_BC sont toujours calculées. Elles
  valent exactement 0 (le test `test_main_mode_hard_annule_les_pertes_ic_et_bc` le vérifie) et leurs gradients
  aussi. Elles servent de contrôle dans le journal, pour un coût faible : un simple passage avant sur 9 000
  points, contre trois passes d'autograd sur 20 000 pour le résidu.
- **Coût mesuré** : 0,61 s par itération Adam contre 0,36 s en soft (+ 67 %, § 9). Ce n'est pas L_IC ni L_BC :
  ce sont les dérivées secondes, qui traversent maintenant aussi θ₀_ε (racine carrée, tanh) dans le graphe.
- **Piège** : la distance euclidienne passe par une racine carrée, dont la dérivée est infinie en d = 0.
  Le gradient de θ₀_ε au centre exact de l'objet serait NaN. Un point tiré au hasard ne tombe pas exactement
  sur (0,5 ; 0,5) en float32 (probabilité ≈ 2⁻⁴⁸), et l'évaluation sur la grille (qui contient ce point) se fait
  sous `no_grad`. Il ne faut donc pas calculer le résidu sur la grille du DF.

### `build_model` (lignes 186–202)

`if cfg.MODE == "hard": return HardConstraintPINN(cfg)...` : toujours un point d'entrée unique. Comme
`MODE` est dans la config, et la config dans le checkpoint, `load_checkpoint` reconstruit seul la bonne
variante. Les checkpoints du sprint 2, sans champ `MODE`, se rechargent en « soft » (valeur par défaut).

## 5. `src/config.py` : ce qui a été ajouté

| Ligne | Ajout | Rôle |
|---|---|---|
| 78–81 | `MODE: str = "soft"` | variante du réseau : `soft`, `hard`, `param` (sprint 4) |
| 174–175 | garde-fou sur `MODE` | une faute de frappe (« hrad ») lève une erreur au lieu d'entraîner la baseline |

Les constantes L-BFGS (`LBFGS_LR`, `LBFGS_MAX_ITER`, `LBFGS_HISTORY_SIZE`, `LBFGS_LINE_SEARCH`) existaient
depuis le sprint 0 ; elles sont maintenant lues.

## 6. Pourquoi `MODE` est dans la config et pas seulement en ligne de commande

- `scripts/ablation.py` (B) prévoit une `Config` par variante, obtenue par `replace(CFG, ...)` :
  `replace(CFG, MODE="hard")` suffit.
- Le checkpoint sauvegarde la config : l'évaluation sait quelle variante reconstruire, sans clé à part.

## 7. Les tests, et ce que chacun attraperait

| Test | Régression détectée |
|---|---|
| `test_hard_constraints_imposent_l_ic_exactement` (critère `AGENTS.md` § 8) | facteur τ oublié, mauvais θ₀_ε (autre objet, autre ε) |
| `test_hard_constraints_imposent_la_bc_exactement` (critère § 8) | facteur x(1−x)·y(1−y) faux (ex. x(1−y)) |
| `test_hard_constraints_laissent_le_reseau_agir_a_l_interieur` | réseau débranché (θ̂ = θ₀_ε partout) |
| `test_build_model_choisit_la_variante_selon_le_mode` | `MODE` ignoré, autre taille de réseau pour N |
| `test_mode_par_defaut_soft_et_mode_inconnu_refuse` | défaut changé (vieux checkpoints mal rechargés), garde-fou retiré |
| `test_lbfgs_fait_baisser_la_perte_apres_adam` | `optimizer.step(closure)` oublié, closure qui ne recalcule pas la perte, historique mal rempli |
| `test_main_enchaine_adam_puis_lbfgs` | L-BFGS non appelé, `--lbfgs-iters` ignoré |
| `test_main_mode_hard_annule_les_pertes_ic_et_bc` | `--mode` ignoré, mauvaise variante rechargée, L-BFGS lancé malgré `--lbfgs-iters 0` |
| `test_resume_poursuit_un_checkpoint_adam_avec_lbfgs` | historique Adam perdu, temps non cumulé, L-BFGS reparti de poids aléatoires |
| `test_resume_refuse_un_checkpoint_deja_passe_par_lbfgs` | garde-fou retiré : historiques mélangés |
| `test_journal_lisible_quand_la_sortie_est_redirigee_sous_windows` | un θ, τ ou ≤ dans un `print` ou une aide : plantage dès qu'on écrit `> log.txt` sous Windows |

**Test existant modifié (à signaler, `AGENTS.md` § 1 règle 7)** : `test_main_ecrit_un_checkpoint_rechargeable`
(sprint 2) appelait `main(["--adam-iters", "2", ...])`. Avec le nouveau défaut (Adam **puis** 3 000 itérations
L-BFGS), il tournait des heures. On lui a ajouté `--lbfgs-iters 0` : il vérifie toujours la même chose
(`--adam-iters` appliqué, nom du fichier), et le changement de comportement par défaut est voulu (AGENTS § 6).

**Bug trouvé et corrigé** : sous Windows, quand la sortie est redirigée vers un fichier ou un pipe, Python
l'encode en cp1252, qui ne contient ni θ, ni τ, ni ≤. Le premier `print` de l'entraînement plantait. Les
messages affichés n'utilisent plus que des caractères cp1252 ; le dernier test du tableau lance la ligne de
commande avec `PYTHONIOENCODING=cp1252` pour l'empêcher de revenir.

## 8. Décisions prises par A, à valider par B (reportées dans `AGENTS.md` § 10)

| Décision | Alternative écartée | Pourquoi |
|---|---|---|
| `MODE` dans `Config` | option de ligne de commande seule | ablation par `replace(CFG, ...)`, checkpoint auto-descriptif |
| L_IC et L_BC toujours calculées en mode hard | les sauter | aucune branche dans `physics.py` ni `train_adam` ; elles valent 0 et servent de contrôle (un passage avant, coût faible) |
| `--resume` : L-BFGS à la suite d'un checkpoint Adam | refaire Adam à chaque variante | 2 h économisées par variante ; points identiques par construction (même graine, même ordre) |
| Défaut de `main` : Adam **puis** L-BFGS | Adam seul par défaut | c'est la méthode du sujet (AGENTS § 6) ; `--lbfgs-iters 0` redonne la baseline |
| Historique L-BFGS : une ligne par évaluation | une ligne par itération | la closure est le seul endroit où l'on voit la perte ; le nombre d'évaluations dit aussi ce qu'a coûté la recherche linéaire |

## 9. Mesures faites

**Aucun entraînement complet n'a été lancé sur le portable** : ils se feront sur skinner (§ 10). Les chiffres
ci-dessous viennent d'un essai **court et jetable** (script hors dépôt), qui sert à orienter les choix, pas à
remplir le tableau d'ablation.

Protocole : 2 000 itérations Adam (lr 10⁻³ constant), un quart des points (5 000 résidu, 1 250 IC, 1 000 BC),
graine 0, même MLP 3 → [64]×4 → 1. Erreur L2 relative sur θ contre `results/fd_reference.npz`. Le CPU était
partagé avec les tests : les durées ne sont pas des mesures de performance.

| Variante | L_res finale | L2 rel. globale | Erreur max | L2 rel. à τ = 0 / 0,02 / 0,1 / 0,2 / 0,5 / 1 |
|---|---|---|---|---|
| soft | 8,0·10⁻³ (L = 4,5·10⁻²) | 0,555 | 22 °C | 0,52 / 0,48 / 0,59 / 0,62 / 0,60 / 0,88 |
| hard (formule verrouillée) | 1,34·10³ | 12,7 | 136 °C | 0 / 0,84 / 3,1 / 6,4 / 22 / 100 |
| hard, bulle normalisée (×16) | 2,27·10² | 22,1 | 516 °C | 0 / 0,69 / 3,7 / 10 / 46 / 156 |

**Diagnostic** (dérivation complète dans `docs/physics.md` § 11.1). Le résidu de θ̂ contient
−t*_max·Δθ₀_ε. Pour le disque R = 0,1 et ε = 0,01, ce terme atteint 421 dans la bande |d − R| ≤ 3ε (RMS 213),
qui couvre 3,8 % de la pièce : L_res ≈ 0,038 × 213² ≈ 1,7·10³ au départ, ce qu'on observe (1,9·10³). Pour
l'annuler, N doit reproduire à tout instant l'arête raide de θ₀_ε, avec une amplitude en 1/τ près de τ = 0.
L'essai court montre que le réseau n'y arrive pas : il est exact à τ = 0, par construction, mais faux ensuite.
Normaliser la bulle (×16) fait baisser L_res plus vite, mais l'erreur empire : un résidu plus petit ne garantit
pas une solution plus juste, tant que le réseau n'a pas trouvé la bonne solution.

**Coût d'une itération Adam** (portable, CPU au repos, 4 threads, 29 000 points, moyenne sur 10 itérations) :

| Mode | s / itération | 20 000 itérations |
|---|---|---|
| soft | 0,363 | ≈ 2 h |
| hard | 0,608 | ≈ 3 h 20 |
| param (sprint 4) | 0,500 | ≈ 2 h 50 |

Le surcoût du mode hard vient des dérivées secondes, qui traversent θ₀_ε dans le graphe. Le tirage des points du
mode param, refait à chaque pas, coûte 6,5 ms, soit environ 1 % d'une itération.

**Ce qu'on ne sait pas encore** : si 20 000 itérations Adam puis L-BFGS suffisent à faire décoller le mode hard.
Le run complet sur skinner le dira ; c'est de toute façon une ligne du tableau d'ablation, et un bon sujet d'oral
(« les hard constraints ne sont pas gratuites quand l'IC est raide »).

**Pistes, à décider avec B (aucune n'est codée)** :

1. **Hard BC seules, IC soft** : θ̂ = 16·x(1−x)·y(1−y)·N. Le résidu ne voit plus Δθ₀_ε ; on garde L_IC.
2. **ε plus grand pour toutes les variantes** (0,02, dans la plage prévue) : Δθ₀_ε est divisé par 4. Il faut
   alors régénérer `fd_reference.npz` avec le même ε (moins d'une seconde) et réentraîner la baseline.
3. ~~Normaliser la bulle (×16)~~ : testé ci-dessus, l'erreur empire ; écarté.

## 10. Passage de relais

**Pour B (ablation, évaluation)** :

```python
from dataclasses import replace
from src.config import CFG
hard = replace(CFG, MODE="hard")   # une variante = une Config
```

- `load_checkpoint` reconstruit seul `MLP` ou `HardConstraintPINN` (le mode est dans la config).
  `scripts/evaluate.py` fonctionne tel quel avec un checkpoint hard : l'entrée reste (N, 3).
- **Courbes de pertes** : L-BFGS commence à la ligne `cfg.ADAM_ITERS` de `ckpt["history"]` ; après, une ligne
  = une évaluation de la perte. Une ligne verticale à cet endroit rendra la figure lisible.
- **Temps** : `ckpt["train_time_s"]` = Adam + L-BFGS ; le détail est dans la dernière ligne du journal.
- **RAD** : `train_adam` contient maintenant un rééchantillonnage pour le mode « param » (sprint 4,
  `it > 0` au début de la boucle). Le RAD pourra se brancher au même endroit.

**Pour skinner** (entraînements de A, à lancer quand B aura fini ses sprints) :

```bash
export OMP_NUM_THREADS=4   # à ajuster au nombre de cœurs ; sans effet sur GPU
mkdir -p logs
python -m src.train --resume checkpoints/baseline_soft.pt --name soft_adam_lbfgs > logs/soft_adam_lbfgs.txt 2>&1
python -m src.train --mode hard --name hard_adam_lbfgs > logs/hard_adam_lbfgs.txt 2>&1
```

- `checkpoints/baseline_soft.pt` n'est pas dans Git : le copier sur skinner (`scp`), sinon relancer la
  baseline avec `--lbfgs-iters 0 --name baseline_soft`.
- Sur une machine avec GPU, `config.DEVICE` passe tout seul en `cuda`.
- Ordre de grandeur sur le portable (4 threads) : 2 h (soft) et 3 h 20 (hard) pour 20 000 itérations Adam
  (§ 9) ; L-BFGS fait au plus ≈ 3 750 évaluations, soit 20 à 40 min de plus.

## 11. Questions d'examinateur, doigt sur la ligne

- **Pourquoi passer une closure à L-BFGS ?** La recherche linéaire essaie plusieurs pas à chaque itération et
  doit recalculer la perte et le gradient pour chacun. La closure est la fonction qu'elle rappelle.
- **Pourquoi `lr=1` pour L-BFGS ?** Avec la recherche de Wolfe, `lr` n'est que le premier pas essayé ; c'est la
  recherche qui fixe la longueur finale. 1 est le pas naturel d'une méthode de Newton.
- **Pourquoi ne pas rééchantillonner pendant L-BFGS ?** L-BFGS compare des pertes et des gradients d'une
  itération à l'autre pour estimer la courbure. Si les points changent, ce n'est plus la même fonction : la
  courbure estimée est fausse et la recherche linéaire échoue.
- **Que veut dire `history_size=50` ?** On garde les 50 derniers couples (pas, variation du gradient) pour
  approcher l'inverse de la hessienne, sans jamais la stocker (13 k paramètres → 13 k² ≈ 1,6·10⁸ coefficients).
- **Pourquoi Adam d'abord ?** Loin du minimum, la courbure estimée par L-BFGS est peu fiable et il peut
  s'arrêter dans un mauvais bassin ; Adam, plus robuste, l'amène dans une bonne région.
- **Que garantissent les hard constraints ?** À τ = 0, le facteur τ annule le réseau : θ̂ = θ₀_ε. Sur un mur,
  x(1−x)·y(1−y) = 0 : θ̂ = θ₀_ε(mur) = 0. Les deux sont exacts pour **n'importe quels** poids.
- **Alors pourquoi le mode hard est-il moins bon dans l'essai ?** Parce que θ₀_ε est dans θ̂, son laplacien
  (jusqu'à ≈ 4 200, soit 421 une fois multiplié par t*_max) entre dans le résidu. Le réseau doit le compenser
  exactement, sur une bande de largeur 2ε : c'est beaucoup plus dur que d'approcher θ₀_ε en valeur.
- **Comment `--resume` retrouve-t-il les mêmes points ?** Même config, même graine, même ordre d'appel du
  générateur aléatoire : `sample_points` produit la même suite de nombres qu'au début de la phase Adam.
- **Pourquoi `torch.zeros(0, 4)` ?** Pour que `torch.cat([adam_history, lbfgs_history])` marche même sans
  L-BFGS : on concatène un tableau vide de la bonne largeur, sans cas particulier.
