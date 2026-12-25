# F1 ML prediction

Probabilités de victoire et de podium de chaque pilote pour un Grand Prix de Formule 1,
avant ou après les qualifications. Les résultats sont exportés dans un fichier Excel.

## Installation

Python 3.12 ou plus récent.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

```bash
python main.py                              # prochaine course du calendrier
python main.py --grid VER=15 HAM=20         # avec les pénalités de grille connues
python main.py --race 2026 23               # rejoue une course passée, sans utiliser son résultat
python main.py --race 2026 23 --before-quali
```

| Option | Rôle |
|---|---|
| `--years` | Saisons à charger, la dernière étant celle à prédire (par défaut : l'année en cours et les 5 précédentes) |
| `--race ANNÉE MANCHE` | Rejoue une course passée |
| `--before-quali` | Ignore les qualifications |
| `--grid CODE=POS` | Positions de départ connues ; les autres pilotes se décalent |
| `--backtest N` | Nombre de courses récentes utilisées pour l'évaluation (24 par défaut, 0 pour désactiver) |
| `--live-timing` | Ajoute la météo et les vitesses de pointe (compte F1 requis) |
| `--output` | Chemin du fichier Excel |
| `--no-wait` | S'arrête au lieu d'attendre quand la limite horaire de l'API est atteinte |

Le premier lancement télécharge les données (environ une minute) et les met en cache dans
`cache_fastf1/`. L'évaluation prend environ une minute de plus.

Si la saison est terminée et que le calendrier suivant n'est pas publié, le programme exporte les
données et l'évaluation, sans prédiction.

## Données

Résultats, qualifications et calendrier viennent de l'API publique
[Jolpica](https://github.com/jolpica/jolpica-f1), via [FastF1](https://docs.fastf1.dev).

L'option `--live-timing` utilise les données de Formula 1, réservées aux titulaires d'un compte.
Définir `F1_USERNAME` et `F1_PASSWORD` dans l'environnement. Elle demande de nombreux appels, et le
premier chargement peut être long à cause des limites horaires.

## Modèle

1. **Point de départ** : la grille, ou le classement du championnat avant les qualifications.
2. **Correction** : des arbres boostés (XGBoost) ajustent ce point de départ selon la forme du
   pilote et de l'équipe, l'écart de performance de la voiture et le circuit. Ils optimisent
   directement la vraisemblance du podium observé (Plackett-Luce).
3. **Moyenne** : 50 modèles sont entraînés sur des tirages différents des courses passées. La
   fourchette affichée est la dispersion entre ces modèles (5e à 95e centile), pas une marge
   d'erreur sur le résultat de la course.

Les saisons récentes pèsent davantage. Chaque variable n'utilise que des informations connues avant
le départ.

## Évaluation

Chaque course est prédite par un modèle entraîné uniquement sur les précédentes. Les réglages ont
été choisis sur 2023-2025 ; les chiffres ci-dessous portent sur les 23 courses de 2026, sans
`--live-timing`.

| | Modèle | Grille seule | Différence (IC à 95 %) |
|---|---|---|---|
| Log loss du vainqueur (plus bas = mieux) | **1,003** | 1,293 | -0,290 [-0,461 ; -0,131] |
| Brier du podium (plus bas = mieux) | 0,070 | 0,071 | -0,001 [-0,006 ; +0,004] |
| Vainqueur trouvé | 65,2 % | 65,2 % | 0 |
| Podiums trouvés | 60,9 % | 59,4 % | +1,4 pt [-2,9 ; +5,8] |

| Avant qualifications | Modèle | Championnat seul | Différence (IC à 95 %) |
|---|---|---|---|
| Log loss du vainqueur (plus bas = mieux) | **1,681** | 1,907 | -0,226 [-0,344 ; -0,129] |
| Brier du podium (plus bas = mieux) | **0,084** | 0,089 | -0,005 [-0,008 ; -0,002] |
| Vainqueur trouvé | 43,5 % | 39,1 % | +4,3 pts [0 ; +13,0] |
| Podiums trouvés | 52,2 % | 49,3 % | +2,9 pts [0 ; +7,2] |

Le modèle donne de meilleures probabilités de victoire. En revanche, après les qualifications, il ne
désigne pas plus souvent le bon vainqueur que la première place sur la grille.

## Sorties

`f1_data.xlsx` contient les feuilles `results`, `races`, `predictions`, `feature_importance`,
`model_metrics`, `backtest` et `track_record`, selon les options utilisées.

Chaque prédiction d'une course à venir est aussi ajoutée à `predictions_history.csv`. Une fois la
course terminée, elle est notée dans la feuille `track_record`.

## Structure

| Fichier | Rôle |
|---|---|
| `main.py` | Ligne de commande et export |
| `data_loader.py` | Téléchargement et cache |
| `race.py`, `driver_result.py`, `track.py`, `weather.py` | Structures de données |
| `features.py` | Variables du modèle |
| `predictor.py` | Entraînement et prédiction |
| `backtest.py` | Évaluation |
| `archive.py` | Historique et notation des prédictions |

## Limites

- Les essais libres, les prévisions météo et les safety cars ne sont pas pris en compte.
- Les pénalités de grille d'une course à venir doivent être saisies avec `--grid`.
- Les caractéristiques des circuits (`track.py`) sont renseignées à la main.
