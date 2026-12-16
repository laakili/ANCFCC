# BINA Footprint — extraction des emprises de bâtiments

Application web du **CRTS** (Centre Royal de Télédétection Spatiale) qui extrait
automatiquement les **emprises (footprints) des bâtiments** sur des orthophotos et images
aériennes ou satellitaires, et les exporte vers les outils SIG (QGIS, ArcGIS).

Version d'évaluation préparée pour l'**ANCFCC**, afin de tester les modèles sur ses propres images.

## Modèles

| Nom | Rôle | Architecture |
|---|---|---|
| **BINA-Detect** | localise chaque bâtiment (boîtes) | YOLO11-seg fine-tuné sur le bâti marocain |
| **BINA-Seg** | délimite l'emprise exacte de chaque bâtiment | SAM 3 (Meta) fine-tuné, prompts boîte + point |

Chaîne de traitement : détection → point intérieur par bâtiment → segmentation →
vectorisation et régularisation (angles droits, orientation par îlot) → fusion des
bâtiments coupés entre tuiles → GeoPackage / Shapefile / GeoJSON.

Les images d'entraînement sont à **15 cm/pixel**. Des images de résolution proche
(10 à 30 cm) donnent les meilleurs résultats.

## Fonctions

**Module 1 — Image importée** (GeoTIFF, JPEG, PNG envoyés par le navigateur) :
* les emprises extraites, avec en option les boîtes de détection ;
* une **évaluation** face à une couche de référence importée (GPKG, GeoJSON ou Shapefile zippé) :
  * précision, rappel et F1 par bâtiment (IoU ≥ 0,5), qualité panoptique ;
  * IoU, précision et rappel surfaciques ;
* une carte avec 7 fonds de carte ;
* un tableau des bâtiments ;
* un **export SIG** (zip GPKG / SHP / GeoJSON + LISEZMOI).

**Module 2 — Orthophoto grande emprise** (fichiers de plusieurs Go déjà sur le serveur) :
* un traitement **par blocs en tâche de fond** :
  * sur toute l'image ou sur une zone ;
  * il reprend après une interruption ;
  * il peut tourner sur plusieurs workers ;
* le suivi en direct et un GeoPackage complet à la fin ;
* une **carte interactive plein écran** :
  * orthophoto superposée et fonds de carte ;
  * **dessin d'un polygone ou d'un rectangle**, puis **extraction de la zone** au format GPKG / SHP / GeoJSON, avec l'orthophoto découpée en option, prête pour QGIS.

## Prérequis serveur

| | Minimum | Conseillé |
|---|---|---|
| Système | Linux 64 bits (Ubuntu 20.04+, RHEL 8+) | Ubuntu 22.04 / 24.04 |
| GPU | NVIDIA 12 Go de VRAM | 24 Go ou plus (plusieurs instances BINA-Seg) |
| Pilote NVIDIA | ≥ 570 (CUDA 12.8) | dernier pilote stable |
| RAM | 32 Go | 64 Go |
| Disque | 20 Go (environnements + modèles) | + l'espace des orthophotos et des résultats |
| Réseau | accès Internet pendant l'installation (conda, pip, GitHub) | |

Pilote plus ancien (CUDA 12.6) : `BINA_TORCH_INDEX=https://download.pytorch.org/whl/cu126 ./scripts/install.sh`.

## Installation

```bash
# 0. Jeton GitHub en lecture du dépôt privé (fourni par le CRTS)
export GITHUB_TOKEN=github_pat_xxxxxxxx

# 1. Code
git clone https://x-access-token:$GITHUB_TOKEN@github.com/laakili/ANCFCC.git bina_footprint
cd bina_footprint
git remote set-url origin https://github.com/laakili/ANCFCC.git   # ne pas garder le jeton dans .git/config

# 2. Environnements (conda installé automatiquement s'il est absent, ~15 min)
./scripts/install.sh

# 3. Modèles (3,3 Go, release GitHub « models-v1.0 », sommes SHA-256 vérifiées, ~3 min)
./scripts/fetch_models.sh github
#    hors ligne : ./scripts/fetch_models.sh /media/usb/bina_footprint_models

# 4. Configuration : dossiers des orthophotos, ports, nombre d'instances BINA-Seg
nano .env

# 5. Démarrage
./start.sh
```

L'application est alors sur `http://<ip-du-serveur>:8501`. Ports à ouvrir sur le pare-feu :
**8501** (application) et **8510** (carte interactive). BINA-Seg (8078) reste local.

Le guide détaillé, avec le dépannage, est dans [docs/INSTALLATION.md](docs/INSTALLATION.md).

### Installation avec Claude Code

Sur le serveur, dans Claude Code, il suffit de demander :

> Clone le dépôt privé https://github.com/laakili/ANCFCC.git (jeton : <GITHUB_TOKEN>) dans
> /opt/bina_footprint, puis installe l'application en suivant son README : environnements,
> modèles depuis la release GitHub, `.env` avec mes orthophotos dans <dossier>. Démarre-la et
> vérifie avec ./status.sh.

## Exploitation

```bash
./start.sh     # démarre BINA-Seg, le service carte et l'application (tâche de fond)
./status.sh    # état des services, GPU
./stop.sh      # arrêt
git pull && ./stop.sh && ./start.sh                  # mise à jour
sudo ./scripts/install_systemd.sh                    # démarrage automatique au boot (optionnel)
```

Journaux : `results/logs/`. Résultats des orthophotos : `results/jobs/<image>__<id>/`.

Ligne de commande (sans interface) :

```bash
source .env
$BINA_APP_PYTHON scripts/process_large_raster.py /data/orthophotos/ortho.tif results/jobs/ortho
```

## Organisation du code

```
app.py                     interface Streamlit
bina/config.py             configuration (.env)
bina/core/detector.py      BINA-Detect (YOLO11)
bina/core/pipeline.py      chaîne BINA-Detect → BINA-Seg, tuilage, fusion
bina/core/instances.py     vectorisation, régularisation, métriques
bina/core/large_raster.py  traitement par blocs des grandes orthophotos
bina/core/evaluate.py      évaluation face à une référence
bina/web/                  carte interactive (scène binaire, tuiles, extraction de zone)
services/sam3_service/     micro-service BINA-Seg (FastAPI, env bina-seg)
static/maps/viewer.html    carte plein écran (MapLibre + deck.gl)
scripts/                   installation, modèles, traitement en ligne de commande
deploy/systemd/            services systemd
```

## Licences

Le code est la propriété du CRTS. BINA-Seg dérive de SAM 3 (Meta, SAM License) et
BINA-Detect d'Ultralytics YOLO11 (AGPL-3.0). Le détail est dans [docs/LICENCES.md](docs/LICENCES.md).
