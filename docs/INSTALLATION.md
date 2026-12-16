# Guide d'installation et d'exploitation

## 1. Vérifier le serveur

```bash
nvidia-smi                 # GPU visible, pilote ≥ 570 (CUDA 12.8)
df -h                      # ≥ 20 Go libres pour l'installation
git --version
```

Sans pilote récent, installer le pilote NVIDIA de la distribution, ou utiliser CUDA 12.6
(voir le README).

## 2. Récupérer le code

```bash
cd /opt                    # ou tout dossier accessible à l'utilisateur de service
export GITHUB_TOKEN=github_pat_xxxxxxxx     # jeton en lecture du dépôt privé (fourni par le CRTS)
git clone https://x-access-token:$GITHUB_TOKEN@github.com/laakili/ANCFCC.git bina_footprint
cd bina_footprint
git remote set-url origin https://github.com/laakili/ANCFCC.git   # retire le jeton de .git/config
```

Derrière un proxy, l'exporter avant les étapes suivantes :
`export https_proxy=http://proxy:port http_proxy=http://proxy:port`.

## 3. Installer les environnements

```bash
./scripts/install.sh
```

Le script :
1. installe Miniforge dans `~/miniforge3` si conda est absent ;
2. crée l'environnement `bina-app` (Python 3.11, GDAL, Streamlit, Ultralytics) ;
3. crée l'environnement `bina-seg` :
   * Python 3.12 et PyTorch CUDA 12.8 ;
   * le paquet `sam3` de Meta, figé sur la version validée au CRTS ;
4. crée `.env` depuis `.env.example` et y ajoute les chemins Python.

Le script peut être relancé sans risque : il met à jour ce qui existe déjà.

## 4. Installer les modèles

Les poids (3,3 Go) ne sont pas dans git. Ils sont publiés dans la release GitHub
`models-v1.0` du dépôt. Le gros fichier y est découpé en deux morceaux, car GitHub limite les fichiers à 2 Go ;
le script le recolle :

```bash
./scripts/fetch_models.sh github          # utilise $GITHUB_TOKEN (ou le demande)
```

Autres sources possibles : un dossier `bina_footprint_models/` contenant `yolo/`, `sam3/` et `SHA256SUMS`.

```bash
./scripts/fetch_models.sh /media/usb/bina_footprint_models          # disque externe
./scripts/fetch_models.sh crts@serveur-crts:/data/bina_footprint_models   # rsync/ssh
./scripts/fetch_models.sh https://serveur/bina_footprint_models     # HTTP(S)
```

Le script vérifie les sommes SHA-256. Une fois installés, les poids ne demandent aucun
accès Internet : il ne faut ni compte ni jeton Hugging Face.

## 5. Configurer

Fichier `.env` (créé à l'étape 3) :

| Variable | Rôle | Défaut |
|---|---|---|
| `BINA_DATA_DIRS` | dossiers des orthophotos (séparés par `:`), listés dans le module 2 | `./data` |
| `BINA_APP_PORT` | port de l'application web | 8501 |
| `BINA_MAP_API_PORT` | port de la carte interactive (tuiles, extraction) | 8510 |
| `BINA_SAM3_PORT` | port local de BINA-Seg | 8078 |
| `BINA_SAM3_INSTANCES` | instances BINA-Seg (~5 Go de VRAM chacune) ; une par worker | 1 |
| `BINA_CLIENT_NAME` | organisme affiché dans l'en-tête | ANCFCC |
| `BINA_RESULTS_DIR` | dossier des résultats | `./results` |

Pare-feu : ouvrir `BINA_APP_PORT` et `BINA_MAP_API_PORT` vers le réseau des utilisateurs, par exemple :
`sudo ufw allow 8501/tcp && sudo ufw allow 8510/tcp`.

Orthophotos : des aperçus internes (overviews) accélèrent fortement la carte et l'aperçu.
Les ajouter une seule fois avec :
`gdaladdo -r average --config COMPRESS_OVERVIEW DEFLATE ortho.tif 2 4 8 16 32 64 128 256`.

## 6. Démarrer

```bash
./start.sh       # 1 à 3 min : chargement de BINA-Seg sur le GPU
./status.sh
```

Ouvrir `http://<ip-du-serveur>:8501`.

Démarrage automatique au boot (systemd), en remplacement de start.sh :

```bash
./stop.sh
sudo ./scripts/install_systemd.sh
systemctl status bina-app bina-map bina-seg@8078
```

## 7. Tester le modèle sur ses images

* **Une image avec une référence** (module 1) :
  1. importer le GeoTIFF ;
  2. importer en option la couche de bâtiments existante de la même zone (GPKG, GeoJSON ou Shapefile zippé) ;
  3. lancer « Extraire les emprises » ;
  4. lire les scores dans l'onglet « Évaluation ».
* **Une orthophoto complète** (module 2) :
  1. copier l'orthophoto dans un dossier de `BINA_DATA_DIRS` ;
  2. la choisir dans la barre latérale ;
  3. limiter si besoin la zone avec les curseurs ;
  4. lancer « Démarrer » ;
  5. à la fin, télécharger le GeoPackage ou ouvrir la carte pour extraire une zone vers QGIS.

Ordre de grandeur sur un GPU L40S : environ 1 s par bloc de 2048 px sans bâtiment, et
10 à 20 s par bloc urbain dense avec une instance BINA-Seg. Une instance de plus ajoute
un worker en parallèle.

## 8. Mise à jour

```bash
cd bina_footprint
git pull                  # demande le jeton : utilisateur quelconque, mot de passe = $GITHUB_TOKEN
./scripts/install.sh      # seulement si les dépendances ont changé
./stop.sh && ./start.sh
```

## 9. Dépannage

| Symptôme | Cause probable / solution |
|---|---|
| « BINA-Seg injoignable » | voir `results/logs/bina-seg-8078.log` : poids absents (`fetch_models.sh`), VRAM insuffisante (`nvidia-smi`), pilote trop ancien |
| `CUDA error: no kernel image` | PyTorch trop récent pour le GPU ou le pilote : réinstaller avec `BINA_TORCH_INDEX=…/cu126` |
| Carte interactive vide ou extraction impossible | port `BINA_MAP_API_PORT` fermé sur le pare-feu ; `results/logs/bina-map.log` |
| Fonds de carte absents | pas d'accès Internet depuis le poste client (l'orthophoto et les bâtiments restent affichés) |
| Traitement d'orthophoto « interrompu » | redémarrage du serveur : cliquer « Reprendre », les blocs faits sont conservés |
| Résultats médiocres | vérifier la résolution (idéal 15 cm) et que l'image est en RVB 8 bits ; ajuster le seuil de confiance |

Diagnostic complet : `./status.sh`, puis les journaux dans `results/logs/` et `results/jobs/*/job.log`.
