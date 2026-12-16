# Licences des composants

| Composant | Utilisation dans BINA Footprint | Licence |
|---|---|---|
| Code BINA Footprint | application, pipeline, carte | CRTS — usage soumis à l'accord CRTS / organisme évaluateur |
| SAM 3 (Meta) | base de BINA-Seg (poids fine-tunés `models/sam3/`) et paquet `sam3` | SAM License — redistribution autorisée avec une copie de la licence (`docs/SAM_LICENSE.txt`) |
| Ultralytics YOLO11 | base de BINA-Detect (`models/yolo/`) et paquet `ultralytics` | AGPL-3.0 (ou licence Enterprise Ultralytics) |
| Streamlit, deck.gl, MapLibre, GDAL/rasterio, GeoPandas… | interface, carte, SIG | licences libres permissives (Apache-2.0, MIT, BSD) |

Points d'attention :

* **SAM 3** : toute personne qui utilise ou redistribue BINA-Seg accepte la SAM License
  (fournie dans `docs/SAM_LICENSE.txt` et dans le dossier des modèles).
* **Ultralytics (AGPL-3.0)** : un usage interne pour évaluation ne pose pas de difficulté.
  Une mise à disposition du service à des tiers (réseau) ou une diffusion du logiciel
  impose de publier le code source sous AGPL-3.0, sauf licence Enterprise Ultralytics.
* Les fonds de carte web (CARTO, Esri, OpenStreetMap) sont soumis aux conditions de
  leurs fournisseurs ; l'orthophoto affichée dans la carte est servie localement.
