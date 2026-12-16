# Modèles BINA Footprint

Les poids ne sont pas dans le dépôt git (3,3 Go). Ils sont livrés à part par le CRTS
(disque, clé USB, rsync ou lien de téléchargement), puis installés avec :

```bash
./scripts/fetch_models.sh <source>
```

| Fichier | Modèle | Taille |
|---|---|---|
| `yolo/bina_detect_yolo11_ft.pt` | BINA-Detect — YOLO11-seg fine-tuné (bâtiments) | 56 Mo |
| `sam3/bina_seg_sam3_ft.pt` | BINA-Seg — SAM 3 fine-tuné, poids complets (base + fine-tuning fusionnés) | 3,2 Go |
| `SHA256SUMS` | Sommes de contrôle, vérifiées par `fetch_models.sh` | |

Côté CRTS, le dossier est produit par `scripts/build_model_bundle.py`.

BINA-Seg est dérivé de SAM 3 (Meta) : son utilisation est soumise à la licence SAM 3
(« SAM License ») — voir `docs/LICENCES.md`.
