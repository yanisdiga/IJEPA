SCRIPTS DE FIGURES CORRIGÉS — IJEPA CIFAR-10

Basés sur la structure actuellement publiée du dépôt yanisdiga/IJEPA.
Les scripts ne modifient aucun fichier du dépôt et n'importent PAS PyTorch.

1) Copier le dossier "rapport_figures" à la racine du dépôt.
2) Installer les dépendances graphiques :
   python -m pip install matplotlib pandas numpy pyyaml
   (PyYAML n'est pas nécessaire aux scripts livrés actuellement.)
3) Depuis la racine du dépôt, exécuter :
   python rapport_figures/00_architecture_ijepa.py
   python rapport_figures/01_dynamique_pretraining.py
   python rapport_figures/02_masquage_observe.py
   python rapport_figures/03_comparaison_performances.py
   python rapport_figures/04_f1_par_classe.py
   python rapport_figures/05_matrices_confusion.py
   python rapport_figures/06_diagnostics_latents.py

Les PNG sont créés dans rapport_figures_sorties/.

Chemins de données utilisés :
- logs/ablations_masking/summary.csv
- logs/ablations_masking/<run>/*r0*.csv (courbes et masques réellement observés)
- logs/ablations_masking/evaluation/<run>_ep50_metrics.json
- logs/cifar10_supervised/test_metrics.json
- logs/comparaison_cifar10.csv (facultatif)

IMPORTANT :
- Si les journaux CSV d'entraînement ne sont pas présents, la figure 01 affiche un avertissement au lieu d'inventer une courbe.
- Si les CSV de masques ne sont pas présents, la figure 02 affiche un avertissement au lieu d'inventer des statistiques.
- La figure 02 utilise mask-A = nombre de tokens de contexte et mask-B = nombre de tokens d'un bloc cible, comme le code de src/train_cifar10.py.
- Le schéma d'architecture est conceptuel.
- Les matrices de confusion sont normalisées par ligne (classe réelle).
- Le modèle supervisé est un protocole différent du linear probe I-JEPA : ne pas parler de budget de calcul égal.
- Le dossier de sortie et les scripts sont indépendants du code officiel I-JEPA.
