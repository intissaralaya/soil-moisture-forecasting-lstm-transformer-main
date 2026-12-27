CONTRIBUTION : MODELE HYBRIDE LSTM-TRANSFORMER

Fichiers
--------
models_hybrid.py
    Architecture du modèle et prétraitement des données.

train_hybrid.py
    Optimisation Optuna, entraînement, validation, test final et sauvegarde.

evaluate_hybrid.py
    Chargement du meilleur checkpoint, évaluation et génération du graphique.

Installation
------------
pip install torch numpy pandas scikit-learn matplotlib optuna

Organisation attendue
---------------------
projet/
  data/
    intervals/
      NOM_INTERVALLE.csv
  models_hybrid.py
  train_hybrid.py
  evaluate_hybrid.py

Le CSV doit contenir les colonnes :
  precipitacion
  temperatura
  humedad_ambiente
  soil_moisture

Lancement (exemples)
--------------------
python train_hybrid.py --interval NOM_INTERVALLE --horizon 8 --hours 2
python train_hybrid.py --interval NOM_INTERVALLE --horizon 24 --hours 2
python train_hybrid.py --interval NOM_INTERVALLE --horizon 1 --hours 2

Pour limiter le nombre d'essais :
python train_hybrid.py --interval NOM_INTERVALLE --horizon 8 --trials 20

Evaluation
----------
python evaluate_hybrid.py --checkpoint experiment_hybrid/models/best_hybrid_model.pt

IMPORTANT
---------
- Le code original models.py n'est pas modifié.
- Les résultats de ce modèle hybride sont à mesurer : aucune performance
  n'est garantie avant l'entraînement.
- Les scalers sont ajustés sur les données d'entraînement, puis réutilisés.
- Optuna optimise sur la validation. Le test final n'est pas utilisé
  pour sélectionner les hyperparamètres.
- Le script actuel évalue le même intervalle CSV que celui utilisé pour
  l'entraînement, sur sa partie chronologique finale.
- Pour une comparaison scientifique équitable avec les modèles LSTM et
  Transformer seuls, utilisez le même intervalle, les mêmes découpages,
  les mêmes horizons et les mêmes métriques.
