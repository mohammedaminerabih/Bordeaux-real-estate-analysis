# Reanalyse du projet — octobre 2026

## Résumé

Le pipeline a été corrigé puis relancé sur le même fichier source DVF qu’auparavant. Il produit toujours **3 923 mutations** après nettoyage. Les changements les plus importants portent sur la définition temporelle des variables et l’encodage des codes postaux; les anciennes métriques ne décrivaient donc plus exactement les scripts actuels.

La meilleure des trois méthodes testées est la forêt aléatoire. Sur le jeu test aléatoire, elle obtient un MAE de **846,80 €/m²** et un R² de **0,2126**. Son MAE est environ 16,5 % plus faible que celui de la référence médiane (1 013,60 €/m²), mais le R² reste modeste : le modèle ne capte qu’une partie de la variabilité des prix. Ce résultat est encourageant pour un projet d’apprentissage et de portfolio, pas assez solide pour présenter le modèle comme un estimateur immobilier fiable.

## Corrections appliquées

1. **Retrait de la date de vente des variables prédictives.** `date_mutation` est la date de l’acte DVF, connue après la transaction, et non la date de mise en ligne d’une annonce. Les variables calendrier dérivées de cette date ont donc été retirées du baseline, du Random Forest et du Gradient Boosting. La date brute est aussi exclue de la matrice d’entraînement. Cela rend l’expérience cohérente avec le scénario annoncé : estimer à partir d’informations disponibles au moment d’une annonce.
2. **Conservation de la surface bâtie.** `surface_reelle_bati` reste une entrée légitime si elle est disponible dans l’annonce et si sa définition correspond bien à celle attendue. Ce n’est pas une fuite de cible : le prix final et ses transformations ne sont pas transmis aux modèles. Il faudra cependant valider cette hypothèse de disponibilité dans une vraie application.
3. **Correction des tranches postales.** Les anciens intervalles mal alignés pouvaient classer incorrectement des codes limites. Le nouvel utilitaire `src/feature_utils.py` associe chaque code aux tranches exactes de 100 numéros (33000–33099, …, 33900–33999) et ajoute un indicateur explicite pour les codes manquants ou hors plage.
4. **Encodage postal sans ordre artificiel.** Les zones sont représentées par des indicateurs one-hot, avec une zone de référence, au lieu d’un entier qui ferait croire que l’écart entre deux zones est quantitatif. Le pipeline possède désormais 38 variables pour l’entraînement complet; les valeurs d’encodage apprises sur l’entraînement sont réutilisées pour le test.
5. **Tests de régression.** Trois tests vérifient les frontières de codes postaux, la stabilité des colonnes one-hot et l’absence de variables de date/prix dans les variables d’un petit exemple modélisé.

Le changement net est passé de 33 à 38 caractéristiques dans les anciens résultats : les variables calendaires de vente ne sont plus utilisées et la variable postale ordinale a été remplacée par des indicateurs de zone. Les scores précédents ne doivent pas être comparés comme si seule une correction de présentation avait eu lieu. De petites différences supplémentaires peuvent venir du réentraînement et des sorties arrondies.

## Résultats recalculés

Le jeu nettoyé comporte 3 923 mutations. Le partage commun est de 3 138 observations d’entraînement et 785 de test (`random_state=42`).

| Modèle | MAE test (€/m²) | RMSE test (€/m²) | R² test | Lecture |
|---|---:|---:|---:|---|
| Référence médiane | 1 013,60 | 1 358,95 | -0,0060 | Prédit la médiane de l’entraînement pour chaque vente; utile comme repère simple. |
| Régression linéaire | 881,13 | 1 218,05 | 0,1918 | Fait mieux que le repère, mais reste limitée pour les relations non linéaires. |
| Forêt aléatoire | **846,80** | **1 202,21** | **0,2126** | Meilleur résultat sur ce partage, avec une amélioration modeste du R². |
| Gradient Boosting | 867,33 | 1 223,82 | 0,1841 | Meilleur score d’entraînement, mais pas sur test : signe d’un ajustement plus fort à l’entraînement. |

La validation à cinq plis du Random Forest donne MAE = **888,49 ± 27,82 €/m²**, RMSE = **1 250,37 ± 43,79 €/m²**, R² = **0,25 ± 0,04**. La référence médiane donne MAE = 1 067,14 ± 38,42 €/m² et R² = -0,01 ± 0,01. La dispersion entre plis est modérée dans cet échantillon. Les plis restent toutefois des sous-ensembles aléatoires de la même ville et de la même année : cette validation ne mesure ni la généralisation temporelle, ni la généralisation géographique.

Le R² négatif de la référence médiane n’est pas un bug : sur ce jeu test, prédire la médiane d’entraînement est légèrement moins bon que prédire la moyenne réelle du jeu test, qui sert de référence mathématique au R². Les modèles entraînés dépassent ce repère, mais le R² autour de 0,19–0,21 montre que beaucoup de variation reste inexpliquée.

Les dix premières importances du Random Forest sont dominées par la surface (0,104), les coordonnées (longitude 0,094; latitude 0,092), la distance au centre (0,092) et plusieurs interactions géographiques. Ce sont des importances relatives du modèle, pas des effets causaux; les variables de localisation sont corrélées entre elles.

## Ce que mesure exactement la cible — limite à garder visible

La cible est `valeur_fonciere / somme des surfaces bâties Maison/Appartement` par `id_mutation`. Une ligne du jeu final représente donc une mutation, pas forcément un logement individuel. Le montant DVF peut inclure une dépendance ou un autre élément alors que seule la surface résidentielle entre au dénominateur. Un audit antérieur avait repéré une ligne DVF non résidentielle associée à 2 235 des 3 923 mutations finales. La cible est ainsi le montant total de la vente rapporté à la surface résidentielle sélectionnée, et non une attribution du prix à chaque logement. Cela limite la comparaison directe avec le prix au mètre carré d’une annonce individuelle.

L’audit de l’instantané source a également trouvé, pour les lignes Maison/Appartement retenues, aucun identifiant de mutation, code postal, commune, date, prix ou surface résidentielle manquant, et aucune mutation avec plusieurs codes postaux ou communes. Ce constat décrit uniquement ce fichier source précis.

## Commandes de reproduction (PowerShell)

À exécuter depuis le dossier du projet, après installation des dépendances. Pour reproduire les chiffres, il faut le même CSV source que celui décrit dans `source_snapshot.md`.

```powershell
python -m unittest discover -s tests -v
python src/preprocessing.py
python src/data_cleaning.py
```

Pour relancer l’analyse exploratoire, ouvrir le notebook et exécuter ses cellules dans l’ordre :

```powershell
jupyter notebook notebooks/01_eda.ipynb
```

Puis relancer les trois modèles, la validation et l’analyse des résidus :

```powershell
python src/train_baseline.py
python src/model_rf.py
python src/model_gb.py
python src/model_validation.py
python src/error_analysis.py
```

`python src/feature_engineering.py` est facultatif : il exporte des variables exploratoires calculées sur l’ensemble des données et **ne doit pas servir à mesurer les performances**. Les scripts de modèles recalculent les encodages depuis l’entraînement seulement.

## Suite conseillée pour renforcer le projet CV

1. Ajouter une séparation temporelle (entraîner sur des années antérieures, tester sur une année ultérieure) et une séparation spatiale par quartier/code postal.
2. Clarifier le produit visé : valeur totale d’une mutation ou prix d’un logement individuel. Pour le second, constituer une cible au niveau du logement avec une attribution défendable.
3. Évaluer MAE/RMSE par zone et type de bien, inspecter les grosses erreurs et fournir une baseline plus informative si possible.
4. Documenter les versions Python/dépendances et les étapes d’exécution dans un environnement propre avant publication.
5. Sur le CV, décrire honnêtement le projet et ses résultats : Random Forest, validation croisée, MAE autour de 0,89 k€/m² sur plis aléatoires. Préciser qu’il s’agit de transactions DVF de Bordeaux 2024, pas d’une validation sur annonces futures.
