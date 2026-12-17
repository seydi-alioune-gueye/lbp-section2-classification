# Section 2 : classification binaire de places de parking

## Consigne

Décider si un emplacement est **libre (0)** ou **occupé (1)** : générer
`training.txt` et `test.txt` (200 lignes chacun, 256 valeurs LBP puis le
label), classer chaque image test d'après sa plus proche voisine avec la
distance SAD, et afficher le pourcentage de reconnaissance.

![Exemples de places libres et occupées](images/exemples.png)

Images : [CNRPark](http://cnrpark.it/) (CNR-ISTI), licence ODbL v1.0.

## Méthode

1. 100 images libres et 100 occupées forment le training ; 200 autres images,
   dans les mêmes proportions, forment le test.
2. Les images de chaque classe sont mélangées avec une graine fixe (42) avant
   la sélection : le tirage est reproductible et mêle les deux caméras.
3. Chaque image test est comparée aux 200 images du training :
   `SAD(a, b) = somme des |a_i - b_i|`.
4. Elle prend le label de l'image la plus proche.

## Lancer

```text
LBP.exe [dossier_des_images]    (par défaut : C:/CNRPark)
```

Les images sont cherchées dans les sous-dossiers `free` et `busy`.

## Résultats

| | Prédit libre | Prédit occupé |
|---|---|---|
| **Réellement libre** | 90 | 10 |
| **Réellement occupé** | 13 | 87 |

| Reconnaissance | Précision | Rappel |
|---|---|---|
| 88,5 % | 89,7 % | 87 % |

La classe « occupé » est la classe positive pour la précision et le rappel.

![Matrice de confusion](images/matrice_confusion.png)

Sortie du programme :

![Sortie console](images/capture_console.png)

## Limite

Training et test proviennent des mêmes caméras. Le score serait sans doute
plus faible sur un autre parking.

## Environnement

- Windows 11, Visual Studio Community 2026 (C++), OpenCV 4.14.0
- Intel Core Ultra 7 256V, 16 Go de RAM

## Compiler un programme

1. Créer un projet « Application console » C++ et remplacer son code par le
   `main.cpp` de la section voulue.
2. Dans les propriétés du projet (plateforme x64), en supposant OpenCV extrait dans `C:\opencv` :

| Réglage | Valeur |
|---|---|
| C/C++ → Général → Autres répertoires Include | `C:\opencv\build\include` |
| Éditeur de liens → Général → Répertoires de bibliothèques | `C:\opencv\build\x64\vc16\lib` |
| Éditeur de liens → Entrée → Dépendances (Debug) | `opencv_world4140d.lib` |
| Éditeur de liens → Entrée → Dépendances (Release) | `opencv_world4140.lib` |
| Débogage → Environnement | `PATH=C:\opencv\build\x64\vc16\bin;%PATH%` |

3. Lancer avec `Ctrl+F5`.

## Données

Le jeu complet n'est pas inclus : télécharger [CNRPark-Patches-150x150](http://cnrpark.it/dataset/CNRPark-Patches-150x150.zip) et l'extraire dans `C:\CNRPark`.

## Autres sections

- [lbp-section1-descripteur](https://github.com/seydi-alioune-gueye/lbp-section1-descripteur)
- [lbp-section3-metriques](https://github.com/seydi-alioune-gueye/lbp-section3-metriques)
- [Section 4](https://github.com/seydi-alioune-gueye/lbp-section4-multiechelle)
- [Section 5](https://github.com/seydi-alioune-gueye/lbp-section5-augmentation)
- [Section 6](https://github.com/seydi-alioune-gueye/lbp-section6-multivues)
- [Deep learning (Keras)](https://github.com/seydi-alioune-gueye/lbp-section8-deeplearning)
