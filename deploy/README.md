# Déploiement du modèle HAR sur téléphone

Le téléphone ouvre une page web qui lit son accéléromètre et son gyroscope. Le réseau (un CNN 1D) tourne **dans le navigateur** : chaque seconde, la page reconstruit une fenêtre au format UCI HAR (128 instants à 50 Hz) et affiche l'activité prédite parmi les 5 classes. Les mesures ne quittent pas le téléphone.

La page sait aussi enregistrer tes propres données étiquetées. Le script `evaluate_own.py` mesure ensuite la performance du modèle en conditions réelles et la compare au test UCI.

## 1. Lancer en local (Mac + téléphone sur le même réseau)

```sh
cd "Seance 5/deploy"
./make_cert.sh        # une fois, puis à chaque changement de réseau (l'adresse IP change)
python3 server.py
```

Ouvre sur le téléphone l'adresse affichée par le serveur, par exemple `https://10.51.89.23:8443`.

1. Le navigateur prévient que la connexion n'est pas privée : c'est normal, le certificat est auto-signé.
   - iPhone (Safari) : *Afficher les détails* → *visiter ce site web*.
   - Android (Chrome) : *Paramètres avancés* → *Continuer vers le site*.
2. Appuie sur **Démarrer les capteurs** et accepte l'accès au mouvement. La ligne du bas doit afficher une fréquence d'environ 50 à 100 Hz.
3. Appuie sur **Calibrer**. Tu as 5 secondes pour mettre le téléphone à la ceinture ou dans la poche avant, à la verticale, puis reste **debout immobile** 3 secondes.
4. Bouge : la prédiction et l'historique se mettent à jour chaque seconde. Garde l'écran allumé.

Si la page est inaccessible depuis le téléphone :
- vérifie que le téléphone est sur le même Wi-Fi, et pas en 4G/5G ;
- utilise l'adresse affichée au démarrage du serveur : elle change avec le réseau ;
- certains Wi-Fi (université, entreprise, lieux publics) empêchent les appareils de se parler entre eux. Dans ce cas, connecte le Mac au partage de connexion du téléphone, puis relance `./make_cert.sh` et `python3 server.py`.

## 2. Collecter tes données et évaluer le modèle

1. Calibre d'abord, comme ci-dessus.
2. Dans **Collecte de données étiquetées**, choisis l'activité, puis appuie sur **Démarrer l'enregistrement**.
3. L'enregistrement commence 5 s plus tard, signalé par une vibration sur Android. Fais l'activité, ressors le téléphone et appuie sur **Arrêter**. Les 3 dernières secondes sont supprimées automatiquement.
4. Vise environ 2 minutes par activité. Tu peux faire plusieurs enregistrements par activité : tout reste stocké sur le téléphone, même si tu recharges la page.
5. Récupère les données :
   - en local : **Envoyer au Mac**. Le fichier arrive dans `deploy/collecte/` ;
   - sinon : **Télécharger CSV**, puis transfère le fichier sur le Mac (AirDrop, e-mail…).
6. Sur le Mac :
   ```sh
   python3 evaluate_own.py                  # lit collecte/*.csv
   python3 evaluate_own.py ~/Downloads/collecte_*.csv   # ou des fichiers précis
   ```
   Le script affiche l'accuracy, la balanced accuracy et le F1 macro (test UCI, réel, réel lissé sur 3 fenêtres) ainsi que le rappel par classe. Il écrit `resultats/eval_reel.json` et `resultats/confusion_uci_vs_reel.png`.

Le rapport (section 7.5) contient un paragraphe surligné en jaune à remplacer par ces résultats.

## 3. Mettre en ligne (sans Mac ni certificat à accepter)

Le dossier `static/` se suffit à lui-même (`index.html`, `har.js`, `model/weights.json`). N'importe quel hébergement de fichiers statiques en HTTPS convient :

- **GitHub Pages** : crée un dépôt public, dépose-y le contenu de `static/` (ou mets-le dans un dossier `docs/`), puis active *Settings → Pages*. L'adresse a la forme `https://<compte>.github.io/<dépôt>/`.
- **Netlify Drop** (https://app.netlify.com/drop) : glisse-dépose le dossier `static/`.

En ligne, tout fonctionne sauf le bouton **Envoyer au Mac**, qui n'apparaît pas : utilise **Télécharger CSV**.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `train_export.py` | Entraîne le CNN 1D sur `../sujet3/data/uci_har_raw`, exporte `model/` et `static/model/weights.json`. Nécessite PyTorch. |
| `export_web.py` | Convertit `model/` en `static/model/weights.json` pour la page. |
| `model/` | Poids du réseau (BatchNorm intégrée aux convolutions), standardisation, gravité de référence, scores de test. |
| `har_numpy.py` | Inférence en NumPy, rééchantillonnage à 50 Hz, calibration (utilisés par le serveur et l'évaluation). |
| `static/har.js` | Même chose en JavaScript, pour le navigateur. |
| `static/index.html` | La page : capteurs, calibration, prédiction, historique, collecte. |
| `server.py` | Serveur local HTTPS : sert `static/`, reçoit la collecte (`POST /upload` → `collecte/`). |
| `evaluate_own.py` | Évaluation sur tes enregistrements, comparée au test UCI. |
| `make_cert.sh` | Certificat auto-signé dans `cert/` (non versionné). |

## Le modèle déployé

Ce n'est pas le SVM du notebook : ce dernier utilise les 561 caractéristiques précalculées par les auteurs du jeu de données, qu'on ne sait pas reproduire exactement à partir du téléphone. Le modèle déployé est un CNN 1D sur les signaux bruts :

- **6 canaux** : accélération totale (g) et gyroscope (rad/s). Les canaux `body_acc` demandent le filtre de gravité des auteurs et sont donc retirés.
- **Augmentation par rotations aléatoires (±20°)** pendant l'apprentissage.
- **Calibration** : la direction de la gravité, mesurée debout, est alignée sur celle des participants debout du jeu UCI.

Résultats sur le test UCI : **accuracy 0,923, balanced accuracy 0,910**.

Vérifications faites :
- NumPy et PyTorch donnent les mêmes sorties (écart inférieur à 10⁻⁵) ;
- JavaScript et NumPy aussi (écart inférieur à 10⁻⁶) ;
- des fenêtres de test rééchantillonnées à 60 Hz donnent 91,3 % de bonnes réponses, et le même score avec un téléphone tourné de 30° puis calibré.

Pour réentraîner : `python3 train_export.py` (environ 1 minute sur CPU).

## Limites

- Dans le jeu UCI, le téléphone était porté **à la ceinture**. Tenu à la main ou dans un sac, les prédictions sont moins bonnes.
- **Assis et Debout** sont les classes les plus confondues, comme dans le notebook.
- La calibration n'aligne que la verticale.
- Le jeu UCI date de 2012 (Samsung Galaxy S II) : les capteurs actuels sont différents.
- Les fenêtres collectées se recouvrent et viennent d'une seule personne : l'évaluation réelle ne mesure pas la généralisation à d'autres utilisateurs.
