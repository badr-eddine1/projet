# 🔒 Système Distribué d'Apprentissage Fédéré (FedAvg)

> Architecture Client-Serveur · Privacy by design · Python + Flask + NumPy

---

## 📁 Structure du projet

```
federated_learning/
├── server/
│   └── server.py          # Serveur Flask d'agrégation FedAvg
├── client/
│   └── client.py          # Client FL (train local + communication)
├── model/
│   └── model.py           # MLP NumPy pur (784→128→64→10)
├── data/
│   └── data_loader.py     # MNIST + partitions IID / Non-IID
├── utils/
│   ├── serialization.py   # Sérialisation poids (NumPy ↔ JSON/Base64)
│   └── logger.py          # Logger coloré
├── main.py                # Script de simulation principal
└── requirements.txt
```

---

## 🚀 Installation & Lancement

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Lancer une simulation (5 clients, 10 rounds, mode IID)
python main.py

# 3. Options avancées
python main.py --clients 10 --rounds 20 --epochs 5 --mode non_iid --dropout 0.2
```

### Paramètres CLI

| Argument     | Défaut   | Description                              |
|--------------|----------|------------------------------------------|
| `--clients`  | 5        | Nombre de clients FL                     |
| `--rounds`   | 10       | Nombre de rounds fédérés                 |
| `--epochs`   | 3        | Epochs d'entraînement local par round    |
| `--mode`     | `iid`    | `iid` ou `non_iid` (partition données)   |
| `--dropout`  | 0.0      | Probabilité de dropout client (0–1)      |
| `--lr`       | 0.01     | Learning rate                            |

---

## 🔌 API REST

| Méthode | Endpoint           | Description                            |
|---------|--------------------|----------------------------------------|
| POST    | `/send_weights`    | Client envoie ses poids locaux         |
| GET     | `/get_global_model`| Client récupère le modèle global       |
| GET     | `/status`          | État du round courant + historique     |
| POST    | `/configure`       | Configurer nombre de clients & timeout |

### Exemple `/send_weights`
```json
{
  "client_id": "client_1",
  "n_samples": 1200,
  "weights": { "W0": "<base64>", "b0": "<base64>", ... }
}
```

---

## ⚙️ Algorithme FedAvg

```
Initialisation : w_global ← init()

Pour chaque round r = 1..R :
  Pour chaque client i ∈ S_r (clients sélectionnés) :
    w_i ← train_local(w_global, D_i, epochs=E)
    Envoyer w_i au serveur

  w_global ← Σ (n_i / N) * w_i    ← Moyenne pondérée
```

Pondération selon taille du dataset local : les clients avec plus de données ont plus d'influence sur le modèle global.

---

## 🧠 Modèle

- **Architecture** : MLP 3 couches — `Input(784) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(10, Softmax)`
- **Dataset** : MNIST (60 000 train, 10 000 test), téléchargé automatiquement
- **Implémentation** : NumPy pur (pas de TensorFlow/PyTorch requis)

---

## 🔥 Gestion des pannes

| Scénario              | Mécanisme                                               |
|-----------------------|---------------------------------------------------------|
| Perte réseau          | Retry automatique (3 tentatives, délai exponentiel)     |
| Client dropout        | Timeout serveur → agrégation partielle des clients actifs |
| Double envoi          | Déduplication par `client_id` dans le round courant    |
| Données déséquilibrées| Pondération FedAvg par `n_samples`                     |

---

## 📊 KPIs & Métriques

- **Accuracy globale** : évaluée sur le jeu de test centralisé
- **Convergence** : nombre de rounds pour atteindre la précision cible
- **Robustesse réseau** : taux de succès des envois
- **Comparaison FL vs centralisé** : écart de précision (objectif < 5%)

---

## 🔐 Sécurité & Confidentialité

- ✅ Aucune donnée brute ne quitte le client
- ✅ Seuls les **poids du modèle** transitent sur le réseau
- 🔜 Extension : chiffrement homomorphe des poids
- 🔜 Extension : confidentialité différentielle (bruit de Laplace sur les gradients)
- 🔜 Extension : authentification client par token JWT

---

## 🗺️ Roadmap

- [ ] Dashboard temps réel (accuracy, participation clients)
- [ ] Chiffrement SSL + poids homomorphes
- [ ] Déploiement Docker & Kubernetes
- [ ] Support FedProx, SCAFFOLD
- [ ] Interface client graphique

---

*Document technique – Système Distribué d'Apprentissage Fédéré · Privacy-first · Avril 2026*
