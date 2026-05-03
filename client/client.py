"""
client/client.py
Client d'apprentissage fédéré.

Cycle :
  1. Récupère le modèle global
  2. Entraîne localement (N epochs)
  3. Envoie les poids au serveur
  4. Répète pour chaque round
"""
import time
import requests
import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model.model import MLP
from utils.serialization import weights_to_json, json_to_weights
from utils.logger import get_logger


class FederatedClient:
    def __init__(
        self,
        client_id: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        server_url: str = "http://127.0.0.1:5000",
        local_epochs: int = 5,
        learning_rate: float = 0.01,
        batch_size: int = 64,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        self.client_id    = client_id
        self.X_train      = X_train
        self.y_train      = y_train
        self.server_url   = server_url
        self.local_epochs = local_epochs
        self.lr           = learning_rate
        self.batch_size   = batch_size
        self.max_retries  = max_retries
        self.retry_delay  = retry_delay
        self.model        = MLP()
        self.log          = get_logger(f"Client-{client_id}")
        self.n_samples    = len(X_train)
        self.metrics_history = []

    # ── Communication ─────────────────────────────────────────────────────────

    def _get(self, endpoint, **kwargs):
        for attempt in range(1, self.max_retries + 1):
            try:
                r = requests.get(f"{self.server_url}{endpoint}", timeout=30, **kwargs)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                self.log.warning(f"GET {endpoint} — tentative {attempt}/{self.max_retries} échouée : {e}")
                time.sleep(self.retry_delay)
        raise ConnectionError(f"Impossible de joindre {endpoint} après {self.max_retries} tentatives")

    def _post(self, endpoint, payload, **kwargs):
        for attempt in range(1, self.max_retries + 1):
            try:
                r = requests.post(
                    f"{self.server_url}{endpoint}",
                    json=payload,
                    timeout=60,
                    **kwargs,
                )
                r.raise_for_status()
                return r.json()
            except Exception as e:
                self.log.warning(f"POST {endpoint} — tentative {attempt}/{self.max_retries} échouée : {e}")
                time.sleep(self.retry_delay)
        raise ConnectionError(f"Impossible de poster sur {endpoint} après {self.max_retries} tentatives")

    # ── Étapes FL ─────────────────────────────────────────────────────────────

    def pull_global_model(self):
        """Récupère le modèle global et met à jour le modèle local."""
        data = self._get("/get_global_model")
        global_weights = json_to_weights(data["weights"])
        self.model.set_weights(global_weights)
        self.log.info(f"  ↓ Modèle global reçu (round {data['round']})")
        return data["round"]

    def train_local(self):
        """Entraînement local sur N epochs avec mini-batches."""
        n = self.n_samples
        y_onehot = np.eye(10)[self.y_train]

        for epoch in range(self.local_epochs):
            idx = np.random.permutation(n)
            X_shuf, y_shuf = self.X_train[idx], y_onehot[idx]
            losses = []
            for start in range(0, n, self.batch_size):
                Xb = X_shuf[start:start + self.batch_size]
                yb = y_shuf[start:start + self.batch_size]
                self.model.forward(Xb)
                self.model.backward(Xb, yb, lr=self.lr)

            acc, loss = self.model.evaluate(self.X_train, self.y_train)
            self.log.debug(f"    Epoch {epoch+1}/{self.local_epochs} — loss={loss:.4f}  acc={acc:.4f}")

        acc, loss = self.model.evaluate(self.X_train, self.y_train)
        self.metrics_history.append({"local_acc": acc, "local_loss": loss})
        self.log.info(f"  🏋 Entraînement terminé — acc={acc:.4f}  loss={loss:.4f}  (n={n})")
        return acc, loss

    def push_weights(self):
        """Envoie les poids locaux au serveur."""
        payload = {
            "client_id": self.client_id,
            "n_samples": self.n_samples,
            "weights": weights_to_json(self.model.get_weights()),
        }
        resp = self._post("/send_weights", payload)
        self.log.info(f"  ↑ Poids envoyés → {resp}")
        return resp

    # ── Boucle principale ──────────────────────────────────────────────────────

    def run(self, n_rounds: int = 10, dropout_prob: float = 0.0):
        """
        Lance le client pour `n_rounds` rounds fédérés.
        `dropout_prob` simule un client défaillant (skip d'un round).
        """
        self.log.info(f"🟢 Démarrage — {self.n_samples} samples, {n_rounds} rounds")
        for r in range(n_rounds):
            self.log.info(f"── Round {r+1}/{n_rounds} ─────────────────")

            # Simulation de dropout
            if dropout_prob > 0 and np.random.random() < dropout_prob:
                self.log.warning(f"  ⚠️  Dropout simulé — round sauté")
                time.sleep(1)
                continue

            try:
                server_round = self.pull_global_model()
                acc, loss    = self.train_local()
                self.push_weights()
                time.sleep(0.5)  # délai réseau simulé
            except ConnectionError as e:
                self.log.error(f"  ❌ Erreur communication : {e}")

        self.log.info(f"🏁 Client {self.client_id} terminé après {n_rounds} rounds")
