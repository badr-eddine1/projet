"""
main.py
Script principal de simulation du système Federated Learning.

Usage :
  python main.py --clients 5 --rounds 10 --epochs 3 --mode non_iid
"""
import argparse
import threading
import time
import sys
import os
import numpy as np
import requests

sys.path.insert(0, os.path.dirname(__file__))

from server.server import start_server, state as server_state
from client.client import FederatedClient
from model.model import MLP
from data.data_loader import load_mnist, partition_iid, partition_non_iid
from utils.logger import get_logger

log = get_logger("Main")

SERVER_URL = "http://127.0.0.1:5000"


# ── Lancement serveur dans un thread séparé ───────────────────────────────────

def launch_server():
    t = threading.Thread(target=start_server, kwargs={"host": "127.0.0.1", "port": 5000}, daemon=True)
    t.start()
    # Attendre que Flask soit prêt
    for _ in range(20):
        try:
            requests.get(f"{SERVER_URL}/status", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Le serveur n'a pas démarré")


# ── Simulation multi-clients ──────────────────────────────────────────────────

def run_simulation(
    n_clients: int = 5,
    n_rounds: int = 10,
    local_epochs: int = 3,
    mode: str = "iid",
    dropout_prob: float = 0.0,
    lr: float = 0.01,
):
    log.info("=" * 60)
    log.info("   Système Distribué — Federated Learning (FedAvg)")
    log.info("=" * 60)
    log.info(f"Clients : {n_clients}  |  Rounds : {n_rounds}  |  Epochs/round : {local_epochs}")
    log.info(f"Partition : {mode.upper()}  |  LR : {lr}  |  Dropout : {dropout_prob:.0%}")
    log.info("=" * 60)

    # 1. Charger MNIST
    X_train, y_train, X_test, y_test = load_mnist()

    # 2. Partitionner entre clients
    if mode == "non_iid":
        partitions = partition_non_iid(X_train, y_train, n_clients)
    else:
        partitions = partition_iid(X_train, y_train, n_clients)

    # 3. Démarrer le serveur
    log.info("🚀 Démarrage du serveur Flask…")
    launch_server()

    # Configurer le serveur
    requests.post(f"{SERVER_URL}/configure", json={"n_clients": n_clients, "timeout": 120})
    log.info(f"✅ Serveur prêt")

    # 4. Créer les clients
    clients = []
    for i in range(n_clients):
        X_c, y_c = partitions[i]
        c = FederatedClient(
            client_id=f"client_{i+1}",
            X_train=X_c,
            y_train=y_c,
            server_url=SERVER_URL,
            local_epochs=local_epochs,
            learning_rate=lr,
           
        )
        # Passer dropout_prob via attribut
        c.dropout_prob = dropout_prob if i > 0 else 0.0
        clients.append(c)
        log.info(f"  Client {i+1} : {len(X_c)} samples, classes = {np.unique(y_c).tolist()}")

    # 5. Lancer les clients en parallèle
    log.info("\n🏁 Démarrage de la simulation fédérée…\n")
    threads = []
    for c in clients:
        t = threading.Thread(
            target=c.run,
            kwargs={"n_rounds": n_rounds, "dropout_prob": c.dropout_prob},
            daemon=True,
        )
        threads.append(t)
        t.start()
        time.sleep(0.2)  # léger décalage entre clients

    # Attendre la fin
    for t in threads:
        t.join()

    # 6. Évaluation finale du modèle global
    log.info("\n" + "=" * 60)
    log.info("📊 ÉVALUATION FINALE DU MODÈLE GLOBAL")
    log.info("=" * 60)

    global_model = MLP()
    resp = requests.get(f"{SERVER_URL}/get_global_model").json()
    from utils.serialization import json_to_weights
    global_model.set_weights(json_to_weights(resp["weights"]))

    acc, loss = global_model.evaluate(X_test, y_test)
    log.info(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    log.info(f"  Loss      : {loss:.4f}")
    log.info(f"  Rounds    : {resp['round']}")

    # Référence : modèle centralisé (entraîné 3 epochs sur tout le train)
    log.info("\n📊 RÉFÉRENCE CENTRALISÉE (3 epochs, données complètes)")
    central = MLP()
    y_oh = np.eye(10)[y_train]
    for ep in range(3):
        idx = np.random.permutation(len(X_train))
        for s in range(0, len(X_train), 256):
            Xb = X_train[idx[s:s+256]]
            yb = y_oh[idx[s:s+256]]
            central.forward(Xb)
            central.backward(Xb, yb, lr=lr)
    c_acc, c_loss = central.evaluate(X_test, y_test)
    log.info(f"  Accuracy  : {c_acc:.4f}  ({c_acc*100:.2f}%)")
    log.info(f"  Écart FL vs centralisé : {abs(acc - c_acc)*100:.2f}%")

    # Statut serveur final
    status = requests.get(f"{SERVER_URL}/status").json()
    log.info(f"\n📡 Historique rounds : {len(status['round_history'])} rounds complétés")
    log.info("=" * 60)

    return {
        "fl_accuracy": acc,
        "fl_loss": loss,
        "central_accuracy": c_acc,
        "rounds_completed": resp["round"],
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulation Federated Learning FedAvg")
    parser.add_argument("--clients",  type=int,   default=5,       help="Nombre de clients (défaut: 5)")
    parser.add_argument("--rounds",   type=int,   default=10,      help="Nombre de rounds FL (défaut: 10)")
    parser.add_argument("--epochs",   type=int,   default=3,       help="Epochs locales par round (défaut: 3)")
    parser.add_argument("--mode",     type=str,   default="iid",   choices=["iid", "non_iid"], help="Mode de partition")
    parser.add_argument("--dropout",  type=float, default=0.0,     help="Probabilité de dropout client (0–1)")
    parser.add_argument("--lr",       type=float, default=0.01,    help="Learning rate (défaut: 0.01)")
    args = parser.parse_args()

    results = run_simulation(
        n_clients=args.clients,
        n_rounds=args.rounds,
        local_epochs=args.epochs,
        mode=args.mode,
        dropout_prob=args.dropout,
        lr=args.lr,
    )
