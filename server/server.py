"""
server/server.py
Serveur d'agrégation FedAvg — API REST Flask.

Endpoints :
  POST /send_weights      ← clients envoient poids + taille dataset
  GET  /get_global_model  ← clients récupèrent le modèle global courant
  GET  /status            ← état du round courant (dashboard / monitoring)
"""
import threading
import time
import numpy as np
from flask import Flask, request, jsonify

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model.model import MLP
from utils.serialization import weights_to_json, json_to_weights
from utils.logger import get_logger

log = get_logger("Server")

app = Flask(__name__)

# ── État global du serveur ────────────────────────────────────────────────────
_lock = threading.Lock()

state = {
    "global_model": MLP(),
    "current_round": 0,
    "expected_clients": 0,
    "received_updates": [],   # liste de {"client_id", "weights", "n_samples"}
    "round_history": [],      # métriques par round
    "active_clients": set(),
    "round_start_time": None,
    "aggregation_timeout": 60,  # secondes avant agrégation partielle
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def fedavg(updates):
    """
    Federated Averaging pondéré par taille de dataset.
    w_global = Σ (n_i / N) * w_i
    """
    total_samples = sum(u["n_samples"] for u in updates)
    new_weights = None
    for u in updates:
        coeff = u["n_samples"] / total_samples
        w = u["weights"]
        if new_weights is None:
            new_weights = {k: coeff * v for k, v in w.items()}
        else:
            for k in new_weights:
                new_weights[k] += coeff * w[k]
    return new_weights


def try_aggregate():
    """Agrège si tous les clients attendus ont répondu OU si timeout."""
    with _lock:
        n_recv = len(state["received_updates"])
        n_exp  = state["expected_clients"]
        if n_recv == 0:
            return

        elapsed = time.time() - (state["round_start_time"] or time.time())
        ready = (n_recv >= n_exp) or (elapsed >= state["aggregation_timeout"])
        if not ready:
            return

        log.info(f"Round {state['current_round']} — agrégation de {n_recv}/{n_exp} clients")
        new_w = fedavg(state["received_updates"])
        state["global_model"].set_weights(new_w)

        # Historique
        state["round_history"].append({
            "round": state["current_round"],
            "clients_participated": n_recv,
            "clients_expected": n_exp,
            "timestamp": time.strftime("%H:%M:%S"),
        })

        state["current_round"] += 1
        state["received_updates"] = []
        state["round_start_time"] = time.time()
        log.info(f"✅ Modèle global mis à jour → Round {state['current_round']}")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/send_weights", methods=["POST"])
def send_weights():
    data = request.get_json(force=True)
    client_id = data.get("client_id", "unknown")
    n_samples  = int(data.get("n_samples", 1))

    try:
        weights = json_to_weights(data["weights"])
    except Exception as e:
        log.error(f"Désérialisation échouée pour client {client_id}: {e}")
        return jsonify({"error": "Invalid weights format"}), 400

    with _lock:
        # Éviter les doublons dans le même round
        existing_ids = [u["client_id"] for u in state["received_updates"]]
        if client_id in existing_ids:
            return jsonify({"status": "already_received", "round": state["current_round"]}), 200

        state["received_updates"].append({
            "client_id": client_id,
            "weights": weights,
            "n_samples": n_samples,
        })
        state["active_clients"].add(client_id)
        if state["round_start_time"] is None:
            state["round_start_time"] = time.time()

        n_recv = len(state["received_updates"])
        log.info(f"  ← Reçu poids de {client_id} ({n_samples} samples) [{n_recv}/{state['expected_clients']}]")

    try_aggregate()
    return jsonify({"status": "received", "round": state["current_round"]}), 200


@app.route("/get_global_model", methods=["GET"])
def get_global_model():
    with _lock:
        serialized = weights_to_json(state["global_model"].get_weights())
        return jsonify({
            "weights": serialized,
            "round": state["current_round"],
        }), 200


@app.route("/status", methods=["GET"])
def status():
    with _lock:
        return jsonify({
            "current_round": state["current_round"],
            "clients_expected": state["expected_clients"],
            "clients_responded": len(state["received_updates"]),
            "active_clients": list(state["active_clients"]),
            "round_history": state["round_history"][-10:],
        }), 200


@app.route("/configure", methods=["POST"])
def configure():
    """Appelé par le script de simulation pour définir le nombre de clients attendus."""
    data = request.get_json(force=True)
    with _lock:
        state["expected_clients"] = int(data.get("n_clients", 3))
        state["aggregation_timeout"] = int(data.get("timeout", 60))
        log.info(f"⚙️  Configuration : {state['expected_clients']} clients, timeout={state['aggregation_timeout']}s")
    return jsonify({"status": "configured"}), 200


def start_server(host="0.0.0.0", port=5000, debug=False):
    log.info(f"🚀 Serveur FedAvg démarré sur {host}:{port}")
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    start_server()
