"""
data/data_loader.py
Chargement MNIST et partition Non-IID entre clients.
"""
import numpy as np
import os
import gzip
import urllib.request


DATA_DIR = os.path.join(os.path.dirname(__file__))

URLS = {
    "train_images": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "test_images":  "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels":  "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}


def _download(name, url):
    path = os.path.join(DATA_DIR, name + ".gz")
    if not os.path.exists(path):
        print(f"  ↓ Téléchargement {name}…")
        urllib.request.urlretrieve(url, path)
    return path


def _load_images(path):
    with gzip.open(path, "rb") as f:
        f.read(16)
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(-1, 784).astype(np.float32) / 255.0


def _load_labels(path):
    with gzip.open(path, "rb") as f:
        f.read(8)
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.astype(np.int32)


def load_mnist():
    """Retourne (X_train, y_train, X_test, y_test)."""
    print("📦 Chargement MNIST…")
    X_train = _load_images(_download("train_images", URLS["train_images"]))
    y_train = _load_labels(_download("train_labels", URLS["train_labels"]))
    X_test  = _load_images(_download("test_images",  URLS["test_images"]))
    y_test  = _load_labels(_download("test_labels",  URLS["test_labels"]))
    print(f"   Train : {X_train.shape}, Test : {X_test.shape}")
    return X_train, y_train, X_test, y_test


def partition_iid(X, y, n_clients):
    """Partitionnement IID uniforme."""
    idx = np.random.permutation(len(X))
    splits = np.array_split(idx, n_clients)
    return [(X[s], y[s]) for s in splits]


def partition_non_iid(X, y, n_clients, shards_per_client=2):
    """
    Partitionnement Non-IID : chaque client reçoit `shards_per_client` classes.
    Reproduit le scénario de l'article FedAvg original.
    """
    n_classes = 10
    sorted_idx = np.argsort(y)
    n_shards = n_clients * shards_per_client
    shard_size = len(X) // n_shards
    shards = [sorted_idx[i * shard_size:(i + 1) * shard_size] for i in range(n_shards)]
    np.random.shuffle(shards)
    partitions = []
    for i in range(n_clients):
        client_idx = np.concatenate(shards[i * shards_per_client:(i + 1) * shards_per_client])
        partitions.append((X[client_idx], y[client_idx]))
    return partitions
