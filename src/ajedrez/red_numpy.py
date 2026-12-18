"""Inferencia de la red en CPU con NumPy."""

import chess
import numpy as np

from ajedrez.codificacion import indices_np
from ajedrez.red import K_LICHESS

_MAX_CACHE = 1_000_000


class EvaluadorRed:
    def __init__(self, ruta: str):
        p = np.load(ruta)
        W1 = p["W1"].astype(np.float32)
        # El camino lineal va como columna extra de W1: una sola indexación por evaluación.
        # Redes antiguas (sin camino lineal) siguen funcionando con una columna de ceros.
        Wl = p["Wl"] if "Wl" in p else np.zeros(W1.shape[0])
        self.W1 = np.ascontiguousarray(np.hstack([W1, Wl.astype(np.float32)[:, None]]))
        self.n = W1.shape[1]
        self.b1 = np.append(p["b1"].astype(np.float32), np.float32(0))
        self.W2, self.b2 = p["W2"], p["b2"]
        self.W3, self.b3 = p["W3"], p["b3"]
        self.W4, self.b4 = p["W4"], p["b4"]
        self.cache: dict = {}

    def logit(self, board: chess.Board) -> float:
        x = self.W1.take(indices_np(board), axis=0).sum(axis=0)
        x += self.b1
        lineal = float(x[self.n])
        h = np.maximum(x[: self.n], 0)
        h = np.maximum(h @ self.W2 + self.b2, 0)
        h = np.maximum(h @ self.W3 + self.b3, 0)
        return float((h @ self.W4 + self.b4)[0]) + lineal

    def __call__(self, board: chess.Board) -> int:
        """Centipeones desde el bando que mueve (lo que espera la búsqueda). Con caché: la
        profundización iterativa vuelve a evaluar muchas veces las mismas posiciones."""
        clave = board._transposition_key()
        v = self.cache.get(clave)
        if v is None:
            if len(self.cache) > _MAX_CACHE:
                self.cache.clear()
            v = self.cache[clave] = int(self.logit(board) / K_LICHESS)
        return v


def cargar_evaluador(ruta: str) -> EvaluadorRed:
    return EvaluadorRed(ruta)
