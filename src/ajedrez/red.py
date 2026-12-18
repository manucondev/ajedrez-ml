"""La red (PyTorch). Entrada: índices de piezas activas. Salida: logit de la probabilidad de que gane
el bando que mueve. La etiqueta es p = sigmoid(K * cp) con la escala de Lichess (K = 0.00368208), así
que logit / K vuelve a dar centipeones para la búsqueda.

Tiene dos caminos que se suman: uno lineal que empieza siendo exactamente la evaluación clásica
(material + tablas pieza-casilla) y un MLP que aprende la corrección. Así la red nunca parte de cero
y no "olvida" el material en las posiciones claras, donde la pérdida apenas empuja."""

import numpy as np
import torch
from torch import nn

from ajedrez.codificacion import N_ENTRADAS
from ajedrez.evaluacion import pesos_clasicos

K_LICHESS = 0.00368208


class Red(nn.Module):
    def __init__(self, oculta: int = 512, h2: int = 32):
        super().__init__()
        # padding_idx = 768: el relleno no suma nada y no se entrena.
        self.entrada = nn.EmbeddingBag(N_ENTRADAS + 1, oculta, mode="sum", padding_idx=N_ENTRADAS)
        self.sesgo = nn.Parameter(torch.zeros(oculta))
        self.c2 = nn.Linear(oculta, h2)
        self.c3 = nn.Linear(h2, h2)
        self.salida = nn.Linear(h2, 1)
        self.lineal = nn.EmbeddingBag(N_ENTRADAS + 1, 1, mode="sum", padding_idx=N_ENTRADAS)
        with torch.no_grad():
            self.lineal.weight[:N_ENTRADAS, 0] = torch.tensor(pesos_clasicos()) * K_LICHESS

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.entrada(indices) + self.sesgo)
        x = torch.relu(self.c2(x))
        x = torch.relu(self.c3(x))
        return (self.salida(x) + self.lineal(indices)).squeeze(-1)

    def exportar(self, ruta: str) -> None:
        """Guarda los pesos en .npz para la inferencia en NumPy (sin torch al jugar)."""
        with torch.no_grad():
            np.savez(
                ruta,
                W1=self.entrada.weight[:N_ENTRADAS].cpu().numpy(),
                b1=self.sesgo.cpu().numpy(),
                W2=self.c2.weight.T.cpu().numpy(), b2=self.c2.bias.cpu().numpy(),
                W3=self.c3.weight.T.cpu().numpy(), b3=self.c3.bias.cpu().numpy(),
                W4=self.salida.weight.T.cpu().numpy(), b4=self.salida.bias.cpu().numpy(),
                Wl=self.lineal.weight[:N_ENTRADAS, 0].cpu().numpy(),
            )
