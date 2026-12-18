"""Tablero -> entrada de la red.

768 entradas = 12 planos x 64 casillas, siempre desde el punto de vista del bando que mueve:
planos 0-5 son sus piezas (peón..rey) y 6-11 las del rival. Si mueven las negras se gira el
tablero (filas invertidas), de modo que "propio" siempre avanza hacia la fila 8. Así la red
responde una sola pregunta: ¿cuánto gana el que mueve?
"""

import chess
import numpy as np

N_ENTRADAS = 768


def indices_activos(board: chess.Board) -> list[int]:
    """Índices de las entradas que valen 1 (una por pieza)."""
    yo = board.turn
    girar = yo == chess.BLACK
    idx = []
    for color in (yo, not yo):
        base = 0 if color == yo else 6
        for pt in range(chess.PAWN, chess.KING + 1):
            plano = base + pt - 1
            for sq in chess.scan_forward(board.pieces_mask(pt, color)):
                if girar:
                    sq ^= 56  # invierte la fila: a1 <-> a8
                idx.append(plano * 64 + sq)
    return idx


def indices_np(board: chess.Board) -> list[int]:
    """Lo mismo que indices_activos, pero más rápido (para jugar): recorre los bits de cada tablero
    de bits directamente. Girar el tablero = XOR 56 en la casilla (invierte la fila)."""
    yo = board.occupied_co[board.turn]
    rival = board.occupied_co[not board.turn]
    giro = 0 if board.turn == chess.WHITE else 56
    tipos = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    salida = []
    base = 0
    for grupo in (yo, rival):
        for t in tipos:
            m = t & grupo
            while m:
                bajo = m & -m
                salida.append(base + ((bajo.bit_length() - 1) ^ giro))
                m ^= bajo
            base += 64
    return salida


def codificar(board: chess.Board) -> np.ndarray:
    x = np.zeros(N_ENTRADAS, dtype=np.float32)
    x[indices_activos(board)] = 1.0
    return x
