import chess
import numpy as np

from ajedrez.codificacion import N_ENTRADAS, codificar, indices_activos


def test_tamano_y_tipo():
    x = codificar(chess.Board())
    assert x.shape == (N_ENTRADAS,) == (768,)
    assert x.dtype == np.float32


def test_posicion_inicial_tiene_32_piezas_activas():
    x = codificar(chess.Board())
    assert x.sum() == 32
    assert set(np.unique(x)) == {0.0, 1.0}


def test_indices_coinciden_con_vector():
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    idx = indices_activos(b)
    x = codificar(b)
    assert sorted(idx) == sorted(np.flatnonzero(x).tolist())
    assert len(idx) == len(b.piece_map())


def test_peon_propio_en_e4_con_blancas():
    b = chess.Board("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1")
    idx = set(indices_activos(b))
    # plano 0 = peones propios, casilla e4
    assert 0 * 64 + chess.E4 in idx
    # plano 5 = rey propio en e1, plano 11 = rey rival en e8
    assert 5 * 64 + chess.E1 in idx
    assert 11 * 64 + chess.E8 in idx


def test_perspectiva_del_que_mueve():
    """Con negras al turno se gira el tablero: sus peones son 'propios' y van hacia arriba."""
    b = chess.Board("4k3/8/8/4p3/8/8/8/4K3 b - - 0 1")
    idx = set(indices_activos(b))
    # peón negro en e5 visto desde las negras = peón propio en e4
    assert 0 * 64 + chess.E4 in idx
    assert 5 * 64 + chess.E1 in idx  # su rey e8 -> e1
    assert 11 * 64 + chess.E8 in idx  # rey blanco e1 -> e8


def test_indices_rapidos_iguales_que_los_lentos():
    import random

    from ajedrez.codificacion import indices_np

    rnd = random.Random(0)
    for _ in range(40):  # 40 partidas aleatorias: aperturas, medio juego, finales, ambos turnos
        b = chess.Board()
        for _ in range(rnd.randint(0, 120)):
            jugadas = list(b.legal_moves)
            if not jugadas:
                break
            b.push(rnd.choice(jugadas))
            rapidos = indices_np(b)
            assert sorted(rapidos) == sorted(indices_activos(b))


def test_simetria_de_colores():
    """La misma posición con los colores intercambiados (y el turno) se codifica igual."""
    fens = [
        chess.STARTING_FEN,
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50",
    ]
    for fen in fens:
        b = chess.Board(fen)
        assert np.array_equal(codificar(b), codificar(b.mirror()))
