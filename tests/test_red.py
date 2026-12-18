import chess
import numpy as np
import torch

from ajedrez.codificacion import indices_activos
from ajedrez.preparar_datos import MAX_PIEZAS, RELLENO
from ajedrez.red import K_LICHESS, Red
from ajedrez.red_numpy import EvaluadorRed

FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50",
]


def _tensor(board):
    act = indices_activos(board)
    fila = act + [RELLENO] * (MAX_PIEZAS - len(act))
    return torch.tensor([fila], dtype=torch.long)


def test_numpy_igual_que_torch(tmp_path):
    torch.manual_seed(0)
    red = Red()
    with torch.no_grad():
        red.sesgo.normal_()  # que no salga todo cero tras la ReLU
    ruta = tmp_path / "red.npz"
    red.exportar(str(ruta))
    ev = EvaluadorRed(str(ruta))
    for fen in FENS:
        b = chess.Board(fen)
        with torch.no_grad():
            esperado = red(_tensor(b)).item()
        assert abs(ev.logit(b) - esperado) < 1e-4
        assert ev(b) == int(esperado / K_LICHESS)


def test_camino_lineal_empieza_como_la_evaluacion_clasica(tmp_path):
    """Con el MLP a cero, la red recién creada vale exactamente material + tablas pieza-casilla."""
    from ajedrez.evaluacion import evaluar_material

    red = Red()
    with torch.no_grad():
        red.salida.weight.zero_()
        red.salida.bias.zero_()
    ruta = tmp_path / "red.npz"
    red.exportar(str(ruta))
    ev = EvaluadorRed(str(ruta))
    for fen in FENS + ["r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 b - - 0 8",
                       "4k3/8/8/8/8/8/8/3QK3 b - - 0 1"]:
        b = chess.Board(fen)
        assert abs(ev.logit(b) / K_LICHESS - evaluar_material(b)) < 1.0, fen


def test_cache_no_cambia_el_resultado(tmp_path):
    red = Red()
    ruta = tmp_path / "red.npz"
    red.exportar(str(ruta))
    ev = EvaluadorRed(str(ruta))
    b = chess.Board(FENS[1])
    assert ev(b) == ev(b) == ev(b.copy())


def test_relleno_no_cuenta():
    red = Red()
    b = chess.Board()
    act = indices_activos(b)
    corto = torch.tensor([act], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(red(corto), red(_tensor(b)))


def test_ca1_simetria_de_colores(tmp_path):
    """Vista desde las blancas, la posición con colores invertidos vale exactamente lo opuesto."""
    torch.manual_seed(1)
    red = Red()
    with torch.no_grad():
        red.sesgo.normal_()
    ruta = tmp_path / "red.npz"
    red.exportar(str(ruta))
    ev = EvaluadorRed(str(ruta))

    def blancas(b):
        v = ev.logit(b)
        return v if b.turn == chess.WHITE else -v

    for fen in FENS:
        b = chess.Board(fen)
        assert abs(blancas(b) + blancas(b.mirror())) < 1e-5
    assert np.isfinite(ev.logit(chess.Board()))
