import time

import chess
import pytest

from ajedrez.busqueda import MATE, buscar, es_mate
from ajedrez.evaluacion import evaluar_material


def test_material_simetrica_y_salida_igualada():
    b = chess.Board()
    assert abs(evaluar_material(b)) < 30
    b2 = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    assert evaluar_material(b2) == evaluar_material(b2.mirror())


def test_material_dama_de_mas():
    b = chess.Board("4k3/8/8/8/8/8/8/3QK3 w - - 0 1")
    assert evaluar_material(b) > 800
    b.turn = chess.BLACK
    assert evaluar_material(b) < -800  # desde el que mueve


def test_devuelve_jugada_legal():
    b = chess.Board()
    r = buscar(b, evaluar_material, tiempo=0.3)
    assert r.jugada in b.legal_moves


def test_mate_en_1():
    b = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    r = buscar(b, evaluar_material, tiempo=1.0)
    assert r.jugada == chess.Move.from_uci("a1a8")
    assert r.puntos == MATE - 1


def test_mate_en_2_escalera():
    b = chess.Board("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1")
    r = buscar(b, evaluar_material, tiempo=3.0)
    assert es_mate(r.puntos) and r.puntos >= MATE - 3
    # Hay varias soluciones (Ta7 o Tb7): comprobamos que la elegida fuerza mate en 1 tras
    # cualquier respuesta.
    b.push(r.jugada)
    for respuesta in list(b.legal_moves):
        b.push(respuesta)
        assert any(_da_mate(b, m) for m in b.legal_moves)
        b.pop()


def _da_mate(b, m):
    b.push(m)
    ok = b.is_checkmate()
    b.pop()
    return ok


def test_negras_dan_mate():
    b = chess.Board("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1")
    r = buscar(b, evaluar_material, tiempo=1.0)
    assert r.jugada == chess.Move.from_uci("a8a1")


def test_come_dama_colgada():
    b = chess.Board("4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1")
    r = buscar(b, evaluar_material, tiempo=0.5)
    assert r.jugada == chess.Move.from_uci("d1d5")


def test_quiescencia_no_cambia_dama_por_peon():
    b = chess.Board("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1")
    r = buscar(b, evaluar_material, profundidad_max=1, tiempo=5.0)
    assert r.jugada != chess.Move.from_uci("d1d5")


def test_ahogado_vale_cero():
    # Negras ahogadas tras cualquier jugada de dama a c7? Aquí probamos la raíz: blancas
    # tienen dama de más pero no deben ahogar. Qc7 ahoga (rey a8 sin jugadas).
    b = chess.Board("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1")
    r = buscar(b, evaluar_material, tiempo=1.0)
    b.push(r.jugada)
    assert not b.is_stalemate()


def test_respeta_el_tiempo():
    b = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8")
    t0 = time.perf_counter()
    buscar(b, evaluar_material, tiempo=1.0)
    assert time.perf_counter() - t0 < 1.5


@pytest.mark.parametrize("fen", ["k7/8/8/8/8/8/8/K7 w - - 0 1"])
def test_material_insuficiente_es_tablas(fen):
    r = buscar(chess.Board(fen), evaluar_material, tiempo=0.2)
    assert r.puntos == 0
