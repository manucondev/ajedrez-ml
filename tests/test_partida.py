import chess
import pytest

from ajedrez.evaluacion import evaluar_material
from ajedrez.partida import JugadaInvalida, Partida


@pytest.fixture
def partida(tmp_path):
    return Partida(evaluar_material, nombre_motor="material", tiempo=0.2, carpeta=tmp_path)


def test_estado_inicial(partida):
    e = partida.estado()
    assert e["fen"] == chess.STARTING_FEN
    assert e["humano"] == "w" and e["turno"] == "w"
    assert "e2e4" in e["legales"] and "g1f3" in e["legales"]
    assert len(e["legales"]) == 20
    assert e["resultado"] is None and e["ultima"] is None and e["jaque"] is None


def test_jugada_legal_y_respuesta_del_motor(partida):
    partida.jugar("e2e4")
    e = partida.estado()
    assert e["turno"] == "b" and e["legales"] == []  # no es tu turno
    assert e["ultima"] == ["e2", "e4"] and e["jugadas"] == ["e4"]
    m = partida.mover_motor()
    assert m is not None
    e = partida.estado()
    assert e["turno"] == "w" and len(e["jugadas"]) == 2 and e["legales"]


@pytest.mark.parametrize("texto", ["e2e5", "hola", "", "e7e5", "z9z9", None, 42])
def test_rechaza_jugadas_raras_sin_cambiar_nada(partida, texto):
    fen = partida.estado()["fen"]
    with pytest.raises(JugadaInvalida):
        partida.jugar(texto)
    assert partida.estado()["fen"] == fen


def test_rechaza_fuera_de_turno(partida):
    partida.jugar("e2e4")
    with pytest.raises(JugadaInvalida):
        partida.jugar("e7e5")
    with pytest.raises(JugadaInvalida):
        partida.jugar("d2d4")


def test_coronacion_exige_pieza(partida):
    partida.board = chess.Board("8/P6k/8/8/8/8/8/K7 w - - 0 1")
    assert "a7a8q" in partida.estado()["legales"] and "a7a8n" in partida.estado()["legales"]
    with pytest.raises(JugadaInvalida):
        partida.jugar("a7a8")
    partida.jugar("a7a8n")
    assert partida.board.piece_at(chess.A8) == chess.Piece(chess.KNIGHT, chess.WHITE)


def test_jaque_y_notacion_espanola(partida):
    for u in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6"]:
        partida.board.push_uci(u)
    partida.jugar("h5f7")
    e = partida.estado()
    assert e["jugadas"][-1] == "Dxf7#"
    assert e["jaque"] == "e8"
    assert e["resultado"] == "1-0" and e["motivo"] == "jaque mate"
    assert e["legales"] == []


def test_partida_terminada_rechaza_jugadas_y_motor(partida):
    partida.abandonar()
    e = partida.estado()
    assert e["resultado"] == "0-1" and e["motivo"] == "abandono"
    with pytest.raises(JugadaInvalida):
        partida.jugar("e2e4")
    assert partida.mover_motor() is None


def test_guarda_pgn_al_terminar_una_sola_vez(partida, tmp_path):
    partida.abandonar()
    partida.estado()
    pgns = list(tmp_path.glob("*.pgn"))
    assert len(pgns) == 1
    texto = pgns[0].read_text(encoding="utf-8")
    assert '[White "Humano"]' in texto and '[Result "0-1"]' in texto


def test_mate_guarda_pgn(partida, tmp_path):
    for u in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6"]:
        partida.board.push_uci(u)
    partida.jugar("h5f7")
    assert len(list(tmp_path.glob("*.pgn"))) == 1


def test_deshacer_vuelve_a_tu_turno(partida):
    partida.jugar("e2e4")
    partida.mover_motor()
    partida.jugar("d2d4")
    partida.mover_motor()
    partida.deshacer()
    e = partida.estado()
    assert e["turno"] == "w" and len(e["jugadas"]) == 2
    # deshacer justo después de tu jugada (el motor aún no ha respondido)
    partida.jugar("g1f3")
    partida.deshacer()
    assert len(partida.estado()["jugadas"]) == 2
    partida.deshacer()
    partida.deshacer()  # sin jugadas: no falla
    assert partida.estado()["fen"] == chess.STARTING_FEN


def test_deshacer_reabre_partida_terminada_por_mate(partida):
    for u in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6"]:
        partida.board.push_uci(u)
    partida.jugar("h5f7")
    partida.deshacer()
    e = partida.estado()
    assert e["resultado"] is None and e["turno"] == "w"


def test_nueva_con_negras(partida):
    partida.jugar("e2e4")
    partida.nueva(color="negras", tiempo=0.1)
    e = partida.estado()
    assert e["humano"] == "b" and e["turno"] == "w" and e["legales"] == []
    assert e["tiempo"] == 0.1
    partida.mover_motor()
    assert partida.estado()["turno"] == "b" and partida.estado()["legales"]
    with pytest.raises(JugadaInvalida):
        partida.nueva(color="verdes", tiempo=1)
    with pytest.raises(JugadaInvalida):
        partida.nueva(color="blancas", tiempo=-3)


def test_tablas_segun_la_eval_del_motor(partida):
    partida.ultima_eval = 0
    assert partida.tablas() is False and partida.estado()["resultado"] is None
    partida.ultima_eval = -200  # el motor va perdiendo
    assert partida.tablas() is True
    e = partida.estado()
    assert e["resultado"] == "1/2-1/2" and e["motivo"] == "tablas de mutuo acuerdo"


def test_motivos_de_tablas(partida):
    partida.board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert partida.estado()["motivo"] == "rey ahogado"
    partida.board = chess.Board("7k/8/6K1/8/8/8/8/8 w - - 0 1")
    assert partida.estado()["motivo"] == "material insuficiente"
