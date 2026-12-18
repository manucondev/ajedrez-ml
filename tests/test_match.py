import chess

from ajedrez.match import APERTURAS, elo_estimado, jugar_partida


def test_aperturas_legales_y_distintas():
    assert len(set(APERTURAS)) == len(APERTURAS) >= 20
    for a in APERTURAS:
        b = chess.Board()
        for san in a.split():
            b.push_san(san)  # lanza excepción si alguna no es legal


def test_elo_estimado():
    assert elo_estimado(0.5, 1320) == 1320
    assert 1500 < elo_estimado(0.75, 1320) < 1520  # +191
    assert elo_estimado(0.25, 1320) < 1320


def test_partida_rapida_material_contra_si_mismo():
    r = jugar_partida(("material", "material", 0.02, 0.02, APERTURAS[0], True, 1))
    assert r["ilegal"] is None
    assert r["resultado"] in {"1-0", "0-1", "1/2-1/2"}
    assert r["pgn"].startswith("[Event")
