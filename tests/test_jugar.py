import chess

from ajedrez.jugar import interpretar


def test_san_y_uci():
    b = chess.Board()
    assert interpretar(b, "e4") == chess.Move.from_uci("e2e4")
    assert interpretar(b, "e2e4") == chess.Move.from_uci("e2e4")
    assert interpretar(b, " Nf3 ") == chess.Move.from_uci("g1f3")


def test_san_en_espanol():
    b = chess.Board()
    assert interpretar(b, "Cf3") == chess.Move.from_uci("g1f3")
    b = chess.Board("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    assert interpretar(b, "O-O") == chess.Move.from_uci("e1g1")
    assert interpretar(b, "0-0-0") == chess.Move.from_uci("e1c1")
    assert interpretar(b, "Ta8+") == chess.Move.from_uci("a1a8")
    b = chess.Board("4k3/8/8/8/8/8/8/3QKB2 w - - 0 1")
    assert interpretar(b, "Dd8") == chess.Move.from_uci("d1d8")
    assert interpretar(b, "Ad3") == chess.Move.from_uci("f1d3")
    b = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    assert interpretar(b, "Rf1") == chess.Move.from_uci("e1f1")  # R = rey en español


def test_comandos():
    b = chess.Board()
    for t, c in [("abandono", "abandono"), ("tablas", "tablas"), ("atrás", "deshacer"), ("deshacer", "deshacer"), ("salir", "salir")]:
        assert interpretar(b, t) == c


def test_jugada_ilegal_o_texto_raro():
    b = chess.Board()
    assert interpretar(b, "e5") is None
    assert interpretar(b, "hola") is None
    assert interpretar(b, "") is None
