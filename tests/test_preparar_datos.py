import json

from ajedrez.preparar_datos import CP_MAX, RELLENO, _procesar, cp_desde_linea


def _linea(fen, evals):
    return json.dumps({"fen": fen, "evals": evals})


def test_cp_se_pasa_al_bando_que_mueve():
    ev = [{"pvs": [{"cp": 150, "line": ""}], "depth": 30}]
    _, cp_w = cp_desde_linea(_linea("4k3/8/8/8/8/8/8/3QK3 w - -", ev))
    _, cp_b = cp_desde_linea(_linea("4k3/8/8/8/8/8/8/3QK3 b - -", ev))
    assert cp_w == 150 and cp_b == -150


def test_usa_la_evaluacion_mas_profunda_y_mates():
    evs = [
        {"pvs": [{"cp": 10, "line": ""}], "depth": 20},
        {"pvs": [{"mate": -3, "line": ""}], "depth": 40},
    ]
    _, cp = cp_desde_linea(_linea("4k3/8/8/8/8/8/8/3QK3 w - -", evs))
    assert cp == -CP_MAX


def test_recorta_cp_extremos():
    ev = [{"pvs": [{"cp": 9999, "line": ""}], "depth": 30}]
    _, cp = cp_desde_linea(_linea("4k3/8/8/8/8/8/8/3QK3 w - -", ev))
    assert cp == CP_MAX


def test_solo_posiciones_tranquilas():
    """Fuera las posiciones con jaque o cuya mejor jugada es captura/coronación: a mitad de un
    cambio la eval no refleja el material y la red aprendería que el material importa poco."""
    fen = "4k3/8/8/3q4/8/8/8/3QK3 w - -"
    tranquila = _linea(fen, [{"pvs": [{"cp": 5, "line": "e1f2 e8f7"}], "depth": 30}])
    captura = _linea(fen, [{"pvs": [{"cp": 900, "line": "d1d5 e8f7"}], "depth": 30}])
    jaque = _linea("4k3/8/8/8/8/8/4q3/3QK3 w - -", [{"pvs": [{"cp": -900, "line": "e1e2"}], "depth": 30}])
    corona = _linea("4k3/1P6/8/8/8/8/8/4K3 w - -", [{"pvs": [{"cp": 900, "line": "b7b8q"}], "depth": 30}])
    sin_linea = _linea(fen, [{"pvs": [{"mate": 1}], "depth": 30}])
    idx, cps, fens = _procesar([tranquila, captura, jaque, corona, sin_linea])
    assert fens == [fen]


def test_procesar_descarta_lineas_rotas():
    ev = [{"pvs": [{"cp": 5, "line": "e1f2"}], "depth": 30}]
    buenas = [_linea("4k3/8/8/8/8/8/8/3QK3 w - -", ev)]
    idx, cps, fens = _procesar(buenas + ['{"fen": "4k3/8/8'])
    assert idx.shape == (1, 32) and len(fens) == 1
    assert (idx[0] != RELLENO).sum() == 3
