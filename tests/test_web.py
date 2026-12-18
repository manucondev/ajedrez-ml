import json
import threading
import urllib.error
import urllib.request

import pytest

from ajedrez.evaluacion import evaluar_material
from ajedrez.partida import Partida
from ajedrez.web import crear_servidor


@pytest.fixture
def url(tmp_path):
    p = Partida(evaluar_material, nombre_motor="material", tiempo=0.1, carpeta=tmp_path)
    srv = crear_servidor(p, puerto=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _pedir(url, ruta, datos=None, crudo=None):
    cuerpo = crudo if crudo is not None else (json.dumps(datos).encode() if datos is not None else None)
    req = urllib.request.Request(url + ruta, data=cuerpo, method="POST" if cuerpo is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_pagina_y_piezas(url):
    s, cuerpo = _pedir(url, "/")
    assert s == 200 and b"<html" in cuerpo
    s, cuerpo = _pedir(url, "/pieza/wN.svg")
    assert s == 200 and cuerpo.startswith(b"<svg")
    assert _pedir(url, "/pieza/xZ.svg")[0] == 404
    assert _pedir(url, "/pieza/../../secreto")[0] == 404
    assert _pedir(url, "/no-existe")[0] == 404


def test_flujo_de_jugadas(url):
    s, cuerpo = _pedir(url, "/api/estado")
    assert s == 200 and json.loads(cuerpo)["turno"] == "w"
    s, cuerpo = _pedir(url, "/api/jugada", {"uci": "e2e4"})
    assert s == 200 and json.loads(cuerpo)["turno"] == "b"
    s, cuerpo = _pedir(url, "/api/motor", {})
    e = json.loads(cuerpo)
    assert s == 200 and e["turno"] == "w" and len(e["jugadas"]) == 2


def test_peticiones_malas_dan_400_sin_cambiar_nada(url):
    fen = json.loads(_pedir(url, "/api/estado")[1])["fen"]
    for datos in [{"uci": "e2e5"}, {"uci": 5}, {}, [1, 2]]:
        s, cuerpo = _pedir(url, "/api/jugada", datos)
        assert s == 400 and "error" in json.loads(cuerpo)
    assert _pedir(url, "/api/jugada", crudo=b"{no es json")[0] == 400
    assert _pedir(url, "/api/nueva", {"color": "verdes", "tiempo": 1})[0] == 400
    assert _pedir(url, "/api/otra", {})[0] == 404
    assert _pedir(url, "/api/jugada", crudo=b"x" * 20000)[0] == 413
    assert json.loads(_pedir(url, "/api/estado")[1])["fen"] == fen


def test_nueva_tablas_abandonar_deshacer(url):
    e = json.loads(_pedir(url, "/api/nueva", {"color": "negras", "tiempo": 0.1})[1])
    assert e["humano"] == "b"
    e = json.loads(_pedir(url, "/api/motor", {})[1])
    assert e["turno"] == "b"
    e = json.loads(_pedir(url, "/api/deshacer", {})[1])
    assert e["jugadas"] == []
    e = json.loads(_pedir(url, "/api/tablas", {})[1])
    assert e["aceptadas"] is False
    e = json.loads(_pedir(url, "/api/abandonar", {})[1])
    assert e["resultado"] == "1-0"
