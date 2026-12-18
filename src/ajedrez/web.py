"""Tablero en el navegador para jugar contra el motor con el ratón.

uv run python -m ajedrez.web            (abre http://127.0.0.1:8765)

Servidor de la librería estándar, solo en 127.0.0.1. La página propone jugadas y `Partida` las valida.
"""

import argparse
import json
import re
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.svg

from ajedrez.partida import JugadaInvalida, Partida

_PAGINA = Path(__file__).with_name("tablero.html")
_PIEZA = re.compile(r"^/pieza/([wb])([KQRBNP])\.svg$")
MAX_CUERPO = 10_000


@lru_cache(maxsize=12)
def _svg_pieza(color: str, letra: str) -> bytes:
    simbolo = letra if color == "w" else letra.lower()
    return chess.svg.piece(chess.Piece.from_symbol(simbolo)).encode()


def crear_servidor(partida: Partida, puerto: int = 8765) -> ThreadingHTTPServer:
    cerrojo = threading.Lock()  # una sola partida: las acciones van de una en una

    def _accion(nombre: str, datos):
        if nombre == "estado":
            return partida.estado()
        if nombre == "jugada":
            if not isinstance(datos, dict):
                raise JugadaInvalida("se esperaba un objeto JSON")
            partida.jugar(datos.get("uci"))
            return partida.estado()
        if nombre == "motor":
            partida.mover_motor()
            return partida.estado()
        if nombre == "deshacer":
            partida.deshacer()
            return partida.estado()
        if nombre == "tablas":
            aceptadas = partida.tablas()
            return partida.estado() | {"aceptadas": aceptadas}
        if nombre == "abandonar":
            partida.abandonar()
            return partida.estado()
        if nombre == "nueva":
            if not isinstance(datos, dict):
                raise JugadaInvalida("se esperaba un objeto JSON")
            partida.nueva(datos.get("color", "blancas"), datos.get("tiempo", 5))
            return partida.estado()
        return None

    class Manejador(BaseHTTPRequestHandler):
        def log_message(self, *args):  # sin ruido en la consola
            pass

        def _responder(self, codigo: int, cuerpo: bytes, tipo: str):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(cuerpo)

        def _json(self, codigo: int, obj):
            self._responder(codigo, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._responder(200, _PAGINA.read_bytes(), "text/html; charset=utf-8")
            if m := _PIEZA.match(self.path):
                return self._responder(200, _svg_pieza(m[1], m[2]), "image/svg+xml")
            if self.path == "/api/estado":
                with cerrojo:
                    return self._json(200, partida.estado())
            self._json(404, {"error": "no existe"})

        def do_POST(self):
            if not self.path.startswith("/api/"):
                return self._json(404, {"error": "no existe"})
            try:
                largo = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self._json(400, {"error": "Content-Length no válido"})
            if largo > MAX_CUERPO:
                self.close_connection = True
                return self._json(413, {"error": "petición demasiado grande"})
            crudo = self.rfile.read(largo) if largo > 0 else b"{}"
            try:
                datos = json.loads(crudo)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._json(400, {"error": "JSON no válido"})
            nombre = self.path.removeprefix("/api/")
            try:
                with cerrojo:
                    r = _accion(nombre, datos) if nombre != "estado" else None
            except JugadaInvalida as e:
                return self._json(400, {"error": str(e)})
            if r is None:
                return self._json(404, {"error": "no existe"})
            self._json(200, r)

    return ThreadingHTTPServer(("127.0.0.1", puerto), Manejador)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--red", default="modelos/red.npz", help="ruta de la red, o 'material' para la evaluación simple")
    ap.add_argument("--tiempo", type=float, default=5.0, help="segundos por jugada del motor al empezar")
    ap.add_argument("--no-abrir", action="store_true", help="no abrir el navegador")
    args = ap.parse_args()

    if args.red == "material":
        from ajedrez.evaluacion import evaluar_material as evaluar
    else:
        from ajedrez.red_numpy import cargar_evaluador
        evaluar = cargar_evaluador(args.red)
    partida = Partida(evaluar, nombre_motor=Path(args.red).stem, tiempo=args.tiempo)
    srv = crear_servidor(partida, args.puerto)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"Tablero en {url}  (Ctrl+C para cerrar)", flush=True)
    if not args.no_abrir:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
