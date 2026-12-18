"""Partidas entre motores para medir fuerza (CA3, CA5, CA6).

Ejemplos:
  # CA6: red contra Stockfish limitado a 1320
  uv run python -m ajedrez.match --a red --b sf:1320 --partidas 40 --tiempo 5
  # CA5: red contra la evaluación de solo material, misma búsqueda y tiempo
  uv run python -m ajedrez.match --a red --b material --partidas 50 --tiempo 2

Jugadores: "red" (modelos/red.npz), "red:ruta.npz", "material", "sf:<Elo>".
Cada apertura se juega dos veces cambiando los colores. Las partidas se guardan en partidas/.
"""

import argparse
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from ajedrez.busqueda import Buscador

STOCKFISH = Path("herramientas/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
MAX_PLIES = 300

# 25 aperturas variadas (abiertas, semiabiertas, cerradas, flanco), 4-8 plies cada una.
APERTURAS = [
    "e4 e5 Nf3 Nc6 Bb5 a6",          # Española
    "e4 e5 Nf3 Nc6 Bc4 Bc5",         # Italiana
    "e4 e5 Nf3 Nc6 d4 exd4",         # Escocesa
    "e4 e5 Nf3 Nf6 Nxe5 d6",         # Petrov
    "e4 c5 Nf3 d6 d4 cxd4",          # Siciliana abierta
    "e4 c5 Nc3 Nc6 g3 g6",           # Siciliana cerrada
    "e4 e6 d4 d5 Nc3 Bb4",           # Francesa Winawer
    "e4 c6 d4 d5 e5 Bf5",            # Caro-Kann avance
    "e4 d5 exd5 Qxd5 Nc3 Qa5",       # Escandinava
    "e4 d6 d4 Nf6 Nc3 g6",           # Pirc
    "e4 Nf6 e5 Nd5 d4 d6",           # Alekhine
    "e4 e5 f4 exf4 Nf3 g5",          # Gambito de rey
    "d4 d5 c4 e6 Nc3 Nf6",           # Gambito de dama rehusado
    "d4 d5 c4 dxc4 Nf3 Nf6",         # Gambito de dama aceptado
    "d4 d5 c4 c6 Nf3 Nf6",           # Eslava
    "d4 Nf6 c4 g6 Nc3 Bg7",          # India de rey
    "d4 Nf6 c4 e6 Nc3 Bb4",          # Nimzoindia
    "d4 Nf6 c4 c5 d5 b5",            # Benko
    "d4 f5 g3 Nf6 Bg2 g6",           # Holandesa
    "d4 d5 Bf4 Nf6 e3 c5",           # Londres
    "c4 e5 Nc3 Nf6 g3 d5",           # Inglesa
    "Nf3 d5 g3 Nf6 Bg2 c6",          # Réti
    "e4 e5 Nc3 Nf6 f4 d5",           # Vienesa
    "d4 Nf6 Nf3 e6 e3 c5",           # Colle
    "b3 e5 Bb2 Nc6 e3 d5",           # Larsen
]


class Jugador:
    def __init__(self, nombre: str, tiempo: float, profundidad: int = 64):
        self.nombre, self.tiempo, self.profundidad, self.motor = nombre, tiempo, profundidad, None
        if nombre.startswith("sf:"):
            self.motor = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
            self.motor.configure({"Threads": 1, "Hash": 64, "UCI_LimitStrength": True, "UCI_Elo": int(nombre[3:])})
        else:
            if nombre.startswith("red"):
                from ajedrez.red_numpy import cargar_evaluador
                evaluar = cargar_evaluador(nombre.split(":", 1)[1] if ":" in nombre else "modelos/red.npz")
            elif nombre == "material":
                from ajedrez.evaluacion import evaluar_material as evaluar
            else:
                raise ValueError(f"Jugador desconocido: {nombre}")
            self.buscador = Buscador(evaluar)

    def jugar(self, board: chess.Board) -> chess.Move:
        if self.motor:
            return self.motor.play(board, chess.engine.Limit(time=self.tiempo)).move
        return self.buscador.buscar(board, tiempo=self.tiempo, profundidad_max=self.profundidad).jugada

    def cerrar(self):
        if self.motor:
            self.motor.quit()


def jugar_partida(args) -> dict:
    a, b, tiempo_a, tiempo_b, apertura, a_con_blancas, n, *resto = args
    prof = resto[0] if resto else 64
    ja, jb = Jugador(a, tiempo_a, prof), Jugador(b, tiempo_b, prof)
    blancas, negras = (ja, jb) if a_con_blancas else (jb, ja)
    board = chess.Board()
    for san in apertura.split():
        board.push_san(san)
    ilegal = None
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
            j = blancas if board.turn == chess.WHITE else negras
            m = j.jugar(board)
            if m is None or m not in board.legal_moves:
                ilegal = j.nombre
                break
            board.push(m)
    finally:
        ja.cerrar()
        jb.cerrar()

    if ilegal:
        resultado = "0-1" if ilegal == blancas.nombre else "1-0"
    else:
        o = board.outcome(claim_draw=True)
        resultado = o.result() if o else "1/2-1/2"
    puntos_a = {"1-0": 1.0, "0-1": 0.0}.get(resultado, 0.5)
    if not a_con_blancas:
        puntos_a = 1.0 - puntos_a

    juego = chess.pgn.Game.from_board(board)
    juego.headers.update({"White": blancas.nombre, "Black": negras.nombre, "Result": resultado, "Round": str(n)})
    return {"puntos_a": puntos_a, "pgn": str(juego), "ilegal": ilegal, "plies": board.ply(), "resultado": resultado}


def elo_estimado(p: float, elo_rival: float) -> float:
    p = min(max(p, 0.01), 0.99)
    return elo_rival - 400 * math.log10(1 / p - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="red")
    ap.add_argument("--b", default="sf:1320")
    ap.add_argument("--partidas", type=int, default=40)
    ap.add_argument("--tiempo", type=float, default=5.0, help="segundos por jugada de A")
    ap.add_argument("--tiempo-b", type=float, default=None, help="segundos por jugada de B (por defecto, igual)")
    ap.add_argument("--procesos", type=int, default=8)
    ap.add_argument("--profundidad", type=int, default=64,
                    help="profundidad fija para nuestros motores (con --tiempo alto compara la evaluación sin que cuente la velocidad)")
    args = ap.parse_args()
    tb = args.tiempo_b if args.tiempo_b is not None else args.tiempo

    tareas = []
    for n in range(args.partidas):
        apertura = APERTURAS[(n // 2) % len(APERTURAS)]
        tareas.append((args.a, args.b, args.tiempo, tb, apertura, n % 2 == 0, n + 1, args.profundidad))

    Path("partidas").mkdir(exist_ok=True)
    limpio = lambda t: re.sub(r"[^\w.-]+", "-", t)  # noqa: E731
    ruta_pgn = Path("partidas") / f"{datetime.now():%Y%m%d-%H%M}_{limpio(args.a)}_vs_{limpio(args.b)}.pgn"
    t0 = time.time()
    total, hechas, ilegales, v, t, d = 0.0, 0, 0, 0, 0, 0
    with ProcessPoolExecutor(max_workers=args.procesos) as ex, ruta_pgn.open("w", encoding="utf-8") as f:
        for r in ex.map(jugar_partida, tareas):
            hechas += 1
            total += r["puntos_a"]
            ilegales += r["ilegal"] is not None
            v += r["puntos_a"] == 1
            d += r["puntos_a"] == 0.5
            t += r["puntos_a"] == 0
            f.write(r["pgn"] + "\n\n")
            f.flush()
            print(f"  partida {hechas:2d}: {r['resultado']:7s} ({r['plies']} plies)  {args.a}: {total}/{hechas}", flush=True)

    p = total / hechas
    print(f"\n{args.a} contra {args.b}: +{v} ={d} -{t}  ->  {100 * p:.1f} % de los puntos")
    if args.b.startswith("sf:"):
        print(f"Elo estimado (escala de Stockfish/CCRL): {elo_estimado(p, int(args.b[3:])):.0f}")
    print(f"Jugadas ilegales: {ilegales}.  Partidas en {ruta_pgn}.  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
