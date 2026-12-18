"""CA2: la búsqueda resuelve problemas de mate en 2 del set de puzzles de Lichess (CC0).

uv run python -m ajedrez.puzzles [--n 50] [--tiempo 5] [--red modelos/red.npz]
"""

import argparse
import csv
import io
import random
from pathlib import Path

import chess
import zstandard

from ajedrez.busqueda import MATE, Buscador

RUTA = Path("datos/lichess-puzzles/lichess_db_puzzle.csv.zst")


def cargar_mates(tema: str = "mateIn2", n: int = 50, semilla: int = 1, max_leer: int = 400_000):
    """Devuelve [(id, board, jugadas_solucion)]. La 1.ª jugada del CSV es la del rival y se aplica."""
    candidatos = []
    with RUTA.open("rb") as f:
        lector = zstandard.ZstdDecompressor().stream_reader(f)
        texto = io.TextIOWrapper(lector, encoding="utf-8")
        for i, fila in enumerate(csv.DictReader(texto)):
            if i >= max_leer:
                break
            if tema in fila["Themes"].split():
                candidatos.append(fila)
    random.Random(semilla).shuffle(candidatos)
    salida = []
    for fila in candidatos[:n]:
        b = chess.Board(fila["FEN"])
        jugadas = [chess.Move.from_uci(u) for u in fila["Moves"].split()]
        b.push(jugadas[0])
        salida.append((fila["PuzzleId"], b, jugadas[1:]))
    return salida


def resolver(evaluar, n: int, tiempo: float, tema: str = "mateIn2", plies: int = 3):
    aciertos = 0
    for pid, b, sol in cargar_mates(tema, n):
        r = Buscador(evaluar).buscar(b, tiempo=tiempo)
        ok = r.puntos >= MATE - plies
        aciertos += ok
        if not ok:
            print(f"  fallo {pid}: jugó {b.san(r.jugada)} ({r.puntos}), solución {b.san(sol[0])}")
    return aciertos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--tiempo", type=float, default=5.0)
    ap.add_argument("--red", type=str, default=None, help="usar la red en vez de la evaluación de material")
    args = ap.parse_args()
    if args.red:
        from ajedrez.red_numpy import cargar_evaluador
        evaluar = cargar_evaluador(args.red)
    else:
        from ajedrez.evaluacion import evaluar_material as evaluar
    ok = resolver(evaluar, args.n, args.tiempo)
    print(f"CA2: {ok}/{args.n} mates en 2 encontrados ({100 * ok / args.n:.0f} %, objetivo >= 90 %)")


if __name__ == "__main__":
    main()
