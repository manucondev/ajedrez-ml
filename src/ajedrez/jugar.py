"""Juega contra el motor en la consola.

uv run python -m ajedrez.jugar --color blancas --tiempo 5

Jugadas en notación algebraica española (Cf3, Ad3, Ta8, Dd8, Re2, O-O, e8=D), inglesa (Nf3, Bd3, Qd8,
Ke2) o UCI (g1f3). La R es siempre el rey. Comandos: abandono, tablas, deshacer, salir.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

from ajedrez.busqueda import MATE, Buscador, es_mate

COMANDOS = {"abandono": "abandono", "abandonar": "abandono", "tablas": "tablas",
            "deshacer": "deshacer", "atras": "deshacer", "atrás": "deshacer", "salir": "salir"}
_ES_A_EN = {"R": "K", "D": "Q", "T": "R", "A": "B", "C": "N"}


def _traducir(san: str) -> str:
    if san and san[0] in _ES_A_EN:
        san = _ES_A_EN[san[0]] + san[1:]
    if "=" in san:
        i = san.index("=") + 1
        if i < len(san) and san[i] in _ES_A_EN:
            san = san[:i] + _ES_A_EN[san[i]] + san[i + 1 :]
    return san


def interpretar(board: chess.Board, texto: str):
    """Devuelve un chess.Move legal, el nombre de un comando o None si no se entiende."""
    t = texto.strip()
    if t.lower() in COMANDOS:
        return COMANDOS[t.lower()]
    if not t:
        return None
    t = t.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    candidatos = [t]
    if t[0] in "RDTAC" or "=" in t:
        candidatos.insert(0, _traducir(t))  # R = rey: el español tiene preferencia
    for c in candidatos:
        try:
            return board.parse_san(c)
        except ValueError:
            pass
    try:
        m = chess.Move.from_uci(t.lower())
        if m in board.legal_moves:
            return m
    except ValueError:
        pass
    return None


def _a_espanol(san: str) -> str:
    inv = {"K": "R", "Q": "D", "R": "T", "B": "A", "N": "C"}
    s = inv.get(san[0], san[0]) + san[1:] if san[0] in inv else san
    return s.replace("=Q", "=D").replace("=R", "=T").replace("=B", "=A").replace("=N", "=C")


def _texto_puntos(p: float) -> str:
    if es_mate(p):
        n = (MATE - abs(p) + 1) // 2
        return f"mate en {n}" if p > 0 else f"recibe mate en {n}"
    return f"{p / 100:+.2f}"


def _mostrar(board: chess.Board, color_humano: bool, ascii_: bool):
    if ascii_:
        filas = str(board).splitlines()
        if color_humano == chess.BLACK:
            filas = [f[::-1] for f in reversed(filas)]
        print("\n".join(filas))
    else:
        print(board.unicode(borders=True, empty_square="·", orientation=color_humano))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--color", choices=["blancas", "negras"], default="blancas")
    ap.add_argument("--tiempo", type=float, default=5.0, help="segundos por jugada del motor")
    ap.add_argument("--red", default="modelos/red.npz", help="ruta de la red, o 'material' para la evaluación simple")
    ap.add_argument("--ascii", action="store_true", help="tablero con letras si tu consola no muestra las piezas")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.red == "material":
        from ajedrez.evaluacion import evaluar_material as evaluar
    else:
        from ajedrez.red_numpy import cargar_evaluador
        evaluar = cargar_evaluador(args.red)
    motor = Buscador(evaluar)
    humano = chess.WHITE if args.color == "blancas" else chess.BLACK
    board = chess.Board()
    resultado = None
    ultima_eval = 0.0

    print(__doc__)
    while not board.is_game_over(claim_draw=True):
        print()
        _mostrar(board, humano, args.ascii)
        if board.turn == humano:
            texto = input("Tu jugada: ")
            r = interpretar(board, texto)
            if r is None:
                print("No la entiendo o no es legal. Legales:", ", ".join(_a_espanol(board.san(m)) for m in board.legal_moves))
                continue
            if r == "salir":
                break
            if r == "abandono":
                resultado = "0-1" if humano == chess.WHITE else "1-0"
                print("Abandonas. Gana el motor.")
                break
            if r == "tablas":
                if ultima_eval < -50:
                    resultado = "1/2-1/2"
                    print("El motor acepta las tablas.")
                    break
                print("El motor rechaza las tablas.")
                continue
            if r == "deshacer":
                if len(board.move_stack) >= 2:
                    board.pop()
                    board.pop()
                continue
            board.push(r)
        else:
            print("El motor piensa...", end=" ", flush=True)
            res = motor.buscar(board, tiempo=args.tiempo)
            ultima_eval = res.puntos
            print(f"{_a_espanol(board.san(res.jugada))}   (eval {_texto_puntos(res.puntos)}, profundidad {res.profundidad})")
            board.push(res.jugada)

    if resultado is None and board.is_game_over(claim_draw=True):
        o = board.outcome(claim_draw=True)
        resultado = o.result()
        print()
        _mostrar(board, humano, args.ascii)
        motivo = {chess.Termination.CHECKMATE: "jaque mate"}.get(o.termination, o.termination.name.lower())
        print(f"Fin: {resultado} ({motivo})")

    juego = chess.pgn.Game.from_board(board)
    yo, el = "Humano", f"ajedrez-ml ({Path(args.red).stem})"
    juego.headers.update({"White": yo if humano == chess.WHITE else el, "Black": el if humano == chess.WHITE else yo,
                          "Result": resultado or "*", "Date": f"{datetime.now():%Y.%m.%d}"})
    carpeta = Path("partidas/humano")
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{datetime.now():%Y%m%d-%H%M%S}.pgn"
    ruta.write_text(str(juego) + "\n", encoding="utf-8")
    print(f"Partida guardada en {ruta}")


if __name__ == "__main__":
    main()
