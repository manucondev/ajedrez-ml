"""CA4: ¿la red sabe quién va ganando mejor que la evaluación de solo material?

uv run python -m ajedrez.validar [--red modelos/red.npz]
Usa datos/entreno8/validacion.txt (posiciones que la red no ha visto) con |cp| > 100.
"""

import argparse

import chess

from ajedrez.evaluacion import evaluar_material
from ajedrez.red_numpy import EvaluadorRed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--red", default="modelos/red.npz")
    ap.add_argument("--validacion", default="datos/entreno8/validacion.txt")
    ap.add_argument("--umbral", type=float, default=100)
    args = ap.parse_args()

    red = EvaluadorRed(args.red)
    n = ok_red = ok_mat = 0
    err_red = 0.0
    with open(args.validacion, encoding="utf-8") as f:
        for linea in f:
            fen, cp = linea.rsplit(";", 1)
            cp = float(cp)
            if abs(cp) <= args.umbral:
                continue
            b = chess.Board(fen)
            vr = red(b)
            n += 1
            ok_red += (vr > 0) == (cp > 0)
            ok_mat += (evaluar_material(b) > 0) == (cp > 0)
            err_red += abs(max(-1500, min(1500, vr)) - max(-1500, min(1500, cp)))
    print(f"Posiciones con |cp| > {args.umbral:.0f}: {n:,}")
    print(f"  aciertan quién va ganando:  red {100 * ok_red / n:.1f} %   material {100 * ok_mat / n:.1f} %")
    print(f"  error medio de la red: {err_red / n:.0f} cp")
    print("CA4", "CUMPLIDO" if ok_red > ok_mat else "NO cumplido")


if __name__ == "__main__":
    main()
