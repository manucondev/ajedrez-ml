"""Evaluaciones de Lichess (.jsonl.zst) -> arrays de entrenamiento.

uv run python -m ajedrez.preparar_datos --entrada datos/lichess-eval/eval_8gb.jsonl.zst

Salida en datos/entreno8/parte_XXX/:
  indices.npy   int16 (N, 32): entradas activas de cada posición (relleno = 768)
  cp.npy        float32 (N,):  eval de Stockfish en centipeones DESDE EL BANDO QUE MUEVE (mate = ±CP_MAX)
Y en datos/entreno8/validacion.txt las primeras posiciones (no usadas al entrenar): fen;cp_bando_que_mueve
Solo posiciones tranquilas (ver es_tranquila). --n cuenta líneas leídas, no posiciones guardadas.
"""

import argparse
import io
import json
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import zstandard

from ajedrez.codificacion import N_ENTRADAS, indices_activos

MAX_PIEZAS = 32
RELLENO = N_ENTRADAS  # índice extra que la red ignora
CP_MAX = 2000


def cp_desde_linea(linea: str) -> tuple[str, float] | None:
    """(fen, cp desde el bando que mueve) usando la evaluación más profunda y su mejor variante."""
    fen, cp, _ = _leer(linea)
    return fen, cp


def _leer(linea: str) -> tuple[str, float, str]:
    """(fen, cp desde el bando que mueve, primera jugada UCI de la mejor variante o '')."""
    d = json.loads(linea)
    ev = max(d["evals"], key=lambda e: e.get("depth", 0))
    pv = ev["pvs"][0]
    if "mate" in pv:
        cp_blancas = CP_MAX if pv["mate"] > 0 else -CP_MAX
    else:
        cp_blancas = max(-CP_MAX, min(CP_MAX, pv["cp"]))
    fen = d["fen"]
    turno_blancas = fen.split()[1] == "w"
    primera = pv.get("line", "").split(" ", 1)[0]
    return fen, float(cp_blancas if turno_blancas else -cp_blancas), primera


def es_tranquila(board: chess.Board, primera: str) -> bool:
    """Sin jaque y con una mejor jugada que no es captura ni coronación."""
    if not primera or board.is_check():
        return False
    m = chess.Move.from_uci(primera)
    return not (board.is_capture(m) or m.promotion)


def _procesar(lineas: list[str]):
    idx = np.full((len(lineas), MAX_PIEZAS), RELLENO, dtype=np.int16)
    cps = np.zeros(len(lineas), dtype=np.float32)
    fens = []
    k = 0
    for linea in lineas:
        try:
            fen, cp, primera = _leer(linea)
            board = chess.Board(fen)
            if not es_tranquila(board, primera):
                continue
            act = indices_activos(board)
        except Exception:
            continue  # línea cortada al final del prefijo o FEN raro
        if len(act) > MAX_PIEZAS:
            continue
        idx[k, : len(act)] = act
        cps[k] = cp
        fens.append(fen)
        k += 1
    return idx[:k], cps[:k], fens


def _trozos(ruta: Path, n: int, saltar: int = 0, tam: int = 20_000):
    with ruta.open("rb") as f:
        lector = zstandard.ZstdDecompressor().stream_reader(f)
        texto = io.TextIOWrapper(lector, encoding="utf-8", errors="replace")
        bloque, total = [], 0
        try:
            for i, linea in enumerate(texto):
                if i < saltar:
                    continue
                bloque.append(linea)
                total += 1
                if len(bloque) == tam:
                    yield bloque
                    bloque = []
                if total >= n:
                    break
        except zstandard.ZstdError:
            pass  # el fichero es un prefijo: el último frame está cortado
        if bloque:
            yield bloque


def _guardar_parte(salida: Path, num: int, idx: list, cps: list) -> int:
    carpeta = salida / f"parte_{num:03d}"
    carpeta.mkdir(parents=True, exist_ok=True)
    np.save(carpeta / "indices.npy", np.concatenate(idx))
    c = np.concatenate(cps)
    np.save(carpeta / "cp.npy", c)
    return len(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="datos/lichess-eval/eval_8gb.jsonl.zst")
    ap.add_argument("--salida", default="datos/entreno8")
    ap.add_argument("--n", type=int, default=10**10, help="líneas a leer como máximo (por defecto, todo el fichero)")
    ap.add_argument("--n-validacion", type=int, default=100_000)
    ap.add_argument("--saltar", type=int, default=0, help="líneas del principio que no se usan")
    ap.add_argument("--por-parte", type=int, default=10_000_000, help="posiciones por carpeta parte_XXX")
    args = ap.parse_args()

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    nv = args.n_validacion
    # Las primeras nv posiciones son la validación (validacion.txt, con FEN); el resto va a
    # carpetas parte_000, parte_001... de --por-parte posiciones, sin FEN, para no llenar la RAM.
    val_fen, val_cp = [], []
    idx_parte, cp_parte, en_parte = [], [], 0
    num_parte, total = 0, 0
    with Pool() as pool:
        trozos = _trozos(Path(args.entrada), args.n, args.saltar)
        for i, (idx, cps, fens) in enumerate(pool.imap(_procesar, trozos)):
            if len(val_fen) < nv:
                k = min(nv - len(val_fen), len(fens))
                val_fen.extend(fens[:k])
                val_cp.extend(cps[:k].tolist())
                idx, cps = idx[k:], cps[k:]
            idx_parte.append(idx)
            cp_parte.append(cps)
            en_parte += len(cps)
            if en_parte >= args.por_parte:
                total += _guardar_parte(salida, num_parte, idx_parte, cp_parte)
                num_parte, idx_parte, cp_parte, en_parte = num_parte + 1, [], [], 0
            if i % 100 == 0:
                print(f"  {total + en_parte:,} posiciones", flush=True)
    if en_parte:
        total += _guardar_parte(salida, num_parte, idx_parte, cp_parte)

    with (salida / "validacion.txt").open("w", encoding="utf-8") as f:
        for fen, c in zip(val_fen, val_cp):
            f.write(f"{fen};{c:.0f}\n")
    print(f"Entrenamiento: {total:,} posiciones en {salida}/parte_*. Validación: {len(val_fen):,}.")


if __name__ == "__main__":
    main()
