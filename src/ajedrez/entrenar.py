"""Entrena la red con los arrays de preparar_datos.

uv run python -m ajedrez.entrenar
Guarda modelos/red.pt (PyTorch) y modelos/red.npz (para jugar).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ajedrez.red import K_LICHESS, Red


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", nargs="+", default=["datos/entreno8"], help="una o varias carpetas de preparar_datos")
    ap.add_argument("--salida", default="modelos")
    ap.add_argument("--epocas", type=int, default=12)
    ap.add_argument("--lote", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--oculta", type=int, default=512)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    # Se cargan todas las carpetas en un único tensor. Si no caben con holgura en la GPU (6 GB en una
    # RTX 2060) se quedan en la RAM y cada lote se sube a la GPU al usarlo.
    carpetas = []
    for d in map(Path, args.datos):
        carpetas += [d] if (d / "indices.npy").exists() else sorted(d.glob("parte_*"))
    args.datos = carpetas
    partes = [np.load(d / "indices.npy", mmap_mode="r") for d in carpetas]
    n = sum(len(x) for x in partes)
    almacen = dev if n * 32 * 2 < 2.5e9 else torch.device("cpu")
    idx = torch.empty((n, partes[0].shape[1]), dtype=torch.int16)
    cp = torch.empty(n, dtype=torch.float32)
    i = 0
    for d, x in zip(args.datos, partes):
        idx[i : i + len(x)] = torch.from_numpy(np.ascontiguousarray(x))
        cp[i : i + len(x)] = torch.from_numpy(np.load(Path(d) / "cp.npy"))
        i += len(x)
    del partes
    idx, cp = idx.to(almacen), cp.to(almacen)
    objetivo = torch.sigmoid(cp * K_LICHESS)

    perm = torch.randperm(n, device=almacen)
    nv = min(200_000, n // 50)
    val, entreno = perm[:nv], perm[nv:]
    print(f"{len(entreno):,} posiciones de entrenamiento, {nv:,} de control. Datos en {almacen}, red en {dev}")

    red = Red(oculta=args.oculta).to(dev)
    opt = torch.optim.Adam(red.parameters(), lr=args.lr)
    pasos_epoca = len(entreno) // args.lote
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epocas * pasos_epoca)
    perdida = nn.BCEWithLogitsLoss()

    def control() -> float:
        red.eval()
        total = 0.0
        with torch.no_grad():
            for i in range(0, nv, 65536):
                s = val[i : i + 65536]
                total += perdida(red(idx[s].to(dev).long()), objetivo[s].to(dev)).item() * len(s)
        red.train()
        return total / nv

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    mejor = float("inf")
    for ep in range(args.epocas):
        t0 = time.time()
        orden = entreno[torch.randperm(len(entreno), device=almacen)]
        acum, muestras = 0.0, 0
        for p in range(pasos_epoca):
            s = orden[p * args.lote : (p + 1) * args.lote]
            loss = perdida(red(idx[s].to(dev, non_blocking=True).long()), objetivo[s].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if p % 50 == 0:
                acum += loss.item()
                muestras += 1
        v = control()
        print(f"época {ep + 1:2d}: entreno {acum / max(1, muestras):.5f}  control {v:.5f}  ({time.time() - t0:.0f} s)", flush=True)
        if v < mejor:
            mejor = v
            torch.save(red.state_dict(), salida / "red.pt")
            red.exportar(str(salida / "red.npz"))
    print(f"Mejor pérdida de control: {mejor:.5f}. Guardado en {salida}/red.npz")


if __name__ == "__main__":
    main()
