# ajedrez-ml

> **In English:** a small chess engine. Classic alpha-beta search with a PyTorch neural evaluation
> (MLP 768→512→32→32→1) trained on 88 M quiet positions evaluated by Stockfish from the open Lichess
> database. It beats the material-only baseline 70 % and Stockfish limited to 1500 Elo 87.5 % (≈1840 Elo,
> CCRL scale). Trained on an RTX 2060 in about 20 minutes. Results and lessons learned below.

Un motor de ajedrez pequeño: búsqueda alfa-beta clásica con una evaluación que es una red neuronal
entrenada con las evaluaciones de Stockfish de la base abierta de Lichess. El objetivo y los criterios
de aceptación están en [PLAN.md](PLAN.md).

## Jugar

### Con el ratón, en el navegador

```powershell
uv run python -m ajedrez.web
```

Abre el tablero en `http://127.0.0.1:8765`. Se mueve pinchando la pieza y luego la casilla, o arrastrándola,
y al coronar sale un selector. En el panel eliges color y tiempo del motor y empiezas una partida nueva; también
hay deshacer (tecla ←), girar el tablero (tecla G), pedir tablas y abandonar. La partida sigue en el servidor:
si recargas la página, continúa donde estaba. Para cerrarlo, Ctrl+C en la consola.
Opciones: `--puerto`, `--tiempo`, `--red material`, `--no-abrir`.

### En la consola

```powershell
uv run python -m ajedrez.jugar --color blancas --tiempo 5
```

- Jugadas en español (`Cf3`, `Ad3`, `Ta8`, `Dd8`, `Re2`, `O-O`, `e8=D`), en inglés (`Nf3`) o UCI (`g1f3`).
  La `R` es siempre el rey.
- Comandos: `abandono`, `tablas` (el motor solo acepta si va perdiendo), `deshacer`, `salir`.
- `--tiempo` son los segundos por jugada del motor: más tiempo significa más fuerza.
- `--ascii` dibuja el tablero con letras, por si tu consola no muestra las piezas.
- `--red material` juega con la evaluación simple, sin red.
- Las partidas se guardan en `partidas/humano/` en PGN, para analizarlas en Lichess.

## Rehacerlo desde cero

Todo se guarda dentro de esta carpeta. `datos/`, `modelos/`, `herramientas/` y `partidas/` no van a git.

1. **Dependencias:** `uv sync`. Incluye torch con CUDA 13.0 desde el índice oficial de PyTorch.
2. **Stockfish 19:** [releases oficiales](https://github.com/official-stockfish/Stockfish/releases). El
   zip `stockfish-windows-x86-64-universal.zip` se descomprime en `herramientas/stockfish/`.
3. **Datos de Lichess (CC0)** de [database.lichess.org](https://database.lichess.org/):
   - `lichess_db_puzzle.csv.zst` va en `datos/lichess-puzzles/`.
   - De la base de evaluaciones basta con los primeros 8 GB (el fichero entero ocupa 22 GB). A unos
     2,5 MB/s tarda alrededor de una hora:
     ```powershell
     curl.exe -r 0-7999999999 -o datos/lichess-eval/eval_8gb.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst
     ```
4. **Preparar datos:** `uv run python -m ajedrez.preparar_datos`. Tarda unos 40 min con 16 hilos y
   genera unos 88 M de posiciones tranquilas en `datos/entreno8/parte_*`.
5. **Entrenar:** `uv run python -m ajedrez.entrenar --salida modelos/nueva`. Son unos 20 min en una
   RTX 2060, con los datos en RAM (~6 GB). Después se copia `modelos/nueva/red.npz` a `modelos/red.npz`.
6. **Medir:**
   - Tests (CA1): `uv run pytest`
   - Mates en 2 (CA2): `uv run python -m ajedrez.puzzles --red modelos/red.npz`
   - Red contra material en posiciones no vistas (CA4): `uv run python -m ajedrez.validar`
   - Red contra material en partidas (CA5): `uv run python -m ajedrez.match --a red --b material --partidas 50 --tiempo 2`
   - Contra Stockfish 1320 (CA6): `uv run python -m ajedrez.match --a red --b sf:1320 --partidas 40 --tiempo 5`

## Resultados (10-dic-2026, red v4)

| Criterio | Resultado | ¿Cumple? |
|---|---|---|
| CA1 codificación y simetría | 35 tests en verde; la simetría de colores es exacta por construcción | Sí |
| CA2 mates en 2 | 50/50 (con la red y sin ella) | Sí |
| CA3 jugadas ilegales | 0 en más de 400 partidas de prueba | Sí |
| CA4 quién va ganando (\|cp\| > 100, posiciones no vistas) | red 94,0 % frente a material 81,8 % | Sí |
| CA5 red contra material, 2 s/jugada | 70,0 % en 100 partidas (+69 =2 −29) | Sí |
| CA6 contra Stockfish 1320, 5 s/jugada | 93,8 % en 40 partidas (+37 =1 −2), Elo ≈ 1790 (red v3) | Sí |
| CA6 deseable: Stockfish 1500 | 87,5 % en 40 partidas (+35 =0 −5), Elo ≈ 1840 | Sí |
| CA7 jugar en consola | `ajedrez.jugar` | Sí |
| CA8 que te gane la mayoría de 3 partidas | pendiente de que juegues | — |

El Elo estimado está en la escala de motores (CCRL), que no es la de Chess.com ni la de Lichess.

### Lo que se aprendió por el camino
- **Datos tranquilos.** La primera red, entrenada con todas las posiciones, valoraba un caballo en
  unos 24 cp. Muchas posiciones de la base están a mitad de un cambio de piezas, y ahí la evaluación
  no refleja el material. Perdió 0,5–18,5 contra el motor de solo material. Se arregló descartando
  las posiciones con jaque o cuya mejor jugada es una captura o una coronación.
- **Más datos.** Con 20 M de posiciones la red solo empataba con el motor de material (53 % a igual
  profundidad). Con 88 M saca un 70 %.
- **El motor de solo material ya gana a Stockfish 1320.** La búsqueda hace casi todo el trabajo a
  ese nivel; la red se nota contra rivales más fuertes y contra el propio motor de material.
- **El límite ahora es la velocidad de Python.** Generar las jugadas legales cuesta unos 54 µs por
  nodo y evaluar con la red unos 60 µs. El motor llega a profundidad 4–6 en 5 s.

## Cómo funciona

| Módulo | Qué hace |
|---|---|
| `codificacion.py` | Tablero → 768 entradas (12 tipos de pieza × 64 casillas), vistas siempre desde el bando que mueve. |
| `red.py` | MLP 768→512→32→32→1 más un camino lineal que empieza siendo la evaluación clásica, en PyTorch. Su salida es el logit de la probabilidad de ganar. |
| `red_numpy.py` | La misma red en NumPy para jugar sin GPU. Logit / 0,00368 = centipeones. |
| `evaluacion.py` | Material + tablas pieza-casilla: la base de comparación. |
| `busqueda.py` | Alfa-beta con profundización iterativa, quiescencia, tabla de transposición y ordenación de jugadas. |
| `preparar_datos.py` / `entrenar.py` | De las evaluaciones de Lichess a `modelos/red.npz`. |
| `match.py` / `puzzles.py` / `validar.py` | Medición (CA2–CA6). |
| `jugar.py` | La consola para jugar. |
| `partida.py` | Estado de una partida humano contra motor; valida todo lo que llega de la página. |
| `web.py` / `tablero.html` | Servidor local (librería estándar, solo 127.0.0.1) y la página del tablero, sin librerías externas. |
