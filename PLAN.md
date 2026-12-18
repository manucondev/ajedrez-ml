# Ajedrez con ML: plan y criterios de aceptación

Estado: **aprobado y hecho (10-dic-2026)**. Falta CA8 (tus partidas). Los resultados y lo que se aprendió están en el [README](README.md#resultados-10-dic-2026-red-v4).

## Contexto
- Rival que hay que batir: Manu, 1000–1400 en partidas rápidas online.
- Hardware: RTX 2060 (6 GB), Xeon E5-2630L v3 (8 núcleos / 16 hilos), 16 GB de RAM y espacio libre en E:.
- Presupuesto: un fin de semana y 0 €.
- Interfaz: mínima. Consola: escribes la jugada (`e4`, `Cf3` o `e2e4`) y ves el tablero en texto. Si sobra tiempo, un modo UCI de unas 40 líneas para usarlo en un GUI gratuito.

## Enfoque
Un motor clásico pequeño cuya evaluación la aprende una red.

1. **Reglas:** `chess`, la librería de Niklas Fiekas que antes se llamaba `python-chess`. Genera las jugadas legales, detecta mates y tablas y lee PGN.
2. **Datos:** la base de evaluaciones de Lichess (`lichess_db_eval.jsonl.zst`, licencia CC0), con millones de posiciones ya evaluadas por Stockfish a gran profundidad. Se lee como flujo y solo se guardan unos 5–10 M de posiciones. No hacen falta partidas enteras ni que nosotros evaluemos nada.
3. **Red (PyTorch, GPU):** un MLP pequeño. La entrada son 768 casillas×pieza más el turno. La salida es la probabilidad de ganar, y la etiqueta es la eval de Stockfish pasada a probabilidad con una sigmoide. Tarda entre 1 y 3 h de GPU, con unos 0,5–2 M de parámetros. Para jugar, la inferencia corre en CPU con NumPy (cada evaluación tarda microsegundos).
4. **Búsqueda:** alfa-beta con profundización iterativa, quiescencia (solo capturas), tabla de transposición y ordenación MVV-LVA. Cada jugada tiene un límite de tiempo.
5. **Base de comparación:** el mismo motor con una evaluación de solo material y tablas pieza-casilla. Sirve para demostrar que la red aporta algo.

Por qué así: en un fin de semana con una 2060, el autoaprendizaje tipo AlphaZero no llega a nada útil. Aprender de evaluaciones ya hechas es lo más barato, y una búsqueda de 3–5 plies encima basta para no regalar piezas, que es lo que decide las partidas a tu nivel.

## Cómo medimos el éxito
- **Partidas contra Stockfish limitado** (`UCI_LimitStrength` + `UCI_Elo`, que en las versiones recientes empieza en 1320; lo comprobaré en la versión instalada). Se juegan 40 partidas con colores alternos, cada una desde una de 20 aperturas variadas, con 5 s por jugada para nuestro motor. Del porcentaje de puntos sale el Elo estimado: `Elo = Elo_SF − 400·log10(1/p − 1)`.
- **Tú contra él:** el criterio de verdad. Los Elo de Stockfish limitado siguen la escala de motores (CCRL), que no coincide con la de Chess.com o Lichess.

## Criterios de aceptación
| # | Criterio | Cómo se comprueba |
|---|---|---|
| CA1 | La codificación tablero→tensor es correcta y simétrica: la misma posición con los colores invertidos da la eval opuesta (con la red entrenada, error < 0,05 en probabilidad). | Tests (TDD) |
| CA2 | La búsqueda encuentra el mate en ≥ 90 % de 50 problemas de mate en 2 del set de puzzles de Lichess (CC0), con ≤ 5 s cada uno. | Test + script |
| CA3 | Nunca juega una jugada ilegal ni se cuelga en las 40 + 50 partidas de prueba. | Registro de partidas |
| CA4 | La red mejora a la base de comparación: en las posiciones de validación (no vistas, \|cp\| > 100) acierta quién va ganando más veces que la evaluación de solo material. | Script de validación |
| CA5 | La red aporta en partidas: el motor con red saca ≥ 60 % contra el motor de solo material en 50 partidas con la misma búsqueda y el mismo tiempo. | Script de match |
| CA6 | **Objetivo obligatorio:** ≥ 55 % de los puntos contra Stockfish `UCI_Elo` 1320 (o el mínimo de la versión) en 40 partidas. **Deseable:** ≥ 50 % contra `UCI_Elo` 1500. | Script de match |
| CA7 | Se puede jugar con un comando: `uv run python -m ajedrez.jugar --color blancas`, con el tablero en consola, jugadas en SAN o UCI, y abandonar o pedir tablas. | Lo pruebas tú |
| CA8 | Juegas al menos 3 partidas contra él y gana la mayoría. Es un criterio informativo: si falla, se sube la profundidad o el tiempo. | Tú |
| CA9 | Es reproducible: hay un comando por etapa (`preparar_datos`, `entrenar`, `match`, `jugar`) y un README que lo explica. | Lectura |

**Hecho** = CA6 obligatorio + CA7 + CA8.

## Lo que hay que instalar o descargar (necesita tu visto bueno)
| Qué | Para qué | Origen (lo verificaré antes de instalar) |
|---|---|---|
| `chess` | Reglas, PGN y control de Stockfish por UCI | PyPI `chess`, repo github.com/niklasf/python-chess |
| `torch` (CUDA) | Entrenar la red | Índice oficial de PyTorch (download.pytorch.org) |
| `numpy` | Inferencia rápida en CPU | PyPI, numpy/numpy |
| `zstandard` | Leer el `.zst` de Lichess como flujo | PyPI, repo indygreg/python-zstandard |
| `pytest` | Tests | PyPI, pytest-dev/pytest |
| Stockfish (binario de Windows) | Rival para medir | github.com/official-stockfish/Stockfish/releases |
| `lichess_db_eval.jsonl.zst` | Datos de entrenamiento | database.lichess.org (varios GB; lo descargaré a E:) |
| `lichess_db_puzzle.csv.zst` | Problemas de mate para CA2 | database.lichess.org (~250 MB) |

## Plan del fin de semana
- **Sábado por la mañana:** montar el proyecto con uv y escribir con TDD la codificación del tablero y la búsqueda alfa-beta con la evaluación de material (CA1, CA2).
- **Sábado por la tarde:** preparar los datos (5–10 M posiciones → `.npy`) y lanzar el entrenamiento por la noche.
- **Domingo:** cargar la red en la búsqueda, CA4–CA6, la consola para jugar (CA7) y tus partidas (CA8).
- **Si CA6 falla:** primero más tiempo por jugada y mejor ordenación de jugadas (lo que más rinde en Python); después más datos o una red algo mayor.

## Interfaz visual (11-dic-2026)
Tablero en el navegador para jugar con el ratón. Se abre con `uv run python -m ajedrez.web`.

**Cómo:** un servidor local con la librería estándar de Python (`http.server`, sin paquetes nuevos) que guarda la partida y ejecuta el motor, y una página HTML con CSS y JavaScript propios, sin librerías externas ni CDN. Las piezas son las SVG que ya trae `python-chess` (`chess.svg.piece`). Las reglas se aplican siempre en el servidor: la página solo propone jugadas y el servidor las valida como cualquier entrada no fiable. El servidor escucha solo en `127.0.0.1`.

| # | Criterio | Cómo se comprueba |
|---|---|---|
| UI1 | Se mueve pinchando la pieza y luego la casilla, o arrastrándola. Al seleccionar una pieza se marcan sus casillas legales. | Navegador |
| UI2 | Coronar abre un selector de dama, torre, alfil o caballo. | Test + navegador |
| UI3 | El servidor rechaza jugadas ilegales, jugadas fuera de turno, peticiones mal formadas y jugadas con la partida terminada, sin cambiar la partida. | Tests |
| UI4 | El motor piensa sin congelar la página, que muestra «pensando…» y bloquea el tablero mientras tanto. | Navegador |
| UI5 | Se ven la última jugada, el jaque, la lista de jugadas en notación española y el resultado final con su motivo (mate, ahogado, repetición, 50 jugadas, material insuficiente, abandono, tablas). | Tests + navegador |
| UI6 | Partida nueva eligiendo color y nivel (tiempo por jugada), deshacer, pedir tablas (misma regla que la consola), abandonar y girar el tablero. | Tests + navegador |
| UI7 | Cada partida terminada se guarda en `partidas/humano/` en PGN, igual que en la consola. | Test |
