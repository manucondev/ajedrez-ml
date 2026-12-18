"""Búsqueda alfa-beta (negamax) con profundización iterativa.

- Quiescencia: al llegar a profundidad 0 sigue mirando capturas para no evaluar a mitad de un cambio.
- Tabla de transposición: recuerda posiciones ya vistas y su mejor jugada.
- Ordenación: jugada de la tabla, capturas MVV-LVA (víctima valiosa con atacante barato),
  jugadas "asesinas" (killers) e historial.
- Extensión de jaque: si el bando que mueve está en jaque se busca una jugada más.

`evaluar(board)` devuelve centipeones desde el bando que mueve.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import chess

MATE = 100_000
INF = 10**9
_VALOR_ORDEN = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
_EXACTO, _COTA_INF, _COTA_SUP = 0, 1, 2

Evaluador = Callable[[chess.Board], float]


def es_mate(puntos: float) -> bool:
    return abs(puntos) >= MATE - 1000


@dataclass
class Resultado:
    jugada: chess.Move | None
    puntos: float
    profundidad: int
    nodos: int
    segundos: float


class _SinTiempo(Exception):
    pass


def _clave(board: chess.Board):
    # Clave interna de python-chess para transposiciones: mucho más rápida que el hash Zobrist.
    return board._transposition_key()


class Buscador:
    def __init__(self, evaluar: Evaluador):
        self.evaluar = evaluar
        self.tt: dict = {}

    # ---------- API ----------
    def buscar(self, board: chess.Board, tiempo: float = 1.0, profundidad_max: int = 64,
               info: Callable[[Resultado], None] | None = None) -> Resultado:
        b = board.copy()
        self.nodos = 0
        self.inicio = time.perf_counter()
        self.limite = INF
        self.killers: dict[int, list[chess.Move]] = {}
        self.historial_jug: dict[tuple[int, int], int] = {}
        if len(self.tt) > 2_000_000:
            self.tt.clear()
        # Claves de las posiciones ya jugadas, para detectar repeticiones.
        self.camino = self._claves_partida(b)

        mejor = Resultado(None, 0, 0, 0, 0.0)
        raiz = list(b.legal_moves)
        if not raiz:
            return mejor
        mejor.jugada = raiz[0]
        for prof in range(1, profundidad_max + 1):
            # La profundidad 1 siempre se completa para tener una jugada razonable.
            self.limite = INF if prof == 1 else self.inicio + tiempo
            try:
                puntos, jugada = self._raiz(b, prof, raiz, mejor.jugada)
            except _SinTiempo:
                break
            mejor = Resultado(jugada, puntos, prof, self.nodos, time.perf_counter() - self.inicio)
            if info:
                info(mejor)
            if es_mate(puntos) and MATE - abs(puntos) <= prof:
                break  # mate encontrado y demostrado a esta profundidad
            if time.perf_counter() - self.inicio > tiempo * 0.55:
                break  # no da tiempo a terminar otra iteración
        mejor.nodos = self.nodos
        mejor.segundos = time.perf_counter() - self.inicio
        return mejor

    # ---------- internos ----------
    def _claves_partida(self, b: chess.Board) -> list:
        copia = b.copy()
        claves = [_clave(copia)]
        while copia.move_stack and len(claves) <= b.halfmove_clock:
            copia.pop()
            claves.append(_clave(copia))
        return list(reversed(claves))

    def _comprobar_tiempo(self):
        self.nodos += 1
        if self.nodos & 1023 == 0 and time.perf_counter() > self.limite:
            raise _SinTiempo

    def _raiz(self, b: chess.Board, prof: int, raiz: list[chess.Move], previa: chess.Move):
        orden = sorted(raiz, key=lambda m: -self._puntuar(b, m, previa, 0))
        alfa, beta = -INF, INF
        mejor_jugada = orden[0]
        for m in orden:
            b.push(m)
            self.camino.append(_clave(b))
            try:
                p = -self._negamax(b, prof - 1, -beta, -alfa, 1)
            finally:
                self.camino.pop()
                b.pop()
            if p > alfa:
                alfa, mejor_jugada = p, m
        self.tt[_clave(b)] = (prof, alfa, _EXACTO, mejor_jugada)
        return alfa, mejor_jugada

    def _es_tablas(self, b: chess.Board) -> bool:
        if b.halfmove_clock >= 100 or b.is_insufficient_material():
            return True
        clave = self.camino[-1]
        # Basta con que la posición ya haya salido una vez (repetición dentro de la búsqueda).
        tope = max(0, len(self.camino) - 1 - b.halfmove_clock)
        for i in range(len(self.camino) - 3, tope - 1, -2):
            if self.camino[i] == clave:
                return True
        return False

    def _negamax(self, b: chess.Board, prof: int, alfa: float, beta: float, ply: int) -> float:
        self._comprobar_tiempo()
        if self._es_tablas(b):
            return 0
        en_jaque = b.is_check()
        if en_jaque:
            prof += 1
        if prof <= 0:
            return self._quiescencia(b, alfa, beta, ply)

        clave = self.camino[-1]
        entrada = self.tt.get(clave)
        jugada_tt = None
        if entrada:
            e_prof, e_puntos, e_tipo, jugada_tt = entrada
            if e_prof >= prof:
                p = self._de_tt(e_puntos, ply)
                if e_tipo == _EXACTO or (e_tipo == _COTA_INF and p >= beta) or (e_tipo == _COTA_SUP and p <= alfa):
                    return p

        jugadas = list(b.legal_moves)
        if not jugadas:
            return -(MATE - ply) if en_jaque else 0

        jugadas.sort(key=lambda m: -self._puntuar(b, m, jugada_tt, ply))
        alfa_original = alfa
        mejor, mejor_jugada = -INF, jugadas[0]
        for m in jugadas:
            captura = b.is_capture(m)
            b.push(m)
            self.camino.append(_clave(b))
            try:
                p = -self._negamax(b, prof - 1, -beta, -alfa, ply + 1)
            finally:
                self.camino.pop()
                b.pop()
            if p > mejor:
                mejor, mejor_jugada = p, m
            if p > alfa:
                alfa = p
            if alfa >= beta:
                if not captura:
                    k = self.killers.setdefault(ply, [])
                    if m not in k:
                        k.insert(0, m)
                        del k[2:]
                    h = (m.from_square, m.to_square)
                    self.historial_jug[h] = self.historial_jug.get(h, 0) + prof * prof
                break

        tipo = _COTA_SUP if mejor <= alfa_original else (_COTA_INF if mejor >= beta else _EXACTO)
        self.tt[clave] = (prof, self._a_tt(mejor, ply), tipo, mejor_jugada)
        return mejor

    def _quiescencia(self, b: chess.Board, alfa: float, beta: float, ply: int) -> float:
        self._comprobar_tiempo()
        quieta = self.evaluar(b)
        if quieta >= beta:
            return quieta
        if quieta > alfa:
            alfa = quieta
        capturas = sorted(b.generate_legal_captures(), key=lambda m: -self._mvv_lva(b, m))
        for m in capturas:
            b.push(m)
            p = -self._quiescencia(b, -beta, -alfa, ply + 1)
            b.pop()
            if p >= beta:
                return p
            if p > alfa:
                alfa = p
        return alfa

    @staticmethod
    def _mvv_lva(b: chess.Board, m: chess.Move) -> int:
        victima = b.piece_type_at(m.to_square) or chess.PAWN  # al paso: la casilla está vacía
        atacante = b.piece_type_at(m.from_square)
        return 10 * _VALOR_ORDEN[victima] - _VALOR_ORDEN[atacante]

    def _puntuar(self, b: chess.Board, m: chess.Move, jugada_tt, ply: int) -> int:
        if m == jugada_tt:
            return 1_000_000
        if b.is_capture(m):
            return 100_000 + self._mvv_lva(b, m)
        if m.promotion:
            return 90_000 + m.promotion
        k = self.killers.get(ply)
        if k and m in k:
            return 80_000 - k.index(m)
        return self.historial_jug.get((m.from_square, m.to_square), 0)

    # Los mates se guardan relativos al nodo para que valgan en cualquier ply.
    @staticmethod
    def _a_tt(p: float, ply: int) -> float:
        if p >= MATE - 1000:
            return p + ply
        if p <= -(MATE - 1000):
            return p - ply
        return p

    @staticmethod
    def _de_tt(p: float, ply: int) -> float:
        if p >= MATE - 1000:
            return p - ply
        if p <= -(MATE - 1000):
            return p + ply
        return p


def buscar(board: chess.Board, evaluar: Evaluador, tiempo: float = 1.0, profundidad_max: int = 64) -> Resultado:
    return Buscador(evaluar).buscar(board, tiempo=tiempo, profundidad_max=profundidad_max)
