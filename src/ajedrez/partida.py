"""Estado de una partida humano contra motor, sin interfaz.

La usa el servidor web. Todo lo que llega de fuera (jugadas, color, tiempo) se valida aquí:
la página solo propone, las reglas las decide `python-chess`.
"""

from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

from ajedrez.busqueda import Buscador
from ajedrez.jugar import _a_espanol, _texto_puntos

_MOTIVOS = {
    chess.Termination.CHECKMATE: "jaque mate",
    chess.Termination.STALEMATE: "rey ahogado",
    chess.Termination.INSUFFICIENT_MATERIAL: "material insuficiente",
    chess.Termination.SEVENTYFIVE_MOVES: "regla de las 75 jugadas",
    chess.Termination.FIVEFOLD_REPETITION: "quíntuple repetición",
    chess.Termination.FIFTY_MOVES: "regla de las 50 jugadas",
    chess.Termination.THREEFOLD_REPETITION: "triple repetición",
}
_COLORES = {"blancas": chess.WHITE, "negras": chess.BLACK}
TIEMPO_MAX = 60.0


class JugadaInvalida(ValueError):
    """La petición no se puede aplicar; la partida queda como estaba."""


class Partida:
    def __init__(self, evaluar, nombre_motor: str = "red", tiempo: float = 5.0,
                 color: str = "blancas", carpeta: Path | str = Path("partidas/humano")):
        self.motor = Buscador(evaluar)
        self.nombre_motor = nombre_motor
        self.carpeta = Path(carpeta)
        self.nueva(color, tiempo)

    # ---------- acciones ----------
    def nueva(self, color: str = "blancas", tiempo: float = 5.0):
        if color not in _COLORES:
            raise JugadaInvalida("color desconocido")
        try:
            tiempo = float(tiempo)
        except (TypeError, ValueError):
            raise JugadaInvalida("tiempo no válido") from None
        if not 0.05 <= tiempo <= TIEMPO_MAX:
            raise JugadaInvalida(f"el tiempo debe estar entre 0,05 y {TIEMPO_MAX:g} s")
        self.board = chess.Board()
        self.humano = _COLORES[color]
        self.tiempo = tiempo
        self.final_manual: tuple[str, str] | None = None  # (resultado, motivo) por abandono o tablas
        self.ultima_eval = 0.0
        self.texto_eval = ""
        self._guardada = False
        self.motor.tt.clear()

    def jugar(self, uci) -> chess.Move:
        if self._resultado()[0] is not None:
            raise JugadaInvalida("la partida ha terminado")
        if self.board.turn != self.humano:
            raise JugadaInvalida("no es tu turno")
        if not isinstance(uci, str) or not 4 <= len(uci) <= 5:
            raise JugadaInvalida("jugada mal formada")
        try:
            m = chess.Move.from_uci(uci.lower())
        except ValueError:
            raise JugadaInvalida("jugada mal formada") from None
        if m not in self.board.legal_moves:
            raise JugadaInvalida("jugada ilegal")
        self.board.push(m)
        self._si_termino_guardar()
        return m

    def mover_motor(self) -> chess.Move | None:
        if self._resultado()[0] is not None or self.board.turn == self.humano:
            return None
        r = self.motor.buscar(self.board, tiempo=self.tiempo)
        self.ultima_eval = r.puntos
        self.texto_eval = f"{_texto_puntos(r.puntos)} · profundidad {r.profundidad}"
        self.board.push(r.jugada)
        self._si_termino_guardar()
        return r.jugada

    def deshacer(self):
        """Quita jugadas hasta que vuelva a ser tu turno con una jugada tuya menos."""
        self.final_manual = None
        self._guardada = False
        if self.board.move_stack and self.board.turn != self.humano:
            self.board.pop()  # tu última jugada, sin respuesta todavía
            return
        quitadas = 0
        while self.board.move_stack and quitadas < 2:
            self.board.pop()
            quitadas += 1
        while self.board.move_stack and self.board.turn != self.humano:
            self.board.pop()

    def tablas(self) -> bool:
        """El motor acepta si su última evaluación le es desfavorable, como en la consola."""
        if self._resultado()[0] is not None:
            return False
        if self.ultima_eval < -50:
            self.final_manual = ("1/2-1/2", "tablas de mutuo acuerdo")
            self._si_termino_guardar()
            return True
        return False

    def abandonar(self):
        if self._resultado()[0] is None:
            self.final_manual = ("0-1" if self.humano == chess.WHITE else "1-0", "abandono")
            self._si_termino_guardar()

    # ---------- lectura ----------
    def _resultado(self) -> tuple[str | None, str | None]:
        if self.final_manual:
            return self.final_manual
        o = self.board.outcome(claim_draw=True)
        if o is None:
            return None, None
        return o.result(), _MOTIVOS.get(o.termination, o.termination.name.lower())

    def estado(self) -> dict:
        resultado, motivo = self._resultado()
        b = self.board
        jugadas, tmp = [], chess.Board()
        for m in b.move_stack:
            jugadas.append(_a_espanol(tmp.san(m)))
            tmp.push(m)
        tu_turno = resultado is None and b.turn == self.humano
        ultima = b.move_stack[-1] if b.move_stack else None
        rey = b.king(b.turn) if b.is_check() else None
        return {
            "fen": b.fen(),
            "turno": "w" if b.turn == chess.WHITE else "b",
            "humano": "w" if self.humano == chess.WHITE else "b",
            "legales": [m.uci() for m in b.legal_moves] if tu_turno else [],
            "ultima": [chess.square_name(ultima.from_square), chess.square_name(ultima.to_square)] if ultima else None,
            "jaque": chess.square_name(rey) if rey is not None else None,
            "jugadas": jugadas,
            "resultado": resultado,
            "motivo": motivo,
            "tiempo": self.tiempo,
            "eval": self.texto_eval,
        }

    def _si_termino_guardar(self):
        resultado = self._resultado()[0]
        if resultado is None or self._guardada:
            return
        self._guardada = True
        juego = chess.pgn.Game.from_board(self.board)
        yo, el = "Humano", f"ajedrez-ml ({self.nombre_motor})"
        juego.headers.update({"White": yo if self.humano == chess.WHITE else el,
                              "Black": el if self.humano == chess.WHITE else yo,
                              "Result": resultado, "Date": f"{datetime.now():%Y.%m.%d}"})
        self.carpeta.mkdir(parents=True, exist_ok=True)
        ruta = self.carpeta / f"{datetime.now():%Y%m%d-%H%M%S-%f}.pgn"
        ruta.write_text(str(juego) + "\n", encoding="utf-8")
