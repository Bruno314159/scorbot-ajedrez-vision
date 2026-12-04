"""Motor de ajedrez integrado en Python (Minimax/Negamax + poda Alfa-Beta).

Funciona sin binarios externos usando `python-chess`. Si `stockfish` está
disponible en el sistema (o se pasa su ruta) y `usar_stockfish=True`, lo usa
como motor UCI con respaldo automático al buscador integrado.
"""

import shutil
from typing import Optional

import chess
import chess.engine

PUNTAJE_MATE = 100000

VALOR_PIEZA = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Tablas posicionales pieza-casilla (centipeones) vistas desde las blancas:
# índice 0 = a8 (fila superior), índice 63 = h1 (fila inferior).
PST_PEON = (
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
)

PST_CABALLO = (
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
)

PST_ALFIL = (
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
)

PST_TORRE = (
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
)

PST_DAMA = (
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
)

PST_REY = (
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
)

PST_POR_TIPO = {
    chess.PAWN: PST_PEON,
    chess.KNIGHT: PST_CABALLO,
    chess.BISHOP: PST_ALFIL,
    chess.ROOK: PST_TORRE,
    chess.QUEEN: PST_DAMA,
    chess.KING: PST_REY,
}


class MotorAjedrez:
    """Motor de ajedrez con Stockfish opcional y Negamax/Alfa-Beta integrado."""

    def __init__(
        self,
        profundidad: int = 3,
        usar_stockfish: bool = True,
        ruta_stockfish: Optional[str] = None,
        tiempo_stockfish: float = 0.5,
    ):
        if int(profundidad) < 1:
            raise ValueError("La profundidad del motor debe ser al menos 1.")
        self.profundidad = int(profundidad)
        self.tiempo_stockfish = float(tiempo_stockfish)
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self.nombre_motor = f"Python-AlphaBeta (profundidad {self.profundidad})"

        if usar_stockfish:
            binario = ruta_stockfish or shutil.which("stockfish")
            if binario:
                try:
                    self._engine = chess.engine.SimpleEngine.popen_uci(binario)
                    self.nombre_motor = f"Stockfish ({binario})"
                except Exception:
                    self._engine = None

    def cerrar(self) -> None:
        """Cierra el proceso externo de Stockfish si está activo."""
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def __enter__(self) -> "MotorAjedrez":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cerrar()

    def __del__(self) -> None:
        self.cerrar()

    def evaluar(self, tablero: chess.Board) -> int:
        """Evalúa la posición en centipeones desde la perspectiva de `tablero.turn`."""
        if tablero.is_checkmate():
            return -PUNTAJE_MATE
        if (
            tablero.is_stalemate()
            or tablero.is_insufficient_material()
            or tablero.is_seventyfive_moves()
            or tablero.is_fivefold_repetition()
        ):
            return 0

        puntaje_blancas = 0
        for casilla, pieza in tablero.piece_map().items():
            valor = VALOR_PIEZA[pieza.piece_type]
            tabla = PST_POR_TIPO[pieza.piece_type]
            # Para blancas espejamos con square_mirror (a1->56, a8->0); para negras el índice directo coincide.
            idx = chess.square_mirror(casilla) if pieza.color == chess.WHITE else casilla
            total = valor + tabla[idx]
            if pieza.color == chess.WHITE:
                puntaje_blancas += total
            else:
                puntaje_blancas -= total

        return puntaje_blancas if tablero.turn == chess.WHITE else -puntaje_blancas

    def _puntaje_orden(self, tablero: chess.Board, jugada: chess.Move) -> int:
        """Heurística MVV-LVA + promoción + jaque para acelerar la poda Alfa-Beta."""
        score = 0
        if tablero.is_capture(jugada):
            atacante = tablero.piece_at(jugada.from_square)
            victima = tablero.piece_at(jugada.to_square)
            val_victima = VALOR_PIEZA[victima.piece_type] if victima else VALOR_PIEZA[chess.PAWN]
            val_atacante = VALOR_PIEZA[atacante.piece_type] if atacante else 100
            score += 10 * val_victima - val_atacante + 10000
        if jugada.promotion:
            score += VALOR_PIEZA[jugada.promotion] + 9000
        if tablero.gives_check(jugada):
            score += 500
        return score

    def _ordenar_jugadas(self, tablero: chess.Board, jugadas) -> list[chess.Move]:
        return sorted(jugadas, key=lambda j: self._puntaje_orden(tablero, j), reverse=True)

    def _quiescencia(self, tablero: chess.Board, alfa: int, beta: int, limite: int = 2) -> int:
        """Búsqueda corta de capturas y promociones para evitar errores de horizonte."""
        evaluacion_estatica = self.evaluar(tablero)
        if evaluacion_estatica >= beta:
            return beta
        if alfa < evaluacion_estatica:
            alfa = evaluacion_estatica
        if limite <= 0 or tablero.is_game_over():
            return alfa

        tacticas = [
            j for j in tablero.legal_moves if tablero.is_capture(j) or j.promotion is not None
        ]
        for jugada in self._ordenar_jugadas(tablero, tacticas):
            tablero.push(jugada)
            puntaje = -self._quiescencia(tablero, -beta, -alfa, limite - 1)
            tablero.pop()
            if puntaje >= beta:
                return beta
            if puntaje > alfa:
                alfa = puntaje
        return alfa

    def _negamax(
        self, tablero: chess.Board, profundidad: int, alfa: int, beta: int, ply: int
    ) -> int:
        if tablero.is_checkmate():
            return -PUNTAJE_MATE + ply
        if (
            tablero.is_stalemate()
            or tablero.is_insufficient_material()
            or tablero.is_seventyfive_moves()
            or tablero.is_fivefold_repetition()
            or (ply > 0 and tablero.is_repetition(2))
        ):
            return 0
        if profundidad <= 0:
            return self._quiescencia(tablero, alfa, beta, limite=2)

        mejor = -PUNTAJE_MATE * 2
        for jugada in self._ordenar_jugadas(tablero, tablero.legal_moves):
            tablero.push(jugada)
            puntaje = -self._negamax(tablero, profundidad - 1, -beta, -alfa, ply + 1)
            tablero.pop()
            if puntaje > mejor:
                mejor = puntaje
            if puntaje > alfa:
                alfa = puntaje
            if alfa >= beta:
                break
        return mejor

    def elegir_jugada(self, tablero: chess.Board) -> Optional[chess.Move]:
        """Calcula y devuelve la mejor jugada legal para el turno actual."""
        if tablero.is_game_over():
            return None

        jugadas_legales = list(tablero.legal_moves)
        if not jugadas_legales:
            return None
        if len(jugadas_legales) == 1:
            return jugadas_legales[0]

        if self._engine is not None:
            try:
                resultado = self._engine.play(
                    tablero, chess.engine.Limit(time=self.tiempo_stockfish)
                )
                if resultado.move is not None and resultado.move in tablero.legal_moves:
                    return resultado.move
            except Exception:
                self.cerrar()
                self.nombre_motor = f"Python-AlphaBeta (profundidad {self.profundidad})"

        copia = tablero.copy(stack=True)
        alfa = -PUNTAJE_MATE * 2
        beta = PUNTAJE_MATE * 2
        mejor_jugada = jugadas_legales[0]
        mejor_puntaje = -PUNTAJE_MATE * 2

        for jugada in self._ordenar_jugadas(copia, jugadas_legales):
            copia.push(jugada)
            puntaje = -self._negamax(copia, self.profundidad - 1, -beta, -alfa, 1)
            copia.pop()
            if puntaje > mejor_puntaje:
                mejor_puntaje = puntaje
                mejor_jugada = jugada
            if puntaje > alfa:
                alfa = puntaje

        return mejor_jugada

    def elegir_jugada_desde_fen(self, fen: str) -> Optional[chess.Move]:
        """Construye un tablero desde un string FEN y devuelve la mejor jugada legal."""
        tablero = chess.Board(fen.strip())
        if not tablero.is_valid():
            raise ValueError(f"FEN inválido para elegir jugada: {fen!r}")
        return self.elegir_jugada(tablero)
