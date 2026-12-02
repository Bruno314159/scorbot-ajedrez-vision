"""Seguimiento legal de partidas y ciclo Persona vs IA (Humano vs Scorbot)."""

from typing import Any, Dict, Optional, Tuple

import chess

from comunicacion_serial import ControladorScorbot, generar_secuencia_movimiento
from motor_ajedrez import MotorAjedrez

TIPOS = {"p": "PEO", "n": "CAB", "b": "ALF", "r": "TOR", "q": "REI", "k": "REY"}
SIMBOLOS_ASCII = {
    "P": "P",
    "N": "C",
    "B": "A",
    "R": "T",
    "Q": "D",
    "K": "R",
    "p": "p",
    "n": "c",
    "b": "a",
    "r": "t",
    "q": "d",
    "k": "r",
}


def matriz_posicion(tablero: chess.Board, blancas_abajo: bool = True) -> Tuple[Tuple[str, ...], ...]:
    """Convierte un `chess.Board` a matriz 8x8 según la orientación física del tablero.

    - `blancas_abajo=True`: `a8` arriba a la izquierda (fila 0, col 0), `h1` abajo a la derecha.
    - `blancas_abajo=False`: `h1` arriba a la izquierda (fila 0, col 0), `a8` abajo a la derecha.
    """
    matriz = [["" for _ in range(8)] for _ in range(8)]
    for casilla, pieza in tablero.piece_map().items():
        rango = chess.square_rank(casilla)
        columna = chess.square_file(casilla)
        if blancas_abajo:
            fila_img, col_img = 7 - rango, columna
        else:
            fila_img, col_img = rango, 7 - columna
        matriz[fila_img][col_img] = TIPOS[pieza.symbol().lower()] + ("_B" if pieza.color else "_N")
    return tuple(tuple(fila) for fila in matriz)


def describir_fin_partida(
    tablero: chess.Board, color_humano: Optional[bool] = None
) -> Optional[str]:
    """Devuelve una descripción legible del fin de partida o `None` si sigue en juego."""
    if not tablero.is_game_over():
        return None

    if tablero.is_checkmate():
        ganador = not tablero.turn
        nombre_ganador = "Blancas" if ganador == chess.WHITE else "Negras"
        resultado = "1-0" if ganador == chess.WHITE else "0-1"
        if color_humano is not None:
            quien = "Humano" if ganador == color_humano else "IA"
            return f"Jaque mate. Ganan las {nombre_ganador} [{quien}] ({resultado})."
        return f"Jaque mate. Ganan las {nombre_ganador} ({resultado})."

    if tablero.is_stalemate():
        return "Tablas por ahogado (1/2-1/2)."
    if tablero.is_insufficient_material():
        return "Tablas por material insuficiente (1/2-1/2)."
    if tablero.is_seventyfive_moves():
        return "Tablas por regla de 75 movimientos (1/2-1/2)."
    if tablero.is_fivefold_repetition():
        return "Tablas por quíntuple repetición (1/2-1/2)."

    fin = tablero.outcome()
    return f"Partida terminada ({fin.result() if fin else '*'})."


def formatear_tablero(
    tablero: chess.Board, blancas_abajo: bool = True, color_humano: Optional[bool] = None
) -> str:
    """Genera una representación ASCII legible del tablero orientada al jugador."""
    filas = range(7, -1, -1) if blancas_abajo else range(0, 8)
    columnas = range(0, 8) if blancas_abajo else range(7, -1, -1)
    cabecera = "    a b c d e f g h" if blancas_abajo else "    h g f e d c b a"
    separador = "  +-----------------+"

    lineas = [cabecera, separador]
    for rank in filas:
        celdas = []
        for file in columnas:
            pieza = tablero.piece_at(chess.square(file, rank))
            celdas.append(pieza.symbol() if pieza is not None else ".")
        lineas.append(f"{rank + 1} | {' '.join(celdas)} | {rank + 1}")
    lineas.append(separador)
    lineas.append(cabecera)

    fin = describir_fin_partida(tablero, color_humano=color_humano)
    if fin:
        lineas.append(f"Estado: {fin}")
    else:
        turno = "Blancas" if tablero.turn == chess.WHITE else "Negras"
        rol = ""
        if color_humano is not None:
            rol = " (Humano)" if tablero.turn == color_humano else " (IA)"
        jaque = " | ¡JAQUE!" if tablero.is_check() else ""
        lineas.append(f"Turno {tablero.fullmove_number}: {turno}{rol}{jaque}")
    return "\n".join(lineas)


class SeguimientoPartida:
    """No cambia el estado por una mano, un levantamiento o un cuadro aislado.

    Soporta tanto observación pasiva (`color_humano=None`) como partidas completas
    Persona vs IA (`color_humano=chess.WHITE` o `chess.BLACK`) con orientación
    automática y ejecución opcional en el Scorbot.
    """

    def __init__(
        self,
        color_humano: Optional[bool] = None,
        blancas_abajo: Optional[bool] = None,
        motor: Optional[MotorAjedrez] = None,
        controlador_robot: Optional[ControladorScorbot] = None,
    ):
        self.color_humano = color_humano
        self.color_ia = (not color_humano) if color_humano is not None else None
        if blancas_abajo is None:
            self.blancas_abajo = True if color_humano is None else (color_humano == chess.WHITE)
        else:
            self.blancas_abajo = bool(blancas_abajo)

        self.motor = motor if (motor is not None or color_humano is None) else MotorAjedrez()
        self.controlador_robot = controlador_robot

        self.tablero = chess.Board()
        self.historial = []
        self.iniciada = False
        self.estado = "Coloca la posicion inicial y retira las manos."
        self.ultimo_movimiento = None
        self.ultima_jugada_ia: Optional[str] = None
        self.ultima_secuencia_acl = []
        self.esperando_tablero_ia = False
        self.interrumpir()

    @property
    def es_modo_ia(self) -> bool:
        return self.color_humano is not None

    @property
    def es_turno_humano(self) -> bool:
        return (
            self.es_modo_ia
            and not self.tablero.is_game_over()
            and self.tablero.turn == self.color_humano
        )

    @property
    def es_turno_ia(self) -> bool:
        return (
            self.es_modo_ia
            and not self.tablero.is_game_over()
            and self.tablero.turn == self.color_ia
        )

    def interrumpir(self):
        """Borra sólo la evidencia pendiente, conservando la partida confirmada."""
        self.candidato = None
        self.desde = 0.0
        self.muestras = 0
        self.ultima_muestra = None

    def _estable(self, candidato, ahora):
        # Tres muestras durante >=0.6s rechazan impulsos aislados. El tiempo
        # real evita que una cámara rápida confirme antes que una lenta.
        # Huecos >1s o timestamps repetidos no cuentan como evidencia continua.
        if self.ultima_muestra is not None and ahora <= self.ultima_muestra:
            return False
        if (
            candidato != self.candidato
            or self.ultima_muestra is None
            or ahora - self.ultima_muestra > 1.0
        ):
            self.candidato, self.desde, self.muestras = candidato, ahora, 0
        self.ultima_muestra = ahora
        self.muestras += 1
        return self.muestras >= 3 and ahora - self.desde >= 0.6

    @staticmethod
    def _coincide(observada, esperada, previa=None):
        desconocidas = 0
        for f in range(8):
            for c in range(8):
                valor = observada[f][c]
                if valor == "?":
                    desconocidas += 1
                    # '?' significa ocupada: no puede sustituir un vacío.
                    # Nunca se infiere identidad en las casillas de la jugada.
                    if not esperada[f][c] or (
                        previa is not None and previa[f][c] != esperada[f][c]
                    ):
                        return False
                elif valor != esperada[f][c]:
                    return False
        # Tolera dos piezas ilegibles SIN cambios (p.ej. un reflejo en a8),
        # manteniendo 62/64 casillas observadas. Más incertidumbre pausa registro.
        return desconocidas <= 2

    def deducir_jugada(self, matriz) -> Tuple[str, Any, str]:
        """Deduce si `matriz` corresponde a una jugada legal única desde el estado actual."""
        if matriz is None or len(matriz) != 8 or any(len(fila) != 8 for fila in matriz):
            return ("invalida", None, "Observación inválida (no tiene formato 8x8).")

        previa = matriz_posicion(self.tablero, self.blancas_abajo)
        if self._coincide(matriz, previa, previa):
            return ("sin_cambio", None, "No se detectaron cambios en el tablero.")

        candidatos = []
        if not self.tablero.is_game_over():
            for movimiento in self.tablero.legal_moves:
                siguiente = self.tablero.copy(stack=False)
                siguiente.push(movimiento)
                if self._coincide(
                    matriz, matriz_posicion(siguiente, self.blancas_abajo), previa
                ):
                    candidatos.append(movimiento)

        if len(candidatos) == 1:
            return ("jugada", candidatos[0], "")
        if len(candidatos) > 1:
            return (
                "ambigua",
                candidatos,
                "Lectura ambigua (varias jugadas legales compatibles). Reintenta la captura.",
            )
        return (
            "ilegal",
            None,
            "Jugada ilegal o lectura inconsistente. Verifica las piezas y reintenta.",
        )

    def aplicar_jugada(self, movimiento: chess.Move, es_ia: bool = False) -> str:
        """Valida y registra una jugada en el tablero interno y el historial."""
        if movimiento not in self.tablero.legal_moves:
            raise ValueError(f"Jugada ilegal: {movimiento.uci()}")

        san = self.tablero.san(movimiento)
        numero = self.tablero.fullmove_number
        lado = "Blancas" if self.tablero.turn else "Negras"
        rol = (" [IA]" if es_ia else " [Humano]") if self.es_modo_ia else ""
        origen = chess.square_name(movimiento.from_square)
        destino = chess.square_name(movimiento.to_square)
        etiqueta = f"{numero}. {lado}{rol}: {origen} -> {destino} ({san})"

        self.tablero.push(movimiento)
        self.historial.append(etiqueta)
        self.ultimo_movimiento = (movimiento.from_square, movimiento.to_square)
        self.interrumpir()

        fin = describir_fin_partida(self.tablero, self.color_humano)
        if fin:
            self.estado = fin
        elif self.tablero.is_check():
            self.estado = f"Registrado: {origen} -> {destino} (Jaque)"
        else:
            self.estado = f"Registrado: {origen} -> {destino}"
        return etiqueta

    def registrar_jugada_humana_desde_matriz(self, matriz) -> Tuple[Optional[str], str]:
        """Deduce, valida y aplica la jugada del humano a partir de una captura única."""
        if self.tablero.is_game_over():
            return None, describir_fin_partida(self.tablero, self.color_humano) or "Partida terminada."
        if self.es_modo_ia and not self.es_turno_humano:
            return None, "Es el turno de la IA."

        resultado, dato, mensaje = self.deducir_jugada(matriz)
        if resultado != "jugada":
            return None, mensaje

        etiqueta = self.aplicar_jugada(dato, es_ia=False)
        self.esperando_tablero_ia = False
        return etiqueta, self.estado

    def ejecutar_turno_ia(self) -> Optional[Dict[str, Any]]:
        """Calcula la jugada de la IA, la ejecuta en el Scorbot/simulación y actualiza estado."""
        if not self.es_turno_ia or self.motor is None:
            return None

        movimiento = self.motor.elegir_jugada(self.tablero)
        if movimiento is None:
            return None

        tablero_antes = self.tablero.copy(stack=False)
        san = tablero_antes.san(movimiento)

        if self.controlador_robot is not None:
            secuencia = self.controlador_robot.ejecutar_movimiento(tablero_antes, movimiento)
        else:
            secuencia = generar_secuencia_movimiento(tablero_antes, movimiento)

        etiqueta = self.aplicar_jugada(movimiento, es_ia=True)
        self.ultima_jugada_ia = etiqueta
        self.ultima_secuencia_acl = secuencia
        self.esperando_tablero_ia = True
        self.interrumpir()

        fin = describir_fin_partida(self.tablero, self.color_humano)
        if fin:
            self.estado = fin
        else:
            turno_h = "blancas" if self.color_humano == chess.WHITE else "negras"
            jaque = " Jaque." if self.tablero.is_check() else ""
            self.estado = f"IA jugo {san}. Tu turno ({turno_h}).{jaque}"

        return {
            "movimiento": movimiento,
            "uci": movimiento.uci(),
            "san": san,
            "etiqueta": etiqueta,
            "secuencia_acl": secuencia,
            "fin_partida": fin,
        }

    def observar(self, matriz, ahora):
        if matriz is None or len(matriz) != 8 or any(len(fila) != 8 for fila in matriz):
            self.interrumpir()
            self.estado = "Sin observacion valida. Marca el tablero."
            return None

        previa = matriz_posicion(self.tablero, self.blancas_abajo)
        if not self.iniciada:
            if not self._coincide(matriz, previa):
                self.interrumpir()
                self.estado = "Esperando posicion inicial completa y bien reconocida."
            elif self._estable("inicio", ahora):
                self.iniciada = True
                self.interrumpir()
                if self.es_modo_ia and self.color_humano == chess.BLACK:
                    self.estado = "Partida lista. Turno inicial de la IA (Blancas)..."
                else:
                    self.estado = "Partida lista. Juegan blancas."
            else:
                self.estado = "Confirmando posicion inicial..."
            return None

        if self.es_modo_ia and self.es_turno_ia:
            self.interrumpir()
            self.estado = "IA calculando su jugada..."
            return None

        if self._coincide(matriz, previa, previa):
            self.interrumpir()
            if self.esperando_tablero_ia:
                self.esperando_tablero_ia = False
            fin = self.tablero.outcome()
            if fin is not None:
                self.estado = (
                    describir_fin_partida(self.tablero, self.color_humano)
                    or f"Partida terminada: {fin.result()}"
                )
            else:
                turno = "blancas" if self.tablero.turn else "negras"
                jaque = " Jaque." if self.tablero.is_check() else ""
                if self.es_modo_ia:
                    self.estado = f"Tu turno ({turno}).{jaque}"
                else:
                    self.estado = f"Juegan {turno}.{jaque}"
            return None

        resultado, dato, _ = self.deducir_jugada(matriz)
        if resultado != "jugada":
            self.interrumpir()
            if self.esperando_tablero_ia:
                self.estado = "Esperando tablero actualizado tras la jugada de la IA..."
            elif resultado == "ambigua":
                self.estado = "Lectura ambigua: verifica las piezas y reintenta."
            else:
                self.estado = "Cambio sin confirmar: retira la mano o revisa el encuadre."
            return None

        movimiento = dato
        if not self._estable(movimiento.uci(), ahora):
            self.estado = (
                f"Confirmando {chess.square_name(movimiento.from_square)} -> "
                f"{chess.square_name(movimiento.to_square)}..."
            )
            return None

        self.esperando_tablero_ia = False
        return self.aplicar_jugada(movimiento, es_ia=False)

    def observar_y_responder(self, matriz, ahora) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Observa la jugada humana y, si queda en turno de la IA, ejecuta su respuesta."""
        jugada_humana = self.observar(matriz, ahora)
        respuesta_ia = None
        if self.iniciada and self.es_turno_ia:
            respuesta_ia = self.ejecutar_turno_ia()
        return jugada_humana, respuesta_ia
