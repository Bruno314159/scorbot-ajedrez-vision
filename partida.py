"""Seguimiento legal de partidas y ciclo Persona vs IA (Humano vs Scorbot)."""

from typing import Any, Dict, Optional, Set, Tuple

import chess

from comunicacion_serial import ControladorScorbot, generar_secuencia_movimiento
from motor_ajedrez import MotorAjedrez

TIPOS = {"p": "PEO", "n": "CAB", "b": "ALF", "r": "TOR", "q": "REI", "k": "REY"}

POSICIONES_PREDEFINIDAS: Dict[str, Dict[str, str]] = {
    "despejado": {
        "nombre": "Prueba despejada (6 piezas separadas)",
        "fen": "8/2r4k/4q3/8/3Q4/8/1K3R2/8 w - - 0 1",
    },
    "final": {
        "nombre": "Final simple (4 piezas: Reyes y Torres)",
        "fen": "8/6k1/3r4/8/8/5R2/2K5/8 w - - 0 1",
    },
    "medio": {
        "nombre": "Medio juego despejado (8 piezas)",
        "fen": "8/6k1/1n1r4/5p2/2P5/4R3/1K4N1/8 w - - 0 1",
    },
}


def validar_fen(fen: str, permitir_terminada: bool = False) -> chess.Board:
    """Valida un string FEN (o clave de POSICIONES_PREDEFINIDAS) y retorna su `chess.Board`."""
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError("El FEN inicial no puede estar vacío.")

    clave = fen.strip().lower()
    fen_real = POSICIONES_PREDEFINIDAS[clave]["fen"] if clave in POSICIONES_PREDEFINIDAS else fen.strip()
    try:
        tablero = chess.Board(fen_real)
    except ValueError as error:
        raise ValueError(f"FEN inválido ({fen!r}): {error}") from error

    if not tablero.is_valid():
        raise ValueError(
            f"La posición FEN no es legal en ajedrez (revisa reyes o jaques): {fen_real!r}"
        )
    if not permitir_terminada and tablero.is_game_over():
        raise ValueError(f"La posición FEN ya corresponde a una partida terminada: {fen_real!r}")
    return tablero


def _casilla_a_img(casilla: int, blancas_abajo: bool = True) -> Tuple[int, int]:
    rango = chess.square_rank(casilla)
    columna = chess.square_file(casilla)
    if blancas_abajo:
        return (7 - rango, columna)
    return (rango, 7 - columna)


def casillas_afectadas_movimiento(
    tablero: chess.Board, movimiento: chess.Move, blancas_abajo: bool = True
) -> Set[Tuple[int, int]]:
    """Devuelve el conjunto de coordenadas (fila_img, col_img) que cambian con `movimiento`."""
    afectadas = {
        _casilla_a_img(movimiento.from_square, blancas_abajo),
        _casilla_a_img(movimiento.to_square, blancas_abajo),
    }
    if tablero.is_en_passant(movimiento):
        casilla_cap = chess.square(
            chess.square_file(movimiento.to_square),
            chess.square_rank(movimiento.from_square),
        )
        afectadas.add(_casilla_a_img(casilla_cap, blancas_abajo))
    elif tablero.is_castling(movimiento):
        fila_rey = chess.square_rank(movimiento.from_square)
        es_corto = chess.square_file(movimiento.to_square) == 6
        col_orig, col_dest = (7, 5) if es_corto else (0, 3)
        afectadas.add(_casilla_a_img(chess.square(col_orig, fila_rey), blancas_abajo))
        afectadas.add(_casilla_a_img(chess.square(col_dest, fila_rey), blancas_abajo))
    return afectadas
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
        fen_inicial: Optional[str] = None,
        tiempo_confirmacion: float = 0.6,
    ):
        self.color_humano = color_humano
        self.color_ia = (not color_humano) if color_humano is not None else None
        if blancas_abajo is None:
            self.blancas_abajo = True if color_humano is None else (color_humano == chess.WHITE)
        else:
            self.blancas_abajo = bool(blancas_abajo)

        self.motor = motor if (motor is not None or color_humano is None) else MotorAjedrez()
        self.controlador_robot = controlador_robot
        self.tiempo_confirmacion = max(0.1, float(tiempo_confirmacion))

        self.tablero = validar_fen(fen_inicial) if fen_inicial else chess.Board()
        self.fen_inicial = self.tablero.fen()
        self.historial = []
        self.iniciada = False
        if fen_inicial:
            self.estado = (
                f"Coloca la posicion personalizada ({len(self.tablero.piece_map())} piezas) "
                "y retira las manos."
            )
        else:
            self.estado = "Coloca la posicion inicial y retira las manos."
        self.ultimo_movimiento = None
        self.ultima_jugada_humano_corta: Optional[str] = None
        self.ultima_jugada_ia_corta: Optional[str] = None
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
        # Tres muestras durante >= tiempo_confirmacion rechazan impulsos aislados.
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
        return self.muestras >= 3 and ahora - self.desde >= self.tiempo_confirmacion

    def progreso_confirmacion(self, ahora: float) -> Tuple[float, Optional[str]]:
        """Devuelve (progreso 0..1, candidato) de la estabilización actual para el HUD."""
        if (
            self.candidato is None
            or self.ultima_muestra is None
            or (ahora - self.ultima_muestra) > 1.0
        ):
            return (0.0, None)
        progreso = (ahora - self.desde) / self.tiempo_confirmacion
        return (min(1.0, max(0.0, progreso)), self.candidato)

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

    def deducir_jugada_por_diferencia(
        self,
        matriz_actual,
        puntajes_diff=None,
        umbral_diff: float = 18.0,
    ) -> Tuple[str, Any, str]:
        """Deduce una jugada legal combinando reconocimiento de piezas y diferencias entre frames."""
        if matriz_actual is not None:
            if len(matriz_actual) != 8 or any(len(fila) != 8 for fila in matriz_actual):
                return ("invalida", None, "Observación inválida (no tiene formato 8x8).")
            res, dato, msg = self.deducir_jugada(matriz_actual)
            if res == "jugada":
                return (res, dato, msg)
            if res == "sin_cambio":
                if puntajes_diff is None or not any(
                    float(puntajes_diff[f][c]) >= umbral_diff
                    for f in range(8)
                    for c in range(8)
                ):
                    return (res, dato, msg)
        elif puntajes_diff is None:
            return ("invalida", None, "Se requiere matriz o mapa de diferencias 8x8.")

        if self.tablero.is_game_over():
            return ("sin_cambio", None, "La partida ya terminó.")

        cambiadas: Optional[Set[Tuple[int, int]]] = None
        if puntajes_diff is not None:
            if len(puntajes_diff) != 8 or any(len(fila) != 8 for fila in puntajes_diff):
                return ("invalida", None, "Mapa de diferencias inválido (no tiene formato 8x8).")
            cambiadas = {
                (f, c)
                for f in range(8)
                for c in range(8)
                if float(puntajes_diff[f][c]) >= umbral_diff
            }
            if not cambiadas and matriz_actual is None:
                return ("sin_cambio", None, "No se detectaron diferencias entre frames.")

        def _ok_occ(siguiente_mat, afectadas) -> bool:
            if matriz_actual is None:
                return True
            for f in range(8):
                for c in range(8):
                    val = matriz_actual[f][c]
                    esp = siguiente_mat[f][c]
                    if bool(val) != bool(esp):
                        return False
                    if (f, c) not in afectadas and val not in ("", "?") and val != esp:
                        return False
            return True

        def _ok_diff(afectadas) -> bool:
            if cambiadas is None:
                return True
            if afectadas == cambiadas:
                return True
            if afectadas.issubset(cambiadas) and len(cambiadas) > len(afectadas):
                ordenadas = sorted(
                    ((float(puntajes_diff[f][c]), (f, c)) for f in range(8) for c in range(8)),
                    key=lambda item: item[0],
                    reverse=True,
                )
                top_n = {coord for _, coord in ordenadas[: len(afectadas)]}
                if top_n == afectadas:
                    min_af = min(float(puntajes_diff[f][c]) for f, c in afectadas)
                    max_fuera = max(
                        float(puntajes_diff[f][c])
                        for f in range(8)
                        for c in range(8)
                        if (f, c) not in afectadas
                    )
                    return min_af > max_fuera
            return False

        candidatos = []
        legales = list(self.tablero.legal_moves)
        for mov in legales:
            afectadas = casillas_afectadas_movimiento(self.tablero, mov, self.blancas_abajo)
            if not _ok_diff(afectadas):
                continue
            siguiente = self.tablero.copy(stack=False)
            siguiente.push(mov)
            siguiente_mat = matriz_posicion(siguiente, self.blancas_abajo)
            if _ok_occ(siguiente_mat, afectadas):
                candidatos.append(mov)

        if not candidatos and cambiadas is not None:
            for mov in legales:
                afectadas = casillas_afectadas_movimiento(self.tablero, mov, self.blancas_abajo)
                if afectadas == cambiadas:
                    candidatos.append(mov)

        if len(candidatos) > 1 and all(
            m.promotion is not None
            and m.from_square == candidatos[0].from_square
            and m.to_square == candidatos[0].to_square
            for m in candidatos
        ):
            if matriz_actual is not None:
                df, dc = _casilla_a_img(candidatos[0].to_square, self.blancas_abajo)
                obs_dest = matriz_actual[df][dc]
                if obs_dest not in ("", "?"):
                    bando = "_B" if self.tablero.turn == chess.WHITE else "_N"
                    filtrados = [
                        m
                        for m in candidatos
                        if TIPOS[chess.piece_symbol(m.promotion)] + bando == obs_dest
                    ]
                    if filtrados:
                        candidatos = filtrados
            if len(candidatos) > 1:
                reinas = [m for m in candidatos if m.promotion == chess.QUEEN]
                if reinas:
                    candidatos = [reinas[0]]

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
        corta = f"{origen}->{destino}"
        if es_ia:
            self.ultima_jugada_ia_corta = corta
        else:
            self.ultima_jugada_humano_corta = corta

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

    def registrar_jugada_humana_desde_matriz(
        self, matriz, puntajes_diff=None
    ) -> Tuple[Optional[str], str]:
        """Deduce, valida y aplica la jugada del humano a partir de una captura única."""
        if self.tablero.is_game_over():
            return None, describir_fin_partida(self.tablero, self.color_humano) or "Partida terminada."
        if self.es_modo_ia and not self.es_turno_humano:
            return None, "Es el turno de la IA."

        if puntajes_diff is not None:
            resultado, dato, mensaje = self.deducir_jugada_por_diferencia(
                matriz, puntajes_diff=puntajes_diff
            )
        else:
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

    def observar(self, matriz, ahora, puntajes_diff=None):
        if matriz is None or len(matriz) != 8 or any(len(fila) != 8 for fila in matriz):
            self.interrumpir()
            self.estado = "Sin observacion valida. Marca el tablero."
            return None

        previa = matriz_posicion(self.tablero, self.blancas_abajo)
        if not self.iniciada:
            if not self._coincide(matriz, previa):
                self.interrumpir()
                self.estado = "Esperando posicion inicial configurada y bien reconocida."
            elif self._estable("inicio", ahora):
                self.iniciada = True
                self.interrumpir()
                if self.es_modo_ia and self.es_turno_ia:
                    turno_ia = "Blancas" if self.color_ia == chess.WHITE else "Negras"
                    self.estado = f"Partida lista. Turno inicial de la IA ({turno_ia})..."
                else:
                    turno_txt = "blancas" if self.tablero.turn == chess.WHITE else "negras"
                    self.estado = f"Partida lista. Juegan {turno_txt}."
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

        if puntajes_diff is not None:
            resultado, dato, _ = self.deducir_jugada_por_diferencia(
                matriz, puntajes_diff=puntajes_diff
            )
        else:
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

    def observar_y_responder(
        self, matriz, ahora, puntajes_diff=None
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Observa la jugada humana y, si queda en turno de la IA, ejecuta su respuesta."""
        jugada_humana = self.observar(matriz, ahora, puntajes_diff=puntajes_diff)
        respuesta_ia = None
        if self.iniciada and self.es_turno_ia:
            respuesta_ia = self.ejecutar_turno_ia()
        return jugada_humana, respuesta_ia
