"""Módulo de detección y calibración geométrica del tablero de ajedrez para Scorbot.

Reutiliza las utilidades de captura, validación y geometría de `CamTab.py` sin
modificar los archivos existentes. Permite:
- Capturar frames desde la cámara.
- Diagnosticar problemas de iluminación (oscuridad, sobreexposición, bajo contraste).
- Detectar las 4 esquinas del tablero (contornos + validación 8x8 de CamTab y
  respaldo con findChessboardCorners / selección manual interactiva).
- Rectificar la perspectiva a una vista cenital de 512x512 px.
- Dividir el tablero en 64 casillas (a1-h8) y calcular el centro exacto de cada
  casilla tanto en la imagen rectificada como en la imagen original de la cámara.
- Guardar y cargar la calibración (esquinas y matrices de homografía) en JSON.
- Visualizar una ventana de depuración con cuadrícula, centros y etiquetas a1-h8.

Uso independiente:
    python deteccion_tablero.py [--camara 0] [--calibrar] [--manual]
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from CamTab import (
    DeteccionError,
    LADO_TABLERO,
    ROTACIONES_VALIDAS,
    _leer_frame_con_timeout,
    a_gris,
    abrir_camara,
    ajustar_vista,
    cerrar_ventanas,
    dibujar_cuadricula,
    guardar_rotacion_camara,
    leer_rotacion_camara,
    limites_casilla,
    normalizar_rotacion,
    obtener_esquinas_tablero,
    ordenar_esquinas,
    punto_desde_vista,
    rectificar_tablero,
    rotar_frame,
    seleccionar_camara_interactiva,
    seleccionar_esquinas,
    siguiente_rotacion,
    validar_imagen,
    ventana_cerrada,
)

# Archivo por defecto donde se persiste la calibración geométrica del tablero
ARCHIVO_CALIBRACION_DEFAULT = Path(__file__).resolve().parent / "calibracion_tablero.json"

# Columnas y filas en notación algebraica estándar
# Por convención de CamTab.py y partida.py: blancas abajo (fila 7 -> rango '1')
# y negras arriba (fila 0 -> rango '8'), con 'a8' en la esquina superior izquierda.
COLUMNAS_ALGEBRAICAS = ("a", "b", "c", "d", "e", "f", "g", "h")
FILAS_ALGEBRAICAS = ("8", "7", "6", "5", "4", "3", "2", "1")

# Umbrales de diagnóstico de iluminación (escala de grises 0-255)
BRILLO_MINIMO = 35.0
BRILLO_MAXIMO = 230.0
CONTRASTE_MINIMO_STD = 18.0
PORCENTAJE_SATURACION_MAX = 0.35


class CamaraNoDisponibleError(DeteccionError):
    """Error cuando la cámara no se puede abrir o deja de entregar frames."""


class IluminacionPobreError(DeteccionError):
    """Error cuando la imagen presenta iluminación insuficiente, excesiva o sin contraste."""


class TableroNoDetectadoError(DeteccionError):
    """Error cuando no es posible localizar las 4 esquinas del tablero en la imagen."""


def evaluar_iluminacion(imagen: np.ndarray) -> Dict[str, Any]:
    """Analiza brillo, contraste y saturación para diagnosticar la iluminación.

    Retorna un diccionario con las métricas y si la iluminación es aceptable.
    """
    gris = a_gris(imagen)
    brillo_medio = float(np.mean(gris))
    contraste_std = float(np.std(gris))
    fraccion_oscura = float(np.mean(gris < 15))
    fraccion_quemada = float(np.mean(gris > 245))

    problemas = []
    if brillo_medio < BRILLO_MINIMO or fraccion_oscura > PORCENTAJE_SATURACION_MAX:
        problemas.append(
            f"Imagen demasiado oscura (brillo medio: {brillo_medio:.1f}/255). "
            "Aumenta la iluminación sobre el tablero."
        )
    if brillo_medio > BRILLO_MAXIMO or fraccion_quemada > PORCENTAJE_SATURACION_MAX:
        problemas.append(
            f"Imagen sobreexpuesta o con reflejos intensos (brillo medio: {brillo_medio:.1f}/255, "
            f"píxeles saturados: {fraccion_quemada * 100:.1f}%). Evita luz directa o brillos."
        )
    if contraste_std < CONTRASTE_MINIMO_STD:
        problemas.append(
            f"Contraste muy bajo (desviación estándar: {contraste_std:.1f}). "
            "Verifica el enfoque y el contraste entre casillas claras y oscuras."
        )

    return {
        "ok": len(problemas) == 0,
        "brillo_medio": round(brillo_medio, 2),
        "contraste_std": round(contraste_std, 2),
        "fraccion_oscura": round(fraccion_oscura, 4),
        "fraccion_quemada": round(fraccion_quemada, 4),
        "mensaje": " ".join(problemas) if problemas else "Iluminación adecuada.",
    }


def _detectar_con_chessboard_opencv(imagen: np.ndarray) -> Optional[np.ndarray]:
    """Respaldo usando findChessboardCorners (7x7 esquinas internas) en tablero vacío.

    Si detecta las 49 intersecciones internas (1..7, 1..7), calcula la homografía
    para extrapolar con precisión subpíxel las 4 esquinas exteriores (0..8, 0..8).
    """
    gris = a_gris(imagen)
    patron_interno = (7, 7)
    encontrado = False
    esquinas_internas = None

    # Intentar primero el detector basado en sectores (más robusto ante ruido)
    if hasattr(cv2, "findChessboardCornersSB"):
        try:
            encontrado, esquinas_internas = cv2.findChessboardCornersSB(
                gris, patron_interno, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE
            )
        except cv2.error:
            encontrado = False

    if not encontrado:
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        encontrado, esquinas_internas = cv2.findChessboardCorners(gris, patron_interno, flags)
        if encontrado and esquinas_internas is not None:
            criterio = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            esquinas_internas = cv2.cornerSubPix(
                gris, esquinas_internas, (5, 5), (-1, -1), criterio
            )

    if not encontrado or esquinas_internas is None:
        return None

    # Coordenadas ideales de las 49 esquinas internas en unidades de casilla (1..7, 1..7)
    pts_origen = np.array(
        [[col, fila] for fila in range(1, 8) for col in range(1, 8)],
        dtype=np.float32,
    )
    pts_imagen = esquinas_internas.reshape(-1, 2).astype(np.float32)

    homografia, _ = cv2.findHomography(pts_origen, pts_imagen, cv2.RANSAC, 3.0)
    if homografia is None or not np.isfinite(homografia).all():
        return None

    # Extrapolar las 4 esquinas exteriores del tablero 8x8: (0,0), (8,0), (8,8), (0,8)
    exteriores_ideales = np.float32([[[0, 0]], [[8, 0]], [[8, 8]], [[0, 8]]])
    exteriores_img = cv2.perspectiveTransform(exteriores_ideales, homografia).reshape(4, 2)

    try:
        return ordenar_esquinas(exteriores_img)
    except DeteccionError:
        return None


class DetectorTablero:
    """Detector modular de tablero de ajedrez con calibración y mapeo algebraico a1-h8."""

    def __init__(
        self,
        fuente_camara: Any = None,
        archivo_calibracion: Path = ARCHIVO_CALIBRACION_DEFAULT,
        lado_tablero: int = LADO_TABLERO,
        blancas_abajo: bool = True,
        rotacion: Optional[int] = None,
    ):
        self.fuente_camara = fuente_camara
        self.archivo_calibracion = Path(archivo_calibracion)
        self.lado_tablero = int(lado_tablero)
        self.blancas_abajo = bool(blancas_abajo)
        self.rotacion = (
            leer_rotacion_camara() if rotacion is None else normalizar_rotacion(rotacion)
        )

        self.cap: Optional[cv2.VideoCapture] = None
        self.esquinas: Optional[np.ndarray] = None
        self.matriz_perspectiva: Optional[np.ndarray] = None
        self.matriz_inversa: Optional[np.ndarray] = None
        self.resolucion_calibrada: Optional[Tuple[int, int]] = None

    def establecer_rotacion(self, grados: int, guardar: bool = True) -> int:
        """Actualiza la rotación de la cámara, invalida esquinas previas y persiste en JSON."""
        nueva = normalizar_rotacion(grados)
        if nueva != self.rotacion:
            self.esquinas = None
            self.matriz_perspectiva = None
            self.matriz_inversa = None
            self.resolucion_calibrada = None
        self.rotacion = nueva
        if guardar:
            guardar_rotacion_camara(nueva)
        return self.rotacion

    def rotar_siguiente(self, guardar: bool = True) -> int:
        """Avanza la rotación +90° en sentido horario y actualiza camara_config.json."""
        return self.establecer_rotacion(siguiente_rotacion(self.rotacion), guardar=guardar)

    # ------------------------------------------------------------------
    # 1. Gestión de cámara y captura (reutilizando CamTab.py)
    # ------------------------------------------------------------------
    def abrir(self) -> cv2.VideoCapture:
        """Abre la cámara reutilizando `abrir_camara` de CamTab.py."""
        if self.cap is not None and self.cap.isOpened():
            return self.cap
        try:
            self.cap = abrir_camara(self.fuente_camara)
            return self.cap
        except DeteccionError as error:
            raise CamaraNoDisponibleError(
                f"Cámara no disponible (fuente={self.fuente_camara!r}): {error}"
            ) from error

    def cerrar(self) -> None:
        """Libera la cámara y cierra las ventanas de OpenCV."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        cerrar_ventanas()

    def capturar(self) -> np.ndarray:
        """Captura, valida y aplica la rotación configurada al fotograma de la cámara."""
        cap = self.abrir()
        frame = _leer_frame_con_timeout(cap, timeout=2.0)
        if frame is None:
            raise CamaraNoDisponibleError(
                "Error de captura: la cámara está conectada pero no entregó imagen."
            )
        try:
            validar_imagen(frame)
            return rotar_frame(frame, self.rotacion)
        except DeteccionError as error:
            raise CamaraNoDisponibleError(f"Frame inválido recibido de la cámara: {error}") from error

    # ------------------------------------------------------------------
    # 2. Detección de esquinas y matrices de perspectiva
    # ------------------------------------------------------------------
    def _actualizar_matrices(
        self, esquinas: np.ndarray, forma_imagen: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """Ordena las 4 esquinas y actualiza las matrices de homografía directa e inversa."""
        puntos = ordenar_esquinas(esquinas)
        extremo = float(self.lado_tablero - 1)
        destino = np.float32([[0, 0], [extremo, 0], [extremo, extremo], [0, extremo]])

        matriz = cv2.getPerspectiveTransform(puntos, destino)
        matriz_inv = cv2.getPerspectiveTransform(destino, puntos)
        if not np.isfinite(matriz).all() or abs(np.linalg.det(matriz)) < 1e-10:
            raise TableroNoDetectadoError("Perspectiva degenerada al calcular homografía.")

        self.esquinas = puntos
        self.matriz_perspectiva = matriz
        self.matriz_inversa = matriz_inv
        if forma_imagen is not None:
            self.resolucion_calibrada = (int(forma_imagen[1]), int(forma_imagen[0]))
        return puntos

    def detectar(
        self,
        imagen: np.ndarray,
        verificar_iluminacion: bool = True,
        usar_calibracion_previa: bool = False,
    ) -> np.ndarray:
        """Detecta las 4 esquinas exteriores del tablero en la imagen dada.

        Orden de las esquinas devueltas:
            [superior-izquierda (a8), superior-derecha (h8),
             inferior-derecha (h1), inferior-izquierda (a1)]
        """
        validar_imagen(imagen)
        alto, ancho = imagen.shape[:2]

        # Si ya hay calibración activa y se solicita reutilizarla (cámara fija)
        if usar_calibracion_previa and self.esquinas is not None:
            esquinas_ajustadas = self._ajustar_esquinas_a_resolucion(self.esquinas, ancho, alto)
            return self._actualizar_matrices(esquinas_ajustadas, (alto, ancho))

        diagnostico_luz = evaluar_iluminacion(imagen)

        # Método 1: Detector geométrico + validación 8x8 de CamTab.py (funciona con piezas)
        try:
            puntos = obtener_esquinas_tablero(imagen)
            return self._actualizar_matrices(puntos, (alto, ancho))
        except DeteccionError:
            pass

        # Método 2: Respaldo con findChessboardCorners (ideal cuando el tablero está vacío)
        puntos_cb = _detectar_con_chessboard_opencv(imagen)
        if puntos_cb is not None:
            try:
                return self._actualizar_matrices(puntos_cb, (alto, ancho))
            except DeteccionError:
                pass

        # Si falló la detección y la iluminación era deficiente, informar la causa luminosa
        if verificar_iluminacion and not diagnostico_luz["ok"]:
            raise IluminacionPobreError(
                f"No se detectó el tablero debido a mala iluminación: {diagnostico_luz['mensaje']}"
            )

        raise TableroNoDetectadoError(
            "Tablero no detectado: no se encontraron las 4 esquinas de la cuadrícula 8x8. "
            "Verifica que el tablero esté completo dentro del encuadre o usa la calibración manual (tecla M)."
        )

    def _ajustar_esquinas_a_resolucion(
        self, esquinas: np.ndarray, ancho_actual: int, alto_actual: int
    ) -> np.ndarray:
        """Reescala las esquinas calibradas si la resolución del frame cambió."""
        puntos = np.asarray(esquinas, dtype=np.float32).reshape(4, 2)
        if self.resolucion_calibrada is None:
            return puntos
        ancho_cal, alto_cal = self.resolucion_calibrada
        if (ancho_cal, alto_cal) == (ancho_actual, alto_actual) or ancho_cal <= 1 or alto_cal <= 1:
            return puntos
        escala = np.float32(
            [(ancho_actual - 1) / (ancho_cal - 1), (alto_actual - 1) / (alto_cal - 1)]
        )
        return puntos * escala

    # ------------------------------------------------------------------
    # 3. Corrección de perspectiva (vista cenital)
    # ------------------------------------------------------------------
    def rectificar(
        self, imagen: np.ndarray, esquinas: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Aplica corrección de perspectiva para obtener una vista cenital del tablero."""
        validar_imagen(imagen)
        puntos = esquinas if esquinas is not None else self.esquinas
        if puntos is None:
            puntos = self.detectar(imagen)
        else:
            puntos = self._actualizar_matrices(puntos, imagen.shape[:2])

        if self.lado_tablero == LADO_TABLERO:
            return rectificar_tablero(imagen, puntos)
        return cv2.warpPerspective(
            imagen, self.matriz_perspectiva, (self.lado_tablero, self.lado_tablero)
        )

    def capturar_y_rectificar(
        self, usar_calibracion_previa: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Captura un fotograma, detecta o reutiliza esquinas y retorna (frame, tablero_rect, esquinas)."""
        frame = self.capturar()
        esquinas = self.detectar(
            frame,
            verificar_iluminacion=True,
            usar_calibracion_previa=usar_calibracion_previa,
        )
        tablero = self.rectificar(frame, esquinas)
        return frame, tablero, esquinas

    # ------------------------------------------------------------------
    # 4. Cuadrícula 8x8, notación algebraica (a1-h8) y centros de casillas
    # ------------------------------------------------------------------
    def nombre_casilla(self, fila: int, columna: int) -> str:
        """Convierte índices de matriz (fila 0..7, columna 0..7) a notación algebraica."""
        if not (0 <= fila < 8 and 0 <= columna < 8):
            raise ValueError(f"Índices fuera de rango 8x8: fila={fila}, columna={columna}")
        if self.blancas_abajo:
            col_letra = COLUMNAS_ALGEBRAICAS[columna]
            fila_num = FILAS_ALGEBRAICAS[fila]
        else:
            col_letra = COLUMNAS_ALGEBRAICAS[7 - columna]
            fila_num = FILAS_ALGEBRAICAS[7 - fila]
        return f"{col_letra}{fila_num}"

    def obtener_casillas(
        self, esquinas: Optional[np.ndarray] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Divide el tablero en 8x8 y calcula centros y vértices para cada casilla (a1-h8).

        Retorna un diccionario indexado por coordenada algebraica ('a1' .. 'h8'), donde
        cada entrada contiene:
            - 'casilla': str (ej. 'e4')
            - 'fila': int (0..7 en la imagen rectificada, de arriba hacia abajo)
            - 'columna': int (0..7 en la imagen rectificada, de izquierda a derecha)
            - 'centro_rectificado': (x, y) en píxeles dentro de la imagen cenital (512x512)
            - 'centro_original': (x, y) en píxeles dentro de la imagen original de la cámara
            - 'limites_rectificados': (x1, y1, x2, y2) en la imagen rectificada
            - 'vertices_originales': lista de 4 puntos [(x, y), ...] en la imagen original
        """
        if esquinas is not None:
            self._actualizar_matrices(esquinas)
        if self.esquinas is None or self.matriz_inversa is None:
            raise TableroNoDetectadoError(
                "Primero debes detectar o calibrar el tablero antes de obtener las casillas."
            )

        # Imagen sintética de referencia para reutilizar limites_casilla de CamTab.py
        lienzo_ref = np.zeros((self.lado_tablero, self.lado_tablero), dtype=np.uint8)
        casillas: Dict[str, Dict[str, Any]] = {}

        for fila in range(8):
            for columna in range(8):
                coord = self.nombre_casilla(fila, columna)
                x1, y1, x2, y2 = limites_casilla(lienzo_ref, fila, columna)

                # Centro exacto en la imagen rectificada
                cx_rect = (x1 + x2) / 2.0
                cy_rect = (y1 + y2) / 2.0

                # Proyección homográfica inversa hacia la imagen original de la cámara
                pts_rect = np.float32(
                    [
                        [[cx_rect, cy_rect]],
                        [[x1, y1]],
                        [[x2, y1]],
                        [[x2, y2]],
                        [[x1, y2]],
                    ]
                )
                pts_orig = cv2.perspectiveTransform(pts_rect, self.matriz_inversa).reshape(-1, 2)
                cx_orig, cy_orig = float(pts_orig[0, 0]), float(pts_orig[0, 1])
                vertices_orig = [
                    (round(float(px), 2), round(float(py), 2)) for px, py in pts_orig[1:]
                ]

                casillas[coord] = {
                    "casilla": coord,
                    "fila": fila,
                    "columna": columna,
                    "centro_rectificado": (round(cx_rect, 2), round(cy_rect, 2)),
                    "centro_original": (round(cx_orig, 2), round(cy_orig, 2)),
                    "centro_rectificado_px": (int(round(cx_rect)), int(round(cy_rect))),
                    "centro_original_px": (int(round(cx_orig)), int(round(cy_orig))),
                    "limites_rectificados": (x1, y1, x2, y2),
                    "vertices_originales": vertices_orig,
                }

        return casillas

    def obtener_centro_casilla(self, casilla: str) -> Dict[str, Tuple[float, float]]:
        """Devuelve directamente los centros (original y rectificado) de una casilla como 'e4'."""
        clave = casilla.strip().lower()
        casillas = self.obtener_casillas()
        if clave not in casillas:
            raise KeyError(f"Casilla inválida: {casilla!r}. Usa notación algebraica de 'a1' a 'h8'.")
        info = casillas[clave]
        return {
            "centro_original": info["centro_original"],
            "centro_rectificado": info["centro_rectificado"],
            "centro_original_px": info["centro_original_px"],
            "centro_rectificado_px": info["centro_rectificado_px"],
        }

    def casilla_desde_punto_original(self, x: float, y: float) -> Optional[str]:
        """Dado un píxel (x, y) en la imagen original, indica a qué casilla (a1-h8) pertenece."""
        if self.matriz_perspectiva is None:
            return None
        pt = np.float32([[[x, y]]])
        proyectado = cv2.perspectiveTransform(pt, self.matriz_perspectiva).reshape(2)
        rx, ry = float(proyectado[0]), float(proyectado[1])
        if not (0 <= rx < self.lado_tablero and 0 <= ry < self.lado_tablero):
            return None
        columna = min(7, int(rx * 8 // self.lado_tablero))
        fila = min(7, int(ry * 8 // self.lado_tablero))
        return self.nombre_casilla(fila, columna)

    # ------------------------------------------------------------------
    # 5. Calibración y persistencia en JSON
    # ------------------------------------------------------------------
    def guardar_calibracion(self, ruta: Optional[Path] = None) -> Path:
        """Guarda las 4 esquinas y las matrices de transformación en un archivo JSON."""
        if self.esquinas is None or self.matriz_perspectiva is None or self.matriz_inversa is None:
            raise TableroNoDetectadoError("No hay una calibración activa para guardar.")

        destino = Path(ruta) if ruta is not None else self.archivo_calibracion
        datos = {
            "fecha_calibracion": datetime.now().isoformat(timespec="seconds"),
            "lado_tablero": self.lado_tablero,
            "blancas_abajo": self.blancas_abajo,
            "resolucion_calibrada": list(self.resolucion_calibrada)
            if self.resolucion_calibrada
            else None,
            "esquinas": self.esquinas.tolist(),
            "matriz_perspectiva": self.matriz_perspectiva.tolist(),
            "matriz_inversa": self.matriz_inversa.tolist(),
        }
        destino.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
        return destino

    def cargar_calibracion(
        self, ruta: Optional[Path] = None, respetar_orientacion: bool = False
    ) -> np.ndarray:
        """Carga las esquinas y la matriz de transformación desde un archivo JSON."""
        origen = Path(ruta) if ruta is not None else self.archivo_calibracion
        if not origen.exists():
            raise FileNotFoundError(f"No existe el archivo de calibración: {origen}")

        try:
            datos = json.loads(origen.read_text(encoding="utf-8"))
            esquinas = np.asarray(datos["esquinas"], dtype=np.float32)
            if "lado_tablero" in datos:
                self.lado_tablero = int(datos["lado_tablero"])
            if not respetar_orientacion and "blancas_abajo" in datos:
                self.blancas_abajo = bool(datos["blancas_abajo"])
            res = datos.get("resolucion_calibrada")
            forma = (int(res[1]), int(res[0])) if isinstance(res, list) and len(res) == 2 else None
            return self._actualizar_matrices(esquinas, forma)
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as error:
            raise DeteccionError(f"Archivo de calibración corrupto o inválido ({origen}): {error}") from error

    def calibrar(
        self,
        imagen: Optional[np.ndarray] = None,
        manual: bool = False,
        guardar: bool = True,
        ruta: Optional[Path] = None,
    ) -> np.ndarray:
        """Calibra el tablero (automática o manualmente) y guarda el resultado en JSON.

        Si la detección automática falla, abre el selector interactivo de 4 esquinas
        de `CamTab.seleccionar_esquinas`.
        """
        if imagen is None:
            imagen = self.capturar()
        else:
            validar_imagen(imagen)

        alto, ancho = imagen.shape[:2]
        puntos = None

        if not manual:
            try:
                puntos = self.detectar(imagen, verificar_iluminacion=True)
            except DeteccionError as error:
                print(f"[INFO] Detección automática no disponible ({error}). Pasando a selección manual...")

        if puntos is None:
            res_sel = seleccionar_esquinas(
                imagen,
                blancas_abajo=self.blancas_abajo,
                rotacion_inicial=self.rotacion,
                devolver_rotacion=True,
            )
            if res_sel is None:
                raise TableroNoDetectadoError("Calibración cancelada por el usuario.")
            if isinstance(res_sel, tuple):
                seleccion, imagen_rot, nueva_rot = res_sel
                self.rotacion = nueva_rot
                imagen = imagen_rot
                alto, ancho = imagen.shape[:2]
            else:
                seleccion = res_sel
            puntos = self._actualizar_matrices(seleccion, (alto, ancho))

        if guardar:
            archivo = self.guardar_calibracion(ruta)
            print(f"[OK] Calibración guardada en: {archivo}")

        return puntos

    # ------------------------------------------------------------------
    # 6. Visualización y ventana de depuración
    # ------------------------------------------------------------------
    def dibujar_depuracion(
        self,
        imagen: np.ndarray,
        esquinas: Optional[np.ndarray] = None,
        casilla_resaltada: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Genera las vistas de depuración (imagen original anotada y vista cenital rectificada).

        Dibuja:
        - Contorno exterior y las 4 esquinas numeradas.
        - Cuadrícula 8x8 proyectada (reutilizando `dibujar_cuadricula` de CamTab.py).
        - Centro de cada casilla en píxeles y su etiqueta en notación algebraica (a1-h8).
        """
        validar_imagen(imagen)
        puntos = esquinas if esquinas is not None else self.esquinas
        if puntos is None:
            puntos = self.detectar(imagen)
        else:
            puntos = self._actualizar_matrices(puntos, imagen.shape[:2])

        # 1. Vista original con cuadrícula proyectada de CamTab.py
        vista_original = dibujar_cuadricula(imagen, puntos)
        cv2.polylines(vista_original, [np.rint(puntos).astype(np.int32)], True, (0, 255, 255), 2)

        # 2. Vista cenital rectificada con cuadrícula
        tablero_rect = self.rectificar(imagen, puntos)
        ext = self.lado_tablero - 1
        vista_rectificada = dibujar_cuadricula(
            tablero_rect, np.float32([[0, 0], [ext, 0], [ext, ext], [0, ext]])
        )

        casillas = self.obtener_casillas(puntos)

        # Dibujar centros y etiquetas algebraicas en ambas vistas
        for coord, info in casillas.items():
            cx_o, cy_o = info["centro_original_px"]
            cx_r, cy_r = info["centro_rectificado_px"]
            x1, y1, x2, y2 = info["limites_rectificados"]

            es_resaltada = casilla_resaltada is not None and coord == casilla_resaltada.lower()
            color_punto = (0, 0, 255) if es_resaltada else (255, 200, 0)
            color_texto = (0, 255, 255) if es_resaltada else (255, 255, 255)

            # En la imagen original: centro y etiqueta compacta
            cv2.circle(vista_original, (cx_o, cy_o), 4 if es_resaltada else 3, color_punto, -1)
            cv2.putText(
                vista_original,
                coord,
                (cx_o - 10, cy_o - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vista_original,
                coord,
                (cx_o - 10, cy_o - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color_texto,
                1,
                cv2.LINE_AA,
            )

            # En la imagen rectificada: recuadro si está resaltada, centro y etiqueta
            if es_resaltada:
                cv2.rectangle(vista_rectificada, (x1 + 1, y1 + 1), (x2 - 2, y2 - 2), (0, 0, 255), 2)
            cv2.circle(vista_rectificada, (cx_r, cy_r), 3, color_punto, -1)
            cv2.putText(
                vista_rectificada,
                coord,
                (x1 + 4, y1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vista_rectificada,
                coord,
                (x1 + 4, y1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                color_texto,
                1,
                cv2.LINE_AA,
            )

        # Marcar las 4 esquinas exteriores en la imagen original
        etiquetas_esquinas = ("a8", "h8", "h1", "a1") if self.blancas_abajo else ("h1", "a1", "a8", "h8")
        for idx, (pt, etq) in enumerate(zip(puntos, etiquetas_esquinas)):
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(vista_original, (px, py), 6, (0, 0, 255), -1)
            cv2.putText(
                vista_original,
                f"E{idx + 1}({etq})",
                (px + 8, py + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 180, 255),
                1,
                cv2.LINE_AA,
            )

        return vista_original, vista_rectificada


def imprimir_resumen_casillas(casillas: Dict[str, Dict[str, Any]]) -> None:
    """Imprime en consola la tabla de coordenadas en píxeles (original y rectificada) de a1 a h8."""
    print("\n" + "=" * 78)
    print(" COORDENADAS DE CASILLAS (Centro en Imagen Original vs. Imagen Rectificada)")
    print("=" * 78)
    for fila_num in FILAS_ALGEBRAICAS:
        textos_fila = []
        for col_letra in COLUMNAS_ALGEBRAICAS:
            clave = f"{col_letra}{fila_num}"
            if clave in casillas:
                co = casillas[clave]["centro_original_px"]
                cr = casillas[clave]["centro_rectificado_px"]
                textos_fila.append(f"{clave}:O({co[0]:4d},{co[1]:4d}) R({cr[0]:3d},{cr[1]:3d})")
        print(" | ".join(textos_fila[:4]))
        print(" | ".join(textos_fila[4:]))
        print("-" * 78)


def ejecutar_modo_interactivo(
    detector: DetectorTablero,
    forzar_calibracion: bool = False,
    modo_manual_inicial: bool = False,
    ruta_imagen_fija: Optional[str] = None,
) -> None:
    """Ejecuta la ventana de depuración en vivo o sobre una imagen fija."""
    titulo_orig = "DEPURACION: Camara Original (Clic en casilla para inspeccionar)"
    titulo_rect = "DEPURACION: Vista Cenital Rectificada (8x8)"

    # Intentar cargar calibración existente si no se pidió recalibrar
    if not forzar_calibracion and detector.archivo_calibracion.exists():
        try:
            detector.cargar_calibracion()
            print(f"[OK] Calibración previa cargada desde: {detector.archivo_calibracion}")
        except DeteccionError as error:
            print(f"[!] No se pudo cargar la calibración previa: {error}")

    casilla_seleccionada: Optional[str] = None
    ultimo_frame: Optional[np.ndarray] = None
    ultima_vista_orig: Optional[np.ndarray] = None

    def callback_raton(evento: int, x: int, y: int, flags: int, param: Any) -> None:
        nonlocal casilla_seleccionada
        if evento == cv2.EVENT_LBUTTONDOWN and ultima_vista_orig is not None and ultimo_frame is not None:
            try:
                px, py = punto_desde_vista(x, y, ultima_vista_orig, ultimo_frame)
                coord = detector.casilla_desde_punto_original(px, py)
                if coord is not None:
                    casilla_seleccionada = coord
                    info = detector.obtener_casillas()[coord]
                    print(
                        f"[CASILLA {coord.upper()}] "
                        f"Centro Original: {info['centro_original']} px | "
                        f"Centro Rectificado: {info['centro_rectificado']} px"
                    )
            except DeteccionError:
                pass

    print("\nControles en la ventana de depuración:")
    print("  [C] : Detectar / recalibrar automáticamente")
    print("  [M] : Calibrar manualmente marcando las 4 esquinas")
    print("  [R] : Rotar imagen de cámara +90° (guarda en camara_config.json)")
    print("  [G] : Guardar calibración actual en JSON")
    print("  [L] : Cargar calibración desde JSON")
    print("  [I] : Imprimir todas las coordenadas (a1-h8) en consola")
    print("  [Q / ESC] : Salir\n")

    try:
        cv2.namedWindow(titulo_orig, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(titulo_orig, callback_raton)

        primera_iteracion = True
        while True:
            if ruta_imagen_fija:
                frame = cv2.imread(ruta_imagen_fija)
                if frame is None:
                    raise DeteccionError(f"No se pudo leer la imagen: {ruta_imagen_fija}")
                validar_imagen(frame)
                frame = rotar_frame(frame, detector.rotacion)
            else:
                frame = detector.capturar()

            ultimo_frame = frame

            if primera_iteracion and (forzar_calibracion or modo_manual_inicial):
                primera_iteracion = False
                try:
                    detector.calibrar(frame, manual=modo_manual_inicial, guardar=True)
                except DeteccionError as error:
                    print(f"[!] {error}")

            primera_iteracion = False
            diagnostico_luz = evaluar_iluminacion(frame)
            mensaje_estado = ""

            try:
                # Si ya tenemos esquinas calibradas, las reutilizamos; si no, detectamos
                usar_previa = detector.esquinas is not None
                detector.detectar(frame, verificar_iluminacion=True, usar_calibracion_previa=usar_previa)
                vista_orig, vista_rect = detector.dibujar_depuracion(
                    frame, casilla_resaltada=casilla_seleccionada
                )
                mensaje_estado = (
                    f"Tablero OK (Rot:{detector.rotacion}) | C:Auto M:Manual R:Rotar G:Guardar Q:Salir"
                )
                if casilla_seleccionada:
                    info_sel = detector.obtener_casillas()[casilla_seleccionada]
                    mensaje_estado = (
                        f"Casilla {casilla_seleccionada.upper()} -> "
                        f"Orig:{info_sel['centro_original_px']} Rect:{info_sel['centro_rectificado_px']}"
                    )
                cv2.imshow(titulo_rect, vista_rect)
            except DeteccionError as error:
                vista_orig = frame.copy()
                mensaje_estado = f"[!] Rot:{detector.rotacion} | {error}"

            # Mostrar alerta si la iluminación es deficiente
            if not diagnostico_luz["ok"]:
                cv2.putText(
                    vista_orig,
                    f"LUZ: {diagnostico_luz['mensaje'][:85]}",
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 140, 255),
                    2,
                    cv2.LINE_AA,
                )

            ultima_vista_orig = ajustar_vista(vista_orig)
            cv2.putText(
                ultima_vista_orig,
                mensaje_estado[:95],
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 0) if detector.esquinas is not None else (0, 100, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(titulo_orig, ultima_vista_orig)

            tecla = cv2.waitKey(30) & 0xFF
            if tecla in (27, ord("q"), ord("Q")) or ventana_cerrada(titulo_orig):
                break
            if tecla in (ord("c"), ord("C")):
                try:
                    detector.esquinas = None
                    detector.detectar(frame, verificar_iluminacion=True, usar_calibracion_previa=False)
                    ruta_cal = detector.guardar_calibracion()
                    print(f"[OK] Tablero detectado automáticamente y guardado en: {ruta_cal}")
                except DeteccionError as error:
                    print(f"[!] Falló la detección automática: {error}")
            elif tecla in (ord("m"), ord("M")):
                try:
                    detector.calibrar(frame, manual=True, guardar=True)
                except DeteccionError as error:
                    print(f"[!] {error}")
            elif tecla in (ord("r"), ord("R")):
                nueva_rot = detector.rotar_siguiente(guardar=True)
                casilla_seleccionada = None
                print(f"[OK] Rotación cambiada a {nueva_rot}° y guardada en camara_config.json.")
            elif tecla == ord("g"):
                try:
                    ruta = detector.guardar_calibracion()
                    print(f"[OK] Calibración guardada en: {ruta}")
                except DeteccionError as error:
                    print(f"[!] {error}")
            elif tecla == ord("l"):
                try:
                    detector.cargar_calibracion()
                    print(f"[OK] Calibración recargada desde: {detector.archivo_calibracion}")
                except (DeteccionError, FileNotFoundError) as error:
                    print(f"[!] {error}")
            elif tecla == ord("i"):
                try:
                    imprimir_resumen_casillas(detector.obtener_casillas())
                except DeteccionError as error:
                    print(f"[!] {error}")

    finally:
        detector.cerrar()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detección y calibración geométrica del tablero de ajedrez para Scorbot."
    )
    parser.add_argument(
        "--camara",
        help="Índice de cámara USB o URL de stream IP. Si se omite se usa camara_config.json.",
    )
    parser.add_argument(
        "--calibrar",
        action="store_true",
        help="Fuerza una nueva calibración al iniciar y la guarda en JSON.",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Inicia directamente marcando las 4 esquinas con el mouse.",
    )
    parser.add_argument(
        "--archivo-calibracion",
        default=str(ARCHIVO_CALIBRACION_DEFAULT),
        help="Ruta del archivo JSON donde guardar/cargar la calibración.",
    )
    parser.add_argument(
        "--negras-abajo",
        action="store_true",
        help="Invierte la notación algebraica si la cámara ve las negras abajo (a1 arriba-derecha).",
    )
    parser.add_argument(
        "--imagen",
        help="Ruta a una imagen estática opcional para probar sin cámara conectada.",
    )
    parser.add_argument(
        "--seleccionar-camara",
        action="store_true",
        help="Escanea los índices 0-4, muestra cada cámara y guarda la elegida en camara_config.json.",
    )
    parser.add_argument(
        "--rotacion",
        type=int,
        choices=ROTACIONES_VALIDAS,
        help="Rotación de cámara en grados (0, 90, 180, 270); se guarda en camara_config.json.",
    )
    args = parser.parse_args()

    if args.rotacion is not None:
        guardar_rotacion_camara(args.rotacion)

    fuente = (
        int(args.camara)
        if args.camara is not None and args.camara.isdecimal()
        else args.camara
    )
    if args.seleccionar_camara:
        try:
            indice = seleccionar_camara_interactiva()
        except (DeteccionError, EOFError, KeyboardInterrupt) as error:
            print(f"\n[ERROR] {error}")
            return
        if fuente is None:
            fuente = indice
    # Si fuente sigue en None, abrir_camara() lee camara_config.json (sin probar FaceTime/iPhone).
    detector = DetectorTablero(
        fuente_camara=fuente,
        archivo_calibracion=Path(args.archivo_calibracion),
        blancas_abajo=not args.negras_abajo,
        rotacion=args.rotacion,
    )

    try:
        ejecutar_modo_interactivo(
            detector,
            forzar_calibracion=args.calibrar,
            modo_manual_inicial=args.manual,
            ruta_imagen_fija=args.imagen,
        )
    except DeteccionError as error:
        print(f"\n[ERROR] {error}")
    except KeyboardInterrupt:
        print("\n[INFO] Ejecución finalizada por el usuario.")


if __name__ == "__main__":
    main()
