"""Detector calibrado de ajedrez: python CamTab.py [--camara 0 | --camara URL].

Calibrar en posición inicial, blancas abajo y a8 arriba a la izquierda.
Pensado para diagramas y vistas superiores. Las plantillas no garantizan
reconocimiento de piezas físicas con oclusión o cambios de punto de vista.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import chess
import cv2
import numpy as np

from comunicacion_serial import (
    ControladorScorbot,
    guardar_config_pinza,
    leer_config_pinza,
    obtener_puertos,
    resolver_comando_apertura,
)
from motor_ajedrez import MotorAjedrez
from partida import (
    POSICIONES_PREDEFINIDAS,
    SeguimientoPartida,
    describir_fin_partida,
    formatear_tablero,
    matriz_posicion,
    validar_fen,
)

# Geometría: se conservan Canny 30/100 y kernels 5x5 y 3x3 originales.
# No existe un umbral matemáticamente superior en toda cámara/iluminación.
# 512, múltiplo de 8, da 64 píxeles por casilla sin restos de división y
# permite comparar plantillas y bordes a una misma escala.
LADO_TABLERO = 512
UMBRAL_COINCIDENCIA = 0.65
NOMBRES = ('TOR', 'CAB', 'ALF', 'REI', 'REY', 'ALF', 'CAB', 'TOR')
ARCHIVO_CAMARA_CONFIG = Path(__file__).resolve().parent / 'camara_config.json'
ARCHIVO_CALIBRACION_TABLERO = Path(__file__).resolve().parent / 'calibracion_tablero.json'
INDICES_ESCANEO = range(5)
ROTACIONES_VALIDAS = (0, 90, 180, 270)
TIMEOUT_APERTURA = 4.0   # s máximos para que VideoCapture() devuelva (el iPhone puede colgarlo)
TIMEOUT_FRAME = 0.8      # s máximos para recibir el primer frame tras abrir
TIEMPO_CONFIRMACION_VIVO = 1.5
UMBRAL_MOVIMIENTO_VIVO = 12.0
FRACCION_MOVIMIENTO_VIVO = 0.04
PAUSA_TRAS_MOVIMIENTO = 0.5


def limpiar_consola():
    """Limpia la terminal si la salida es interactiva (TTY)."""
    if getattr(sys.stdout, 'isatty', lambda: False)():
        sys.stdout.write('\033[2J\033[H')
        sys.stdout.flush()


def emitir_beep():
    """Emite una señal acústica breve de terminal."""
    sys.stdout.write('\a')
    sys.stdout.flush()


def _inferir_tipo_tablero(fen_inicial):
    """Clasifica el FEN inicial como 'estandar', un preset conocido o 'personalizado'."""
    if not fen_inicial:
        return 'estandar'
    try:
        fen_norm = validar_fen(fen_inicial).fen()
    except ValueError:
        return 'personalizado'
    if fen_norm == chess.STARTING_FEN:
        return 'estandar'
    for clave, info in POSICIONES_PREDEFINIDAS.items():
        if validar_fen(info['fen']).fen() == fen_norm:
            return clave
    return 'personalizado'


def leer_preferencias_partida(ruta=ARCHIVO_CAMARA_CONFIG):
    """Lee las últimas preferencias de partida guardadas en camara_config.json."""
    datos = cargar_config_completa(ruta)
    color = datos.get('color')
    if color not in ('blancas', 'negras'):
        color = None

    modo_robot = datos.get('modo_robot')
    if modo_robot not in ('simulacion', 'scorbot'):
        modo_robot = None

    raw_ap = datos.get('apertura_pinza')
    apertura_pinza = (
        raw_ap
        if isinstance(raw_ap, int) and not isinstance(raw_ap, bool) and 1 <= raw_ap <= 99
        else None
    )

    tipo_tablero = datos.get('tipo_tablero')
    fen = None
    if tipo_tablero == 'estandar':
        fen = None
    elif tipo_tablero in POSICIONES_PREDEFINIDAS:
        fen = POSICIONES_PREDEFINIDAS[tipo_tablero]['fen']
    elif isinstance(datos.get('fen'), str) and datos.get('fen').strip():
        try:
            tablero_fen = validar_fen(datos['fen'])
            if tablero_fen.fen() == chess.STARTING_FEN:
                tipo_tablero = 'estandar'
                fen = None
            else:
                fen = tablero_fen.fen()
                tipo_tablero = _inferir_tipo_tablero(fen)
        except ValueError:
            tipo_tablero = None
            fen = None
    elif tipo_tablero is not None:
        tipo_tablero = None

    return {
        'color': color,
        'modo_robot': modo_robot,
        'apertura_pinza': apertura_pinza,
        'tipo_tablero': tipo_tablero,
        'fen': fen,
        'tiene_preferencias': color is not None and modo_robot is not None,
    }


def guardar_preferencias_partida(
    color,
    modo_robot,
    apertura_pinza,
    tipo_tablero,
    fen=None,
    ruta=ARCHIVO_CAMARA_CONFIG,
):
    """Persiste la configuración activa de partida en camara_config.json."""
    cambios = {
        'color': 'blancas' if color in ('blancas', chess.WHITE, True) else 'negras',
        'modo_robot': 'simulacion' if modo_robot in ('simulacion', True) else 'scorbot',
        'apertura_pinza': apertura_pinza,
        'tipo_tablero': tipo_tablero or 'estandar',
        'fen': fen if tipo_tablero == 'personalizado' and fen else None,
    }
    return guardar_config_completa(cambios, ruta=ruta)


def formatear_encabezado_menu(
    color_humano,
    controlador_robot,
    fen_inicial,
    rotacion=None,
    archivo_calibracion=ARCHIVO_CALIBRACION_TABLERO,
):
    """Genera un resumen compacto de la configuración activa para la terminal."""
    bando = 'Blancas' if color_humano == chess.WHITE else 'Negras'
    hw = (
        'Simulacion'
        if controlador_robot.simulacion
        else f'Scorbot ({controlador_robot.puerto or "USB"})'
    )
    pinza = controlador_robot.comando_abrir_pinza
    tipo_tab = _inferir_tipo_tablero(fen_inicial)
    if tipo_tab == 'estandar':
        tab_txt = 'Estandar (32 piezas)'
    elif tipo_tab in POSICIONES_PREDEFINIDAS:
        tab_txt = f'Preset {tipo_tab}'
    else:
        tab_txt = 'FEN personalizado'
    rot_txt = f'{leer_rotacion_camara() if rotacion is None else normalizar_rotacion(rotacion)}°'
    cal_txt = 'JSON listo' if cargar_calibracion_tablero(archivo_calibracion) is not None else 'Sin calibrar'
    linea = '=' * 72
    return (
        f'{linea}\n'
        f'  SCORBOT AJEDREZ | Humano: {bando} | Robot: {hw} | Pinza: {pinza}\n'
        f'  Tablero: {tab_txt} | Rotacion: {rot_txt} | Esquinas: {cal_txt}\n'
        f'{linea}'
    )


class DeteccionError(ValueError):
    """Imagen o tablero no utilizables; se puede intentar otra captura."""


class Plantillas(dict):
    """Núcleos de piezas junto al umbral de ocupación calibrado."""
    def __init__(
        self,
        umbral_ocupacion,
        piezas_mas_bordes=True,
        blancas_abajo=True,
        fen_inicial=None,
        tablero_referencia=None,
    ):
        super().__init__()
        self.umbral_ocupacion = float(umbral_ocupacion)
        self.piezas_mas_bordes = bool(piezas_mas_bordes)
        self.blancas_abajo = bool(blancas_abajo)
        self.fen_inicial = fen_inicial
        self.tablero_referencia = tablero_referencia
        self.partida_actual = None


def validar_imagen(imagen):
    if (not isinstance(imagen, np.ndarray) or imagen.dtype != np.uint8
            or imagen.ndim not in (2, 3) or imagen.size == 0
            or min(imagen.shape[:2]) < 2
            or (imagen.ndim == 3 and imagen.shape[2] != 3)):
        raise DeteccionError('Se requiere una imagen uint8 no vacía, gris o BGR.')
    return imagen


def a_gris(imagen):
    validar_imagen(imagen)
    return imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)


def recorte_seguro(imagen, x1, y1, x2, y2, minimo=2):
    """Único slicing espacial: limita coordenadas y rechaza recortes vacíos."""
    validar_imagen(imagen)
    if not np.isfinite(np.asarray([x1, y1, x2, y2], dtype=float)).all():
        raise DeteccionError('Coordenadas no finitas.')
    alto, ancho = imagen.shape[:2]
    x1 = int(np.clip(np.floor(x1), 0, ancho))
    x2 = int(np.clip(np.ceil(x2), 0, ancho))
    y1 = int(np.clip(np.floor(y1), 0, alto))
    y2 = int(np.clip(np.ceil(y2), 0, alto))
    if x2-x1 < minimo or y2-y1 < minimo:
        raise DeteccionError('Recorte vacío, invertido o demasiado pequeño.')
    return imagen[y1:y2, x1:x2].copy()


def limites_casilla(imagen, fila, columna):
    validar_imagen(imagen)
    if not (0 <= fila < 8 and 0 <= columna < 8):
        raise DeteccionError('Casilla fuera de la cuadrícula.')
    alto, ancho = imagen.shape[:2]
    # Dividir extremos, no el ancho: incluye los píxeles sobrantes.
    return (columna*ancho//8, fila*alto//8,
            (columna+1)*ancho//8, (fila+1)*alto//8)


def extraer_casilla(imagen, fila, columna):
    return recorte_seguro(imagen, *limites_casilla(imagen, fila, columna))


def nucleo_casilla(casilla, margen=0.20):
    validar_imagen(casilla)
    if not np.isfinite(margen) or not 0 <= margen < 0.5:
        raise DeteccionError('Margen inválido.')
    alto, ancho = casilla.shape[:2]
    mx, my = int(ancho*margen), int(alto*margen)
    return recorte_seguro(casilla, mx, my, ancho-mx, alto-my)


def ordenar_esquinas(puntos):
    puntos = np.asarray(puntos, dtype=np.float32)
    if puntos.size != 8 or not np.isfinite(puntos).all():
        raise DeteccionError('Se necesitan cuatro esquinas finitas.')
    puntos = puntos.reshape(4, 2)
    centro = puntos.mean(axis=0)
    angulos = np.arctan2(puntos[:, 1]-centro[1], puntos[:, 0]-centro[0])
    puntos = puntos[np.argsort(angulos)]
    puntos = np.roll(puntos, -int(np.argmin(puntos.sum(axis=1))), axis=0)
    if (not cv2.isContourConvex(puntos.reshape(4, 1, 2))
            or abs(cv2.contourArea(puntos)) < 64
            or np.min(np.linalg.norm(puntos-np.roll(puntos, 1, axis=0), axis=1)) < 8):
        raise DeteccionError('Cuadrilátero degenerado.')
    return puntos


def rectificar_tablero(imagen, esquinas):
    validar_imagen(imagen)
    puntos = ordenar_esquinas(esquinas)
    alto, ancho = imagen.shape[:2]
    if (np.any(puntos < 0) or np.any(puntos[:, 0] > ancho-1)
            or np.any(puntos[:, 1] > alto-1)):
        raise DeteccionError('Esquinas fuera de la imagen.')
    extremo = LADO_TABLERO-1
    destino = np.float32([[0, 0], [extremo, 0], [extremo, extremo], [0, extremo]])
    matriz = cv2.getPerspectiveTransform(puntos, destino)
    if not np.isfinite(matriz).all() or abs(np.linalg.det(matriz)) < 1e-10:
        raise DeteccionError('Perspectiva degenerada.')
    return cv2.warpPerspective(imagen, matriz, (LADO_TABLERO, LADO_TABLERO))


def puntuacion_cuadricula(tablero):
    """Exige alternancia de fondos y transiciones en las 7 líneas internas."""
    gris = a_gris(tablero)
    fondos = np.zeros((8, 8), dtype=np.float32)
    for fila in range(8):
        for columna in range(8):
            celda = extraer_casilla(gris, fila, columna)
            h, w = celda.shape
            muestras = []
            # Esquinas interiores evitan el centro ocupado por la pieza.
            # La mediana tolera contaminación en menos del 50% de muestras.
            for fy in (0.12, 0.75):
                for fx in (0.12, 0.75):
                    parche = recorte_seguro(celda, fx*w, fy*h, (fx+0.13)*w, (fy+0.13)*h)
                    muestras.append(float(np.median(parche)))
            fondos[fila, columna] = np.median(muestras)
    paridad = np.indices((8, 8)).sum(axis=0) % 2 == 0
    uno, dos = np.median(fondos[paridad]), np.median(fondos[~paridad])
    contraste = float(abs(uno-dos))
    # 15/255 es un mínimo práctico de contraste, no una garantía universal.
    # Frente al área de un contorno, estos criterios miden la cuadrícula real.
    if contraste < 15:
        return 0.0
    clasificacion = (fondos-(uno+dos)/2) * (1 if uno > dos else -1)
    consistencia = float(np.where(paridad, clasificacion > 0, clasificacion < 0).mean())
    if consistencia < 0.85:
        return 0.0
    transiciones = []
    h, w = gris.shape
    # Bandas a aproximadamente ±8% de casilla verifican la fase de la grilla:
    # los márgenes del papel desplazan estas fronteras aunque alternen colores.
    for k in range(1, 8):
        x, y = k*w//8, k*h//8
        dx, dy = max(2, w//100), max(2, h//100)
        izq = recorte_seguro(gris, x-dx-2, 0, x-dx, h).mean(axis=1)
        der = recorte_seguro(gris, x+dx, 0, x+dx+2, h).mean(axis=1)
        arriba = recorte_seguro(gris, 0, y-dy-2, w, y-dy).mean(axis=0)
        abajo = recorte_seguro(gris, 0, y+dy, w, y+dy+2).mean(axis=0)
        transiciones.extend([float(np.median(abs(izq-der))), float(np.median(abs(arriba-abajo)))])
    alineacion = min(1.0, float(np.median(transiciones))/contraste)
    return consistencia*alineacion if alineacion >= 0.5 else 0.0


def _intersectar_rectas(l1, l2):
    """Intersección de dos segmentos/rectas 2D definidos por pares de puntos."""
    (x1, y1), (x2, y2) = l1
    (x3, y3), (x4, y4) = l2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return [px, py]


def _cuadrilatero_por_lados(contorno, eps_factor=0.008):
    """Reconstruye las 4 esquinas intersectando los 4 lados dominantes del casco convexo.

    Es clave cuando un tablero azul/beige sin marco tiene 2 esquinas beige (a8, h1)
    o piezas tapando los vértices: los 4 bordes largos del tablero siguen intactos.
    """
    hull = cv2.convexHull(contorno).reshape(-1, 2).astype(np.float32)
    if len(hull) < 4:
        return None
    perimetro = cv2.arcLength(hull, True)
    poly = cv2.approxPolyDP(hull, eps_factor * perimetro, True).reshape(-1, 2)
    if len(poly) < 4:
        return None

    lados = []
    total = len(poly)
    for i in range(total):
        a, b = poly[i], poly[(i + 1) % total]
        vec = b - a
        longitud = float(np.linalg.norm(vec))
        if longitud > 1e-3:
            lados.append((longitud, a, b, vec / longitud))
    lados.sort(key=lambda item: item[0], reverse=True)

    elegidos = []
    for longitud, a, b, u in lados:
        if any(float(np.dot(u, u0)) > 0.85 for _, _, _, u0 in elegidos):
            continue
        elegidos.append((longitud, a, b, u))
        if len(elegidos) == 4:
            break
    if len(elegidos) < 4:
        return None

    centro = hull.mean(axis=0)
    elegidos.sort(
        key=lambda item: np.arctan2(
            (item[1][1] + item[2][1]) / 2.0 - centro[1],
            (item[1][0] + item[2][0]) / 2.0 - centro[0],
        )
    )
    esquinas = []
    for i in range(4):
        cruce = _intersectar_rectas(
            (elegidos[i][1], elegidos[i][2]),
            (elegidos[(i + 1) % 4][1], elegidos[(i + 1) % 4][2]),
        )
        if cruce is None or not np.isfinite(cruce).all():
            return None
        esquinas.append(cruce)
    return np.asarray(esquinas, dtype=np.float32)


def _agregar_candidatos_contorno(candidatos, contorno, limite=36):
    """Extrae polígonos de 4 vértices, cruce de lados largos y envolvente orientada."""
    if len(candidatos) >= limite:
        return
    for eps_lados in (0.008, 0.015):
        quad = _cuadrilatero_por_lados(contorno, eps_factor=eps_lados)
        if quad is not None:
            candidatos.append(quad)
    perimetro = cv2.arcLength(contorno, True)
    for eps in (0.02, 0.03, 0.04):
        aprox = cv2.approxPolyDP(contorno, eps * perimetro, True)
        if len(aprox) == 4 and cv2.isContourConvex(aprox):
            candidatos.append(aprox.reshape(4, 2))
    casco = cv2.convexHull(contorno)
    perimetro_casco = cv2.arcLength(casco, True)
    for eps in (0.02, 0.03, 0.04):
        aprox_casco = cv2.approxPolyDP(casco, eps * perimetro_casco, True)
        if len(aprox_casco) == 4 and cv2.isContourConvex(aprox_casco):
            candidatos.append(aprox_casco.reshape(4, 2))
    candidatos.append(cv2.boxPoints(cv2.minAreaRect(contorno)))


def _candidatos_por_color_tablero(imagen):
    """Segmenta tableros azul acero / beige sin marco negro mediante HSV y Lab."""
    if imagen.ndim != 3 or imagen.shape[2] != 3:
        return []
    alto, ancho = imagen.shape[:2]
    area_minima = max(128**2, alto * ancho * 0.08)

    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)

    # Casillas azul acero: tono azul-cian en HSV y componente b* frío en Lab (< 122)
    mask_hsv_azul = cv2.inRange(hsv, (85, 22, 30), (138, 255, 235))
    mask_lab_azul = (
        (lab[:, :, 2] <= 121)
        & (hsv[:, :, 1] >= 18)
        & (lab[:, :, 0] >= 30)
        & (lab[:, :, 0] <= 235)
    ).astype(np.uint8) * 255
    mascara_azul = cv2.morphologyEx(
        cv2.bitwise_or(mask_hsv_azul, mask_lab_azul),
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
    )

    # Casillas beige: claras, cálidas moderadas (sin invadir cartón café oscuro)
    mask_hsv_beige = cv2.inRange(hsv, (8, 12, 115), (45, 135, 250))
    mask_lab_beige = (
        (lab[:, :, 0] >= 120)
        & (lab[:, :, 2] >= 131)
        & (lab[:, :, 2] <= 165)
        & (lab[:, :, 1] >= 118)
        & (lab[:, :, 1] <= 142)
    ).astype(np.uint8) * 255
    mascara_beige = cv2.bitwise_and(mask_hsv_beige, mask_lab_beige)

    k_med = max(15, (min(alto, ancho) // 16) | 1)
    k_grande = max(25, (min(alto, ancho) // 10) | 1)
    candidatos = []

    for k_tam in (k_med, k_grande):
        kernel = np.ones((k_tam, k_tam), np.uint8)
        cerrada_azul = cv2.morphologyEx(mascara_azul, cv2.MORPH_CLOSE, kernel)
        contornos, _ = cv2.findContours(cerrada_azul, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contorno in sorted(contornos, key=cv2.contourArea, reverse=True)[:3]:
            if abs(cv2.contourArea(contorno)) < area_minima:
                continue
            mask_cluster = np.zeros((alto, ancho), dtype=np.uint8)
            cv2.drawContours(mask_cluster, [contorno], -1, 255, -1)

            # 1) Cuadrilátero ajustado a los píxeles azules reales sin sesgo de dilatación
            azul_en_cluster = cv2.bitwise_and(mascara_azul, mask_cluster)
            pts_azul = cv2.findNonZero(azul_en_cluster)
            if pts_azul is not None and len(pts_azul) >= 16:
                _agregar_candidatos_contorno(candidatos, pts_azul, limite=30)

            # 2) Bloque completo azul + beige dentro del entorno inmediato del tablero
            roi_tablero = cv2.dilate(mask_cluster, np.ones((k_med, k_med), np.uint8), iterations=1)
            bloque = cv2.bitwise_or(azul_en_cluster, cv2.bitwise_and(mascara_beige, roi_tablero))
            bloque = cv2.morphologyEx(bloque, cv2.MORPH_CLOSE, np.ones((k_med, k_med), np.uint8))
            cont_bloque, _ = cv2.findContours(bloque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cont_bloque:
                mayor = max(cont_bloque, key=cv2.contourArea)
                if abs(cv2.contourArea(mayor)) >= area_minima:
                    _agregar_candidatos_contorno(candidatos, mayor, limite=30)

    # 3) Respaldo cromático genérico contra papel blanco (distancia cromática en Lab)
    croma = np.hypot(
        lab[:, :, 1].astype(np.float32) - 128.0,
        lab[:, :, 2].astype(np.float32) - 128.0,
    )
    mascara_croma = cv2.morphologyEx(
        (croma >= 12.0).astype(np.uint8) * 255,
        cv2.MORPH_CLOSE,
        np.ones((k_med, k_med), np.uint8),
    )
    cont_croma, _ = cv2.findContours(mascara_croma, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contorno in sorted(cont_croma, key=cv2.contourArea, reverse=True)[:3]:
        if abs(cv2.contourArea(contorno)) >= max(128**2, alto * ancho * 0.10):
            _agregar_candidatos_contorno(candidatos, contorno, limite=36)

    recortados = []
    for cand in candidatos:
        pts = np.asarray(cand, dtype=np.float32).reshape(4, 2)
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(ancho - 1))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(alto - 1))
        recortados.append(pts)
    return recortados


def obtener_esquinas_tablero(imagen, bajo_contraste=False):
    gris = a_gris(imagen)
    alto, ancho = gris.shape
    # Al menos 16 píxeles por casilla: ampliar no recupera detalle perdido.
    if min(alto, ancho) < 128:
        raise DeteccionError('Acerca el tablero: imagen demasiado pequeña.')
    suavizado = cv2.GaussianBlur(gris, (5, 5), 0)
    # Segundo intento 10/30: incluye gradientes débiles que 30/100 descarta,
    # por ejemplo casilla clara sobre papel blanco. Es más sensible (también
    # al ruido); sólo se usa si falla el primero y exige la misma prueba 8x8.
    # Su ventaja matemática es recuperar gradientes en [30,100), no una
    # superioridad universal de precisión frente al umbral original.
    inferior, superior = (10, 30) if bajo_contraste else (30, 100)
    bordes = cv2.Canny(suavizado, inferior, superior)
    bordes = cv2.dilate(bordes, np.ones((3, 3), np.uint8), iterations=1)
    contornos, _ = cv2.findContours(bordes, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidatos = []
    for contorno in sorted(contornos, key=cv2.contourArea, reverse=True):
        area = abs(cv2.contourArea(contorno))
        # 10% sustituye 40% para permitir tableros menores dentro del visor;
        # ahora la validación 8x8 rechaza objetos ajenos, no sólo su tamaño.
        if area < max(128**2, alto*ancho*0.10):
            continue
        # Épsilon proporcional al perímetro es invariante ante escala.
        aproximacion = cv2.approxPolyDP(contorno, 0.02*cv2.arcLength(contorno, True), True)
        if len(aproximacion) == 4 and cv2.isContourConvex(aproximacion):
            candidatos.append(aproximacion.reshape(4, 2))
        # Si las casillas blancas se confunden con el papel, el perímetro
        # queda dentado. Su envolvente orientada recupera tableros casi
        # frontales; la validación posterior rechaza envolventes falsas.
        candidatos.append(cv2.boxPoints(cv2.minAreaRect(contorno)))
        if len(candidatos) >= 12:
            break
    if imagen.ndim == 3 and not bajo_contraste:
        candidatos.extend(_candidatos_por_color_tablero(imagen))
    # El visor completo sólo se acepta si TAMBIÉN cumple la validación 8x8.
    candidatos.append(np.float32([[0, 0], [ancho-1, 0], [ancho-1, alto-1], [0, alto-1]]))
    canal_b = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)[:, :, 2] if imagen.ndim == 3 else None
    mejor, mejor_puntaje = None, 0.0
    for candidato in candidatos:
        try:
            puntos = ordenar_esquinas(candidato)
            if np.min(np.linalg.norm(puntos-np.roll(puntos, 1, axis=0), axis=1)) < 128:
                continue
            puntaje = puntuacion_cuadricula(rectificar_tablero(gris, puntos))
            if puntaje == 0.0 and canal_b is not None:
                puntaje = puntuacion_cuadricula(rectificar_tablero(canal_b, puntos))
            if puntaje > mejor_puntaje:
                mejor, mejor_puntaje = puntos, puntaje
        except DeteccionError:
            continue
    if mejor is None:
        if not bajo_contraste:
            return obtener_esquinas_tablero(imagen, bajo_contraste=True)
        raise DeteccionError('No se encontró una cuadrícula 8x8. Ajusta encuadre, enfoque o luz.')
    return mejor


def obtener_coordenadas_tablero(gris):
    """Compatibilidad: rectángulo envolvente; el análisis usa las 4 esquinas."""
    return cv2.boundingRect(obtener_esquinas_tablero(gris))


def preparar_tablero(imagen):
    puntos = obtener_esquinas_tablero(imagen)
    return rectificar_tablero(imagen, puntos), puntos


def ajustar_vista(imagen):
    """Reduce sólo la ventana; la detección conserva la resolución original."""
    validar_imagen(imagen)
    h, w = imagen.shape[:2]
    escala = min(1.0, 1120/w, 700/h)
    return cv2.resize(imagen, (max(2, round(w*escala)), max(2, round(h*escala))), interpolation=cv2.INTER_AREA)


def punto_desde_vista(x, y, vista, original):
    """Convierte clics de una vista reducida sin salir de la imagen fuente."""
    validar_imagen(vista)
    validar_imagen(original)
    hv, wv = vista.shape[:2]
    h, w = original.shape[:2]
    if not np.isfinite([x, y]).all() or not (0 <= x < wv and 0 <= y < hv):
        raise DeteccionError('Clic fuera de la imagen.')
    # Los extremos (0,wv-1) -> (0,w-1) evitan índices iguales al ancho.
    return [x*(w-1)/(wv-1), y*(h-1)/(hv-1)]


def dibujar_cuadricula(imagen, esquinas):
    """Proyecta las 9 líneas de cada eje para revisar visualmente el ajuste."""
    validar_imagen(imagen)
    puntos = ordenar_esquinas(esquinas)
    extremo = LADO_TABLERO-1
    origen = np.float32([[0, 0], [extremo, 0], [extremo, extremo], [0, extremo]])
    matriz = cv2.getPerspectiveTransform(origen, puntos)
    vista = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR) if imagen.ndim == 2 else imagen.copy()
    for k in range(9):
        coordenada = k*extremo/8
        lineas = np.float32([[coordenada, 0], [coordenada, extremo],
                            [0, coordenada], [extremo, coordenada]])
        proyectadas = cv2.perspectiveTransform(lineas.reshape(-1, 1, 2), matriz).reshape(-1, 2)
        if not np.isfinite(proyectadas).all():
            raise DeteccionError('Proyección inválida.')
        h, w = imagen.shape[:2]
        proyectadas = np.rint(np.clip(proyectadas, [0, 0], [w-1, h-1])).astype(int)
        cv2.line(vista, tuple(proyectadas[0]), tuple(proyectadas[1]), (0, 200, 0), 1)
        cv2.line(vista, tuple(proyectadas[2]), tuple(proyectadas[3]), (0, 200, 0), 1)
    return vista


def dibujar_etiquetas_orientacion(tablero_rect, blancas_abajo=True):
    """Dibuja columnas (a-h) y filas (8-1) en el tablero rectificado para verificar rotación."""
    validar_imagen(tablero_rect)
    vista = (
        cv2.cvtColor(tablero_rect, cv2.COLOR_GRAY2BGR)
        if tablero_rect.ndim == 2
        else tablero_rect.copy()
    )
    h, w = vista.shape[:2]
    columnas = 'abcdefgh' if blancas_abajo else 'hgfedcba'
    filas = '87654321' if blancas_abajo else '12345678'
    for idx in range(8):
        cx = int((idx + 0.5) * w / 8) - 5
        cy = int((idx + 0.5) * h / 8) + 5
        for pos_y in (16, h - 8):
            cv2.putText(vista, columnas[idx], (cx, pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(vista, columnas[idx], (cx, pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vista, filas[idx], (4, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vista, filas[idx], (4, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return vista


def seleccionar_esquinas(
    imagen, blancas_abajo=True, rotacion_inicial=None, devolver_rotacion=False
):
    """Cuatro clics, rotación con R (+90°) y confirmación visual; B borra clics y Q cancela."""
    rot_base = (
        leer_rotacion_camara()
        if rotacion_inicial is None
        else normalizar_rotacion(rotacion_inicial)
    )
    delta_rot = 0
    imagen_actual = imagen
    base = ajustar_vista(imagen_actual)
    nombre = 'MARCAR 4 ESQUINAS - Enter: confirmar / R: rotar / B: repetir / Q: cancelar'
    preview_nombre = 'REVISA: las lineas verdes deben coincidir con las casillas'
    clicks = []
    print('Haz clic en las 4 esquinas exteriores de las 64 casillas, sin márgenes ni letras.')
    print('Revisa la cuadrícula. Enter: confirmar; R: rotar +90°; B: repetir clics; clic derecho: deshacer; Q: cancelar.')

    def raton(evento, x, y, flags, param):
        if evento == cv2.EVENT_RBUTTONDOWN and clicks:
            clicks.pop()
        elif evento == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            try:
                clicks.append(punto_desde_vista(x, y, base, imagen_actual))
            except DeteccionError:
                pass

    cv2.namedWindow(nombre, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(nombre, raton)
    preview_abierto = False
    try:
        while True:
            vista = imagen_actual.copy()
            puntos = None
            rot_total = (rot_base + delta_rot) % 360
            for punto in clicks:
                cv2.circle(vista, tuple(np.rint(punto).astype(int)), 6, (0, 255, 255), -1)
            mensaje = f'Marca 4 esquinas ({len(clicks)}/4) | Rot:{rot_total} | R:rotar B:repetir Q:salir'
            if len(clicks) == 4:
                try:
                    puntos = ordenar_esquinas(clicks)
                    # Mantiene el mínimo de 16 píxeles por casilla de la ruta
                    # automática: elegir a mano no crea detalle inexistente.
                    if np.min(np.linalg.norm(puntos-np.roll(puntos, 1, axis=0), axis=1)) < 128:
                        raise DeteccionError('Seleccion demasiado pequena: acerca el tablero.')
                    tablero = rectificar_tablero(imagen_actual, puntos)
                    vista = dibujar_cuadricula(imagen_actual, puntos)
                    ext = LADO_TABLERO-1
                    grilla = dibujar_cuadricula(tablero, [[0, 0], [ext, 0], [ext, ext], [0, ext]])
                    grilla = dibujar_etiquetas_orientacion(grilla, blancas_abajo=blancas_abajo)
                    cv2.imshow(preview_nombre, grilla)
                    preview_abierto = True
                    mensaje = f'Revisa casillas (Rot:{rot_total}) - Enter:confirmar R:rotar B:repetir'
                except DeteccionError as error:
                    puntos = None
                    mensaje = str(error)
            if puntos is None and preview_abierto:
                cv2.destroyWindow(preview_nombre)
                preview_abierto = False
            vista = ajustar_vista(vista)
            cv2.putText(vista, mensaje, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 255), 1)
            cv2.imshow(nombre, vista)
            tecla = cv2.waitKey(30) & 0xFF
            if tecla in (27, ord('q'), ord('Q')) or ventana_cerrada(nombre):
                return None
            if tecla in (ord('r'), ord('R')):
                delta_rot = (delta_rot + 90) % 360
                imagen_actual = rotar_frame(imagen, delta_rot)
                base = ajustar_vista(imagen_actual)
                clicks.clear()
                rot_total = (rot_base + delta_rot) % 360
                guardar_rotacion_camara(rot_total)
                print(f'[INFO] Rotación actualizada a {rot_total}° y guardada en camara_config.json.')
            elif tecla in (ord('b'), ord('B'), 8, 127):
                clicks.clear()
            if tecla in (10, 13) and puntos is not None:
                if devolver_rotacion:
                    return puntos, imagen_actual, rot_total
                return puntos
    finally:
        # Cierra sólo estas ventanas: el modo en vivo debe seguir abierto.
        for ventana in (nombre, preview_nombre):
            try:
                cv2.destroyWindow(ventana)
            except cv2.error:
                pass


def preparar_tablero_interactivo(
    imagen,
    forzar_manual=False,
    blancas_abajo=True,
    usar_calibracion_guardada=False,
    guardar_calibracion=False,
    archivo_calibracion=ARCHIVO_CALIBRACION_TABLERO,
):
    if not forzar_manual and usar_calibracion_guardada:
        puntos_guardados = cargar_calibracion_tablero(
            archivo_calibracion, forma_imagen=imagen.shape[:2]
        )
        if puntos_guardados is not None:
            print(f'[OK] Usando calibración guardada en {Path(archivo_calibracion).name}.')
            return rectificar_tablero(imagen, puntos_guardados), puntos_guardados, True
    if not forzar_manual:
        try:
            tablero, puntos = preparar_tablero(imagen)
            if guardar_calibracion:
                guardar_calibracion_tablero(
                    puntos,
                    forma_imagen=imagen.shape[:2],
                    blancas_abajo=blancas_abajo,
                    ruta=archivo_calibracion,
                )
            return tablero, puntos, False
        except DeteccionError:
            print('[INFO] No se pudo localizar automáticamente. Marca las cuatro esquinas.')
    seleccion = seleccionar_esquinas(imagen, blancas_abajo=blancas_abajo, devolver_rotacion=True)
    if seleccion is None:
        return None
    if isinstance(seleccion, tuple):
        puntos, imagen_rot, _ = seleccion
    else:
        puntos, imagen_rot = seleccion, imagen
    if guardar_calibracion:
        guardar_calibracion_tablero(
            puntos,
            forma_imagen=imagen_rot.shape[:2],
            blancas_abajo=blancas_abajo,
            ruta=archivo_calibracion,
        )
    return rectificar_tablero(imagen_rot, puntos), puntos, True


def mapa_bordes(tablero):
    # Para PIEZAS, 3x3 y sigma=0.8 reemplazan 5x5 y sigma automático (~1.1).
    # La respuesta gaussiana es exp(-sigma²*omega²/2): reducir sigma atenúa
    # menos las frecuencias altas de trazos finos tras la rectificación.
    # Es superior para preservar esos trazos (ver prueba con perspectiva),
    # a cambio de filtrar menos ruido; la ocupación se calibra con ese ruido.
    return cv2.Canny(cv2.GaussianBlur(a_gris(tablero), (3, 3), 0.8), 30, 100)


def densidad_casilla(bordes, fila, columna):
    nucleo = nucleo_casilla(extraer_casilla(bordes, fila, columna))
    # count/área elimina la dependencia del área del recorte; rectificar a
    # escala fija hace comparable también el ancho del borde detectado.
    return cv2.countNonZero(nucleo)/float(nucleo.size)


def _guardar_template(templates, clave_base, nucleo):
    validar_imagen(nucleo)
    clave, contador = clave_base, 2
    while clave in templates:
        clave = f'{clave_base}_{contador}'
        contador += 1
    templates[clave] = nucleo.copy()


def calibrar_tablero(
    tablero, cuadricula_confirmada=False, blancas_abajo=True, fen_inicial=None
):
    """Calibra un tablero rectificado usando posición estándar o un FEN personalizado."""
    gris = a_gris(tablero)
    # Sólo la confirmación visual explícita reemplaza la heurística de fondos.
    # Repetir esa heurística tras elegir esquinas volvería a bloquear al usuario
    # por reflejos o piezas que ocultan las muestras. Se conservan las pruebas
    # de ocupación y contraste, incluso en modo manual.
    if (gris.shape != (LADO_TABLERO, LADO_TABLERO)
            or (not cuadricula_confirmada and puntuacion_cuadricula(gris) == 0)):
        raise DeteccionError('La calibración requiere un tablero rectificado y válido.')

    try:
        tablero_ref = chess.Board() if fen_inicial is None else validar_fen(fen_inicial)
    except ValueError as error:
        raise DeteccionError(str(error)) from error

    esperada = matriz_posicion(tablero_ref, blancas_abajo=blancas_abajo)
    bordes = mapa_bordes(gris)
    vacias, ocupadas = [], []
    for fila in range(8):
        for columna in range(8):
            densidad = densidad_casilla(bordes, fila, columna)
            (ocupadas if esperada[fila][columna] else vacias).append(densidad)

    if not ocupadas or not vacias:
        raise DeteccionError('Se requieren casillas ocupadas y vacías para calibrar.')

    centro_vacios, centro_piezas = float(np.median(vacias)), float(np.median(ocupadas))
    separacion = abs(centro_piezas-centro_vacios)
    # Un máximo/minimo aislado (coordenadas impresas o reflejo) no debe
    # invalidar los ejemplos: mediana es robusta hasta casi 50% atípico.
    # Se necesitan ~8 píxeles de borde de diferencia por núcleo (38x38px):
    # con menor señal la cámara no permite distinguir ocupación de textura.
    separacion_minima = 8 / float(nucleo_casilla(extraer_casilla(gris, 2, 0)).size)
    if separacion < separacion_minima:
        raise DeteccionError(
            'La cámara no distingue suficientemente las piezas del dibujo del tablero. '
            'Acerca, enfoca y evita reflejos; confirma las piezas esperadas.'
        )
    # Los trazos impresos de una casilla vacía pueden superar en densidad a
    # una pieza blanca dibujada. Aprendemos la dirección observada en los dos
    # grupos etiquetados, en vez de asumir siempre "pieza = más bordes".
    piezas_mas_bordes = centro_piezas > centro_vacios
    templates = Plantillas(
        (centro_vacios + centro_piezas) / 2,
        piezas_mas_bordes,
        blancas_abajo=blancas_abajo,
        fen_inicial=tablero_ref.fen(),
        tablero_referencia=gris.copy(),
    )
    for fila in range(8):
        for columna in range(8):
            etiqueta = esperada[fila][columna]
            if not etiqueta:
                continue
            nucleo = nucleo_casilla(extraer_casilla(gris, fila, columna))
            if np.std(nucleo) < 1.0:
                raise DeteccionError('Plantilla sin contraste suficiente.')
            _guardar_template(templates, etiqueta, nucleo)
    return templates


def detectar_diferencias_tablero(tablero_anterior, tablero_actual, umbral_diff=18.0):
    """Calcula diferencias por casilla entre dos tableros rectificados 512x512.

    Combina diferencia de intensidad (compensando desplazamientos globales de
    brillo) y diferencia de densidad de bordes Canny. Devuelve
    `(puntajes_8x8, conjunto_casillas_cambiadas)`.
    """
    gris_ant = a_gris(tablero_anterior)
    gris_act = a_gris(tablero_actual)
    if gris_ant.shape != (LADO_TABLERO, LADO_TABLERO) or gris_act.shape != (LADO_TABLERO, LADO_TABLERO):
        raise DeteccionError('Se requieren dos tableros rectificados de 512x512 para comparar.')

    suav_ant = cv2.GaussianBlur(gris_ant, (3, 3), 0.8).astype(np.float32)
    suav_act = cv2.GaussianBlur(gris_act, (3, 3), 0.8).astype(np.float32)
    desplazamiento_luz = float(np.median(suav_act - suav_ant))
    diff = np.abs(suav_ant - (suav_act - desplazamiento_luz)).astype(np.uint8)

    bordes_ant = mapa_bordes(gris_ant)
    bordes_act = mapa_bordes(gris_act)

    puntajes = np.zeros((8, 8), dtype=np.float32)
    for fila in range(8):
        for columna in range(8):
            nucleo = nucleo_casilla(extraer_casilla(diff, fila, columna), margen=0.15)
            d_borde = abs(
                densidad_casilla(bordes_ant, fila, columna)
                - densidad_casilla(bordes_act, fila, columna)
            )
            puntajes[fila, columna] = float(np.mean(nucleo)) + d_borde * 450.0

    linea_base = float(np.median(puntajes))
    netos = np.maximum(0.0, puntajes - linea_base)
    cambiadas = {
        (fila, columna)
        for fila in range(8)
        for columna in range(8)
        if float(netos[fila, columna]) >= float(umbral_diff)
    }
    return netos, cambiadas


def identificar_pieza(nucleo_gris_img, templates, devolver_puntaje=False):
    """Busca el núcleo en una ventana mayor; '?' indica baja certeza."""
    busqueda = a_gris(nucleo_gris_img)
    puntajes = {}
    for nombre, template in templates.items():
        template = a_gris(template)
        h, w = template.shape
        if h > busqueda.shape[0] or w > busqueda.shape[1]:
            continue
        # NCC divide por desviaciones estándar: una plantilla constante tiene
        # denominador cero y puede dar coincidencias artificiales de 1.
        if np.std(template) < 1.0 or np.std(busqueda) < 1.0:
            continue
        resultado = cv2.matchTemplate(busqueda, template, cv2.TM_CCOEFF_NORMED)
        valores = resultado[np.isfinite(resultado)]
        if valores.size:
            identidad = '_'.join(nombre.split('_')[:2])
            puntajes[identidad] = max(puntajes.get(identidad, -1.0), float(valores.max()))
    ranking = sorted(puntajes.items(), key=lambda par: par[1], reverse=True)
    identidad, puntaje = ranking[0] if ranking else ('?', 0.0)
    # Margen 0.05 entre TIPOS, no ejemplares, rechaza empates que argmax
    # etiquetaba arbitrariamente. Es tolerancia práctica, no probabilidad.
    ambiguo = len(ranking) > 1 and puntaje-ranking[1][1] < 0.05
    if puntaje <= UMBRAL_COINCIDENCIA or ambiguo:
        identidad = '?'
    return (identidad, puntaje) if devolver_puntaje else identidad


def analizar_tablero(tablero, templates):
    gris = a_gris(tablero)
    if gris.shape != (LADO_TABLERO, LADO_TABLERO):
        raise DeteccionError('Rectifica el tablero antes del análisis.')
    if not templates or not hasattr(templates, 'umbral_ocupacion'):
        raise DeteccionError('Primero calibra las plantillas con el turno 0.')
    bordes = mapa_bordes(gris)
    resultado = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR) if tablero.ndim == 2 else tablero.copy()
    matriz = []
    for fila in range(8):
        identidades = []
        for columna in range(8):
            identidad = ''
            densidad = densidad_casilla(bordes, fila, columna)
            ocupada = (densidad > templates.umbral_ocupacion if templates.piezas_mas_bordes
                       else densidad < templates.umbral_ocupacion)
            if ocupada:
                casilla = extraer_casilla(gris, fila, columna)
                # Búsqueda al 10% y template al 20% dejan traslación libre.
                # Antes ambas imágenes tenían igual tamaño: sólo una posición.
                identidad = identificar_pieza(nucleo_casilla(casilla, 0.10), templates)
            x1, y1, x2, y2 = limites_casilla(gris, fila, columna)
            color = (0, 200, 0) if identidad and identidad != '?' else (0, 160, 255) if identidad else (0, 0, 200)
            cv2.rectangle(resultado, (x1, y1), (x2-1, y2-1), color, 1)
            cv2.putText(resultado, identidad, (x1+3, y2-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            identidades.append(identidad)
        matriz.append(identidades)
    return matriz, resultado


def ajustar_esquinas_a_resolucion(esquinas, resolucion_calibrada, forma_imagen):
    """Reescala las 4 esquinas calibradas si la resolución actual difiere de la guardada."""
    puntos = np.asarray(esquinas, dtype=np.float32).reshape(4, 2)
    alto_act, ancho_act = int(forma_imagen[0]), int(forma_imagen[1])
    if (
        isinstance(resolucion_calibrada, (list, tuple))
        and len(resolucion_calibrada) == 2
    ):
        ancho_cal, alto_cal = int(resolucion_calibrada[0]), int(resolucion_calibrada[1])
        if (
            ancho_cal > 1
            and alto_cal > 1
            and ancho_act > 1
            and alto_act > 1
            and (ancho_cal, alto_cal) != (ancho_act, alto_act)
        ):
            escala = np.float32(
                [(ancho_act - 1) / (ancho_cal - 1), (alto_act - 1) / (alto_cal - 1)]
            )
            puntos = puntos * escala
    puntos[:, 0] = np.clip(puntos[:, 0], 0.0, float(max(0, ancho_act - 1)))
    puntos[:, 1] = np.clip(puntos[:, 1], 0.0, float(max(0, alto_act - 1)))
    return ordenar_esquinas(puntos)


def cargar_calibracion_tablero(ruta=ARCHIVO_CALIBRACION_TABLERO, forma_imagen=None):
    """Carga las 4 esquinas desde `calibracion_tablero.json`.

    Si `forma_imagen` se especifica `(alto, ancho)`, devuelve el array `(4, 2)` ya
    reescalado o `None` si no existe / es inválido. Si `forma_imagen is None`,
    devuelve `(esquinas, resolucion_calibrada)` o `None`.
    """
    origen = Path(ruta)
    if not origen.exists():
        return None
    try:
        datos = json.loads(origen.read_text(encoding='utf-8'))
        if not isinstance(datos, dict) or 'esquinas' not in datos:
            return None
        puntos = ordenar_esquinas(datos['esquinas'])
        res = datos.get('resolucion_calibrada')
        res_norm = (
            (int(res[0]), int(res[1]))
            if isinstance(res, (list, tuple)) and len(res) == 2
            else None
        )
        if forma_imagen is not None:
            return ajustar_esquinas_a_resolucion(puntos, res_norm, forma_imagen)
        return puntos, res_norm
    except (OSError, ValueError, TypeError, DeteccionError, cv2.error):
        return None


def guardar_calibracion_tablero(
    esquinas,
    forma_imagen=None,
    blancas_abajo=True,
    ruta=ARCHIVO_CALIBRACION_TABLERO,
):
    """Guarda esquinas y matrices de homografía en `calibracion_tablero.json`."""
    puntos = ordenar_esquinas(esquinas)
    extremo = float(LADO_TABLERO - 1)
    destino = np.float32([[0, 0], [extremo, 0], [extremo, extremo], [0, extremo]])
    matriz = cv2.getPerspectiveTransform(puntos, destino)
    matriz_inv = cv2.getPerspectiveTransform(destino, puntos)
    if not np.isfinite(matriz).all() or abs(np.linalg.det(matriz)) < 1e-10:
        raise DeteccionError('Perspectiva degenerada al guardar calibración.')

    resolucion = (
        [int(forma_imagen[1]), int(forma_imagen[0])]
        if forma_imagen is not None
        else None
    )
    datos = {
        'fecha_calibracion': datetime.now().isoformat(timespec='seconds'),
        'lado_tablero': LADO_TABLERO,
        'blancas_abajo': bool(blancas_abajo),
        'resolucion_calibrada': resolucion,
        'esquinas': puntos.tolist(),
        'matriz_perspectiva': matriz.tolist(),
        'matriz_inversa': matriz_inv.tolist(),
    }
    destino_archivo = Path(ruta)
    destino_archivo.write_text(
        json.dumps(datos, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    return destino_archivo


def cargar_config_completa(ruta=ARCHIVO_CAMARA_CONFIG):
    """Lee camara_config.json preservando estructura dict (o {} si no existe)."""
    try:
        datos = json.loads(Path(ruta).read_text(encoding='utf-8'))
        return datos if isinstance(datos, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def guardar_config_completa(cambios, ruta=ARCHIVO_CAMARA_CONFIG):
    """Actualiza claves concretas en camara_config.json sin borrar las demás."""
    destino = Path(ruta)
    datos = cargar_config_completa(destino)
    datos.update(cambios)
    destino.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding='utf-8')
    return datos


def leer_config_camara(ruta=ARCHIVO_CAMARA_CONFIG):
    """Devuelve el índice guardado de la webcam del Scorbot, o None."""
    indice = cargar_config_completa(ruta).get('indice_webcam')
    return indice if isinstance(indice, int) and not isinstance(indice, bool) and indice >= 0 else None


def guardar_config_camara(indice, ruta=ARCHIVO_CAMARA_CONFIG):
    guardar_config_completa({'indice_webcam': int(indice)}, ruta=ruta)


def normalizar_rotacion(grados):
    """Valida y normaliza una rotación en grados a (0, 90, 180, 270)."""
    if grados is None:
        return 0
    if isinstance(grados, bool):
        raise ValueError('La rotación no puede ser booleana.')
    try:
        valor = int(grados)
    except (TypeError, ValueError) as error:
        raise ValueError(f'Rotación inválida ({grados!r}): usa 0, 90, 180 o 270.') from error
    if valor % 90 != 0:
        raise ValueError(f'Rotación inválida ({grados!r}): debe ser múltiplo de 90 (0, 90, 180, 270).')
    return valor % 360


def siguiente_rotacion(rotacion):
    """Avanza la rotación actual en +90 grados horarios."""
    return (normalizar_rotacion(rotacion) + 90) % 360


def leer_rotacion_camara(ruta=ARCHIVO_CAMARA_CONFIG):
    """Lee la rotación configurada en camara_config.json (0 por defecto)."""
    raw = cargar_config_completa(ruta).get('rotacion', 0)
    try:
        return normalizar_rotacion(raw)
    except ValueError:
        return 0


def guardar_rotacion_camara(rotacion, ruta=ARCHIVO_CAMARA_CONFIG):
    """Normaliza y persiste la rotación en camara_config.json."""
    grados = normalizar_rotacion(rotacion)
    guardar_config_completa({'rotacion': grados}, ruta=ruta)
    return grados


def rotar_frame(frame, rotacion=0):
    """Aplica cv2.rotate de forma segura al frame según 0, 90, 180 o 270 grados."""
    validar_imagen(frame)
    grados = normalizar_rotacion(rotacion)
    if grados == 0:
        return frame
    if grados == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if grados == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _abrir_con_timeout(fuente, timeout_apertura=TIMEOUT_APERTURA):
    """Abre VideoCapture en un hilo daemon: si se cuelga, se abandona en vez de congelar el programa."""
    resultado = {}

    def trabajo():
        cap = cv2.VideoCapture(fuente)
        resultado['cap'] = cap
        # Si el hilo terminó tarde (ya abandonado), nadie usará la cámara: liberarla.
        if resultado.get('abandonado'):
            cap.release()

    hilo = threading.Thread(target=trabajo, daemon=True)
    hilo.start()
    hilo.join(timeout_apertura)
    if hilo.is_alive():
        resultado['abandonado'] = True
        return None
    cap = resultado.get('cap')
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        return None
    return cap


def _leer_frame_con_timeout(cap, timeout=TIMEOUT_FRAME):
    """Reintenta cap.read() hasta `timeout` s; devuelve el frame o None (ret == False)."""
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        ret, frame = cap.read()
        if ret and frame is not None and frame.size:
            return frame
        time.sleep(0.02)
    return None


def probar_camara(indice, timeout_frame=TIMEOUT_FRAME):
    """Devuelve un frame real del índice o None si no abre / no entrega imagen a tiempo.

    Cámaras que no entregan imagen (p. ej. Continuidad del iPhone sin desbloquear o
    colgada) se descartan sin lanzar error.
    """
    cap = _abrir_con_timeout(indice)
    if cap is None:
        return None
    try:
        return _leer_frame_con_timeout(cap, timeout_frame)
    finally:
        cap.release()


def escanear_camaras(indices=INDICES_ESCANEO, timeout_frame=TIMEOUT_FRAME):
    """Prueba cada índice y devuelve {indice: frame} solo de los que dan imagen real."""
    validas = {}
    for indice in indices:
        frame = probar_camara(indice, timeout_frame)
        if frame is None:
            print(f'  [x] Índice {indice}: descartado (no abre o sin imagen en {timeout_frame}s)')
        else:
            alto, ancho = frame.shape[:2]
            print(f'  [ok] Índice {indice}: imagen real {ancho}x{alto}')
            validas[indice] = frame
    return validas


def _previsualizar_camara(indice, segundos=2.0):
    """Muestra el feed `segundos` s. Devuelve True (Enter/S) o False (N/Esc/sin imagen/tiempo agotado)."""
    cap = _abrir_con_timeout(indice)
    if cap is None:
        return False
    rotacion = leer_rotacion_camara()
    titulo = f'CAMARA {indice}: Enter/S = es la del Scorbot, R = rotar, N = siguiente'
    try:
        fin = time.monotonic() + segundos
        while time.monotonic() < fin:
            frame = _leer_frame_con_timeout(cap, TIMEOUT_FRAME)
            if frame is None:
                return False
            frame = rotar_frame(frame, rotacion)
            vista = ajustar_vista(frame)
            cv2.putText(vista, f'Indice {indice} (Rot:{rotacion}) - Enter/S: elegir, R: rotar, N: sig', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.imshow(titulo, vista)
            tecla = cv2.waitKey(30) & 0xFF
            if tecla in (13, 10, ord('s'), ord('S')):
                return True
            if tecla in (ord('r'), ord('R')):
                rotacion = siguiente_rotacion(rotacion)
                guardar_rotacion_camara(rotacion)
                fin = time.monotonic() + segundos
            if tecla in (ord('n'), ord('N'), 27):
                return False
        return False
    finally:
        cap.release()
        try:
            cv2.destroyWindow(titulo)
        except cv2.error:
            pass
        cv2.waitKey(1)


def seleccionar_camara_interactiva(guardar=True):
    """Escanea 0-4, enseña cada cámara válida 2 s y guarda la elegida en camara_config.json."""
    print('Escaneando cámaras (índices 0-4)...')
    validas = escanear_camaras()
    if not validas:
        raise DeteccionError('Ninguna cámara entregó imagen. Revisa el USB, cierra otras apps que usen la cámara '
                             'y desbloquea/aleja el iPhone (Cámara de Continuidad).')
    print(f'Índices válidos: {sorted(validas)}')
    elegida = None
    while elegida is None:
        for indice in sorted(validas):
            if _previsualizar_camara(indice):
                elegida = indice
                break
        else:
            # Nadie confirmó con tecla (la vista dura 2 s): permitir elegir por consola.
            respuesta = input(f'Ninguna confirmada. Escribe el índice de la webcam del Scorbot '
                              f'{sorted(validas)} o Enter para repetir: ').strip()
            if respuesta.isdecimal() and int(respuesta) in validas:
                elegida = int(respuesta)
    cerrar_ventanas()
    if guardar:
        guardar_config_camara(elegida)
        print(f'[OK] Webcam del Scorbot = índice {elegida}. Guardado en {ARCHIVO_CAMARA_CONFIG.name}')
    return elegida


def abrir_camara(fuente=None):
    """Abre la cámara sin tocar FaceTime ni iPhone.

    Prioridad: --camara/fuente explícita > camara_config.json > selector interactivo.
    Nunca recorre índices a ciegas, así que no despierta la Cámara de Continuidad.
    """
    if fuente is None:
        fuente = leer_config_camara()
        if fuente is None:
            print('No hay camara_config.json: se lanza el selector de cámara.')
            fuente = seleccionar_camara_interactiva()
    cap = _abrir_con_timeout(fuente)
    if cap is None:
        raise DeteccionError(f'No se pudo abrir la cámara {fuente!r} (¿cambió el índice?). '
                             'Ejecuta con --seleccionar-camara o usa --camara <indice>.')
    # Primer frame con más holgura que en el escaneo: es la cámara ya elegida.
    frame = _leer_frame_con_timeout(cap, 3.0)
    if frame is None:
        cap.release()
        raise DeteccionError(f'La cámara {fuente!r} abre pero no entrega imagen. Ejecuta con '
                             '--seleccionar-camara por si el índice cambió (p. ej. por el iPhone).')
    return cap


def vista_camara(frame):
    validar_imagen(frame)
    # Usar el 100% de la imagen en lugar del cuadrado central de lado 0.85
    # recupera área y campo de visión descartados. En un sensor cuadrado,
    # el área disponible aumenta por 1/0.85² (~38%), sin inventar píxeles.
    return frame.copy(), ajustar_vista(frame)


def cerrar_ventanas():
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def ventana_cerrada(nombre):
    return cv2.getWindowProperty(nombre, cv2.WND_PROP_VISIBLE) < 1


def capturar_desde_camara(
    titulo_ventana,
    fuente=None,
    con_modo=False,
    rotacion=None,
    esquinas_guardadas=None,
    resolucion_guardada=None,
):
    cap = abrir_camara(fuente)
    rotacion_actual = (
        leer_rotacion_camara() if rotacion is None else normalizar_rotacion(rotacion)
    )
    if esquinas_guardadas is not None:
        print('Calibración guardada detectada. Enter/C: usar calibración. M: remarcar esquinas. R: rotar +90°. Q/Esc: cancelar.')
    else:
        print('Muestra el tablero completo. C: automático. M: marcar esquinas. R: rotar +90°. Q/Esc: cancelar.')
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                raise DeteccionError('La cámara dejó de entregar imágenes.')
            frame = rotar_frame(frame, rotacion_actual)
            visor, vista = vista_camara(frame)
            if esquinas_guardadas is not None:
                try:
                    pts_frame = ajustar_esquinas_a_resolucion(
                        esquinas_guardadas, resolucion_guardada, frame.shape[:2]
                    )
                    escala_vista = np.float32(
                        [(vista.shape[1] - 1) / (frame.shape[1] - 1), (vista.shape[0] - 1) / (frame.shape[0] - 1)]
                    )
                    vista = dibujar_cuadricula(vista, pts_frame * escala_vista)
                except DeteccionError:
                    pass
                texto_ayuda = f'Enter/C: usar JSON / M: remarcar / R: rotar ({rotacion_actual} deg) / Q: salir'
            else:
                texto_ayuda = f'C: auto / M: manual / R: rotar ({rotacion_actual} deg) / Q: cancelar'
            cv2.putText(
                vista,
                texto_ayuda,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 0),
                1,
            )
            cv2.imshow(titulo_ventana, vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord('q'), ord('Q'), 27) or ventana_cerrada(titulo_ventana):
                return None
            if tecla in (ord('r'), ord('R')):
                rotacion_actual = siguiente_rotacion(rotacion_actual)
                guardar_rotacion_camara(rotacion_actual)
                print(f'[INFO] Rotación actualizada a {rotacion_actual}° y guardada en camara_config.json.')
            confirmacion_json = esquinas_guardadas is not None and tecla in (10, 13)
            if confirmacion_json or tecla in (ord('c'), ord('C'), ord('m'), ord('M')):
                es_manual = tecla in (ord('m'), ord('M'))
                return (visor, es_manual) if con_modo else visor
    finally:
        cap.release()
        cerrar_ventanas()


def cargar_templates(
    fuente=None,
    blancas_abajo=True,
    fen_inicial=None,
    rotacion=None,
    archivo_calibracion=ARCHIVO_CALIBRACION_TABLERO,
    ignorar_calibracion_guardada=False,
):
    orientacion_txt = (
        'blancas abajo; a8 arriba a la izquierda'
        if blancas_abajo
        else 'negras abajo; h1 arriba a la izquierda'
    )
    if fen_inicial:
        tablero_fen = validar_fen(fen_inicial)
        print(
            f'Calibración desde posición personalizada ({len(tablero_fen.piece_map())} piezas), '
            f'{orientacion_txt}:'
        )
        print(formatear_tablero(tablero_fen, blancas_abajo=blancas_abajo))
    else:
        print(f'Turno 0: posición inicial completa, {orientacion_txt}.')

    cal_previa = (
        None
        if ignorar_calibracion_guardada
        else cargar_calibracion_tablero(archivo_calibracion)
    )
    esquinas_cfg, res_cfg = cal_previa if cal_previa is not None else (None, None)

    while True:
        captura = capturar_desde_camara(
            'CALIBRACION - Enter/C: aceptar / M: manual / R: rotar / Q: cancelar',
            fuente,
            con_modo=True,
            rotacion=rotacion,
            esquinas_guardadas=esquinas_cfg,
            resolucion_guardada=res_cfg,
        )
        if captura is None:
            return None
        imagen, manual = captura
        try:
            preparado = preparar_tablero_interactivo(
                imagen,
                forzar_manual=manual,
                blancas_abajo=blancas_abajo,
                usar_calibracion_guardada=not ignorar_calibracion_guardada,
                guardar_calibracion=True,
                archivo_calibracion=archivo_calibracion,
            )
            if preparado is None:
                return None
            tablero, _, confirmado = preparado
            templates = calibrar_tablero(
                tablero,
                cuadricula_confirmada=confirmado,
                blancas_abajo=blancas_abajo,
                fen_inicial=fen_inicial,
            )
            print(f'[OK] {len(templates)} plantillas. Umbral de ocupación: {templates.umbral_ocupacion:.4f}')
            return templates
        except DeteccionError as error:
            print(f'[!] {error} Vuelve a capturar o pulsa Q para cancelar.')


def imprimir_matriz(matriz, blancas_abajo=True):
    if blancas_abajo:
        print('\n       a       b       c       d       e       f       g       h')
    else:
        print('\n       h       g       f       e       d       c       b       a')
    for fila, identidades in enumerate(matriz):
        num_fila = 8 - fila if blancas_abajo else fila + 1
        print(f'{num_fila}  ' + ' '.join(f'[{identidad:5}]' for identidad in identidades))
    ocupadas = sum(bool(pieza) for fila in matriz for pieza in fila)
    desconocidas = sum(pieza == '?' for fila in matriz for pieza in fila)
    print(f'Ocupadas: {ocupadas}. Sin identificar: {desconocidas}.')


BOTONES_VIVO = (
    ('m', 'Marcar tablero [M]', (16, 55, 212, 97)),
    ('a', 'Buscar auto [A]', (224, 55, 404, 97)),
    ('p', 'Pausar [P]', (416, 55, 576, 97)),
    ('n', 'Nueva partida [N]', (588, 55, 784, 97)),
    ('c', 'Imprimir [C]', (796, 55, 976, 97)),
    ('q', 'Volver al menu [Q]', (988, 55, 1184, 97)),
)


def accion_panel(x, y):
    for accion, _, (x1, y1, x2, y2) in BOTONES_VIVO:
        if x1 <= x < x2 and y1 <= y < y2:
            return accion
    return None


def pegar_panel(panel, imagen, x, y, ancho, alto):
    """Encaja una imagen en una zona validada sin cortar ni deformar su aspecto."""
    validar_imagen(panel)
    validar_imagen(imagen)
    if x < 0 or y < 0 or ancho < 2 or alto < 2 or x+ancho > panel.shape[1] or y+alto > panel.shape[0]:
        raise DeteccionError('Zona de panel fuera de limites.')
    escala = min(ancho/imagen.shape[1], alto/imagen.shape[0])
    w, h = max(2, int(imagen.shape[1]*escala)), max(2, int(imagen.shape[0]*escala))
    reducida = cv2.resize(imagen, (w, h), interpolation=cv2.INTER_AREA)
    if reducida.ndim == 2:
        reducida = cv2.cvtColor(reducida, cv2.COLOR_GRAY2BGR)
    x, y = x+(ancho-w)//2, y+(alto-h)//2
    # Los extremos están acotados por la zona validada, también en asignaciones.
    panel[y:y+h, x:x+w] = reducida


def _detectar_movimiento_frame(
    frame_anterior,
    frame_actual,
    esquinas=None,
    umbral_media=UMBRAL_MOVIMIENTO_VIVO,
    umbral_fraccion=FRACCION_MOVIMIENTO_VIVO,
):
    """Detecta movimiento brusco (mano o brazo del robot) entre dos frames consecutivos."""
    if frame_anterior is None or frame_anterior.shape != frame_actual.shape:
        return False, 0.0

    roi_ant, roi_act = frame_anterior, frame_actual
    if esquinas is not None:
        try:
            pts = np.asarray(esquinas, dtype=np.float32).reshape(4, 2)
            h, w = frame_actual.shape[:2]
            x1 = max(0, int(np.floor(pts[:, 0].min())))
            x2 = min(w, int(np.ceil(pts[:, 0].max())))
            y1 = max(0, int(np.floor(pts[:, 1].min())))
            y2 = min(h, int(np.ceil(pts[:, 1].max())))
            if (x2 - x1) >= 32 and (y2 - y1) >= 32:
                roi_ant = frame_anterior[y1:y2, x1:x2]
                roi_act = frame_actual[y1:y2, x1:x2]
        except (ValueError, TypeError):
            pass

    rh, rw = roi_act.shape[:2]
    escala = min(1.0, 320.0 / max(rh, rw))
    if escala < 1.0:
        tam = (max(2, round(rw * escala)), max(2, round(rh * escala)))
        roi_ant = cv2.resize(roi_ant, tam, interpolation=cv2.INTER_AREA)
        roi_act = cv2.resize(roi_act, tam, interpolation=cv2.INTER_AREA)

    g1 = cv2.GaussianBlur(a_gris(roi_ant), (5, 5), 0)
    g2 = cv2.GaussianBlur(a_gris(roi_act), (5, 5), 0)
    diff = cv2.absdiff(g1, g2)
    media = float(np.mean(diff))
    fraccion = float(np.mean(diff > 25))
    return (media >= umbral_media or fraccion >= umbral_fraccion), media


def _estado_hud_turno(seguimiento, pausa, movimiento_detectado, pensando_ia):
    """Devuelve (texto_banner, color_bgr) para el indicador principal del HUD."""
    tablero = getattr(seguimiento, 'tablero', None)
    es_ia = getattr(seguimiento, 'es_modo_ia', False)
    if tablero is not None:
        if tablero.is_checkmate():
            return 'JAQUE MATE!', (35, 35, 210)
        if tablero.is_game_over():
            return 'PARTIDA TERMINADA', (45, 45, 190)

    if pensando_ia or getattr(seguimiento, 'es_turno_ia', False):
        return 'PENSANDO / MOVIENDO ROBOT', (0, 130, 245)
    if movimiento_detectado:
        return 'MOVIMIENTO DETECTADO', (0, 120, 240)
    if pausa:
        return 'PAUSADO', (30, 150, 200)

    if tablero is not None:
        turno_txt = 'Blancas' if tablero.turn == chess.WHITE else 'Negras'
        if tablero.is_check():
            etq = f'JAQUE! - TU TURNO ({turno_txt})' if es_ia else f'JAQUE! ({turno_txt})'
            return etq, (35, 35, 210)
    else:
        turno_txt = 'Blancas'

    if not getattr(seguimiento, 'iniciada', True):
        return 'ESPERANDO TABLERO INICIAL', (180, 130, 40)

    if es_ia:
        return f'TU TURNO ({turno_txt})', (45, 155, 50)
    return f'TURNO {turno_txt.upper()}', (45, 155, 50)


def componer_panel(
    frame,
    resultado,
    seguimiento,
    estado,
    pausa=False,
    modo='Buscando',
    fps=0.0,
    antiguedad=None,
    movimiento_detectado=False,
    progreso_confirmacion=0.0,
    candidato_confirmacion=None,
    pensando_ia=False,
):
    panel = np.full((800, 1200, 3), (28, 25, 23), dtype=np.uint8)

    def texto(cadena, x, y, tam=0.55, color=(225, 225, 225), grosor=1):
        cv2.putText(panel, cadena, (x, y), cv2.FONT_HERSHEY_SIMPLEX, tam, color, grosor, cv2.LINE_AA)

    es_ia = getattr(seguimiento, 'es_modo_ia', False)
    titulo_panel = 'AJEDREZ EN VIVO - HUMANO vs IA' if es_ia else 'AJEDREZ EN VIVO'
    texto(titulo_panel, 16, 31, 0.72, grosor=2)

    banner_txt, banner_color = _estado_hud_turno(
        seguimiento, pausa, movimiento_detectado, pensando_ia
    )
    cv2.rectangle(panel, (445, 8), (1015, 42), banner_color, -1)
    cv2.rectangle(panel, (445, 8), (1015, 42), (220, 220, 220), 1)
    texto(banner_txt[:34], 458, 31, 0.60, (255, 255, 255), grosor=2)

    texto(f'Video: {fps:.0f} fps', 1035, 31, 0.5, (180, 190, 190))
    for accion, etiqueta, (x1, y1, x2, y2) in BOTONES_VIVO:
        if accion == 'p' and pausa:
            etiqueta = 'Continuar [P]'
        cv2.rectangle(panel, (x1, y1), (x2, y2), (68, 62, 55), -1)
        texto(etiqueta, x1+10, y1+26, 0.48)
    texto('CAMARA', 16, 130, 0.55, (160, 210, 170))
    if es_ia:
        bando_h = 'Blancas' if seguimiento.color_humano == chess.WHITE else 'Negras'
        bando_ia = 'Negras' if seguimiento.color_humano == chess.WHITE else 'Blancas'
        ctrl = getattr(seguimiento, 'controlador_robot', None)
        modo_hw = 'Simulacion' if (ctrl is None or ctrl.simulacion) else f'Scorbot ({ctrl.puerto or "USB"})'
        texto(f'Humano: {bando_h} | IA: {bando_ia} | {modo_hw}', 150, 130, 0.48, (180, 220, 255))
    texto('TABLERO RECONOCIDO', 672, 130, 0.55, (160, 210, 170))
    pegar_panel(panel, frame, 16, 145, 640, 360)

    if movimiento_detectado:
        cv2.rectangle(panel, (16, 466), (656, 505), (0, 105, 225), -1)
        texto(
            'Movimiento detectado - esperando que se despeje el tablero...',
            26,
            491,
            0.52,
            (255, 255, 255),
            grosor=2,
        )

    if resultado is not None:
        pegar_panel(panel, resultado, 672, 145, 512, 512)
    else:
        cv2.rectangle(panel, (672, 145), (1184, 657), (43, 39, 34), -1)
        texto('1. Pulsa Marcar tablero [M]', 704, 320, 0.65)
        texto('2. Elige las 4 esquinas y Enter', 704, 357, 0.6)
        texto('3. Deja quieta la camara y juega', 704, 394, 0.6)

    ultima_h = getattr(seguimiento, 'ultima_jugada_humano_corta', None) or '-'
    ultima_i = getattr(seguimiento, 'ultima_jugada_ia_corta', None) or '-'
    cv2.rectangle(panel, (16, 513), (656, 543), (42, 46, 50), -1)
    texto(f'Humano: {ultima_h}   |   IA: {ultima_i}', 26, 534, 0.56, (140, 235, 255), grosor=1)

    texto('MOVIMIENTOS CONFIRMADOS', 16, 567, 0.50, (160, 210, 170))
    if not seguimiento.historial:
        texto('Se registraran aqui al completar cada jugada.', 16, 594, 0.49)
    for indice, movimiento in enumerate(seguimiento.historial[-3:]):
        texto(movimiento[:56], 16, 594 + indice * 24, 0.49)

    progreso = float(max(0.0, min(1.0, progreso_confirmacion)))
    if progreso > 0.0 and not pausa and not movimiento_detectado:
        cv2.rectangle(panel, (16, 666), (1184, 688), (48, 45, 42), -1)
        ancho_barra = int(round((1184 - 16) * progreso))
        if ancho_barra > 0:
            cv2.rectangle(panel, (16, 666), (16 + ancho_barra, 688), (50, 180, 90), -1)
        cv2.rectangle(panel, (16, 666), (1184, 688), (120, 130, 130), 1)
        if candidato_confirmacion == 'inicio':
            etq_barra = f'Confirmando tablero inicial... {int(progreso * 100)}%'
        elif candidato_confirmacion:
            etq_barra = f'Confirmando jugada {candidato_confirmacion}... {int(progreso * 100)}%'
        else:
            etq_barra = f'Confirmando estabilidad... {int(progreso * 100)}%'
        texto(etq_barra, 28, 682, 0.48, (255, 255, 255))

    texto(estado[:115], 16, 714, 0.52, (100, 220, 240))
    detalle = f'{seguimiento.estado[:70]}  |  {modo}'
    if antiguedad is not None:
        detalle += f' ({antiguedad:.1f}s)'
    texto(detalle[:115], 16, 742, 0.47, (195, 200, 200))

    cv2.rectangle(panel, (0, 764), (1200, 800), (18, 16, 15), -1)
    texto(
        '[P] Pausar/Reanudar   |   [U] Jugada manual   |   [M] Recalibrar   |   [R] Rotar   |   [Q] Salir al menu',
        16,
        787,
        0.49,
        (210, 215, 220),
    )
    return panel


def analizar_frame_vivo(frame, templates, esquinas):
    if esquinas is None:
        # Limitar sólo la búsqueda geométrica a 960 px reduce su coste O(W*H).
        # La clasificación se rectifica desde el frame ORIGINAL para no perder
        # los trazos de las piezas. Los clics manuales tampoco se reducen.
        escala = min(1.0, 960/max(frame.shape[:2]))
        h, w = frame.shape[:2]
        pequena = cv2.resize(frame, (round(w*escala), round(h*escala)), interpolation=cv2.INTER_AREA)
        esquinas = obtener_esquinas_tablero(pequena)
        esquinas = esquinas * np.float32([(w-1)/(pequena.shape[1]-1), (h-1)/(pequena.shape[0]-1)])
    tablero = rectificar_tablero(frame, esquinas)
    matriz, vista = analizar_tablero(tablero, templates)
    return esquinas, matriz, vista


class AnalisisEnSegundoPlano:
    """Un solo trabajo pendiente: no acumula fotogramas ni aplica resultados viejos."""
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.futuro = None
        self.version = 0

    def invalidar(self):
        self.version += 1
        if self.futuro is not None:
            self.futuro.cancel()

    def enviar(self, frame, templates, esquinas, instante):
        if self.futuro is not None:
            return False
        self.version_enviada, self.instante = self.version, instante
        copia_esquinas = None if esquinas is None else esquinas.copy()
        self.futuro = self.executor.submit(analizar_frame_vivo, frame.copy(), templates, copia_esquinas)
        return True

    def recibir(self):
        if self.futuro is None or not self.futuro.done():
            return None
        futuro, self.futuro = self.futuro, None
        if self.version_enviada != self.version:
            return None
        try:
            return self.instante, futuro.result(), None
        except (DeteccionError, cv2.error) as error:
            return self.instante, None, str(error)

    def cerrar(self):
        self.invalidar()
        self.executor.shutdown(wait=False, cancel_futures=True)


def _crear_o_reutilizar_partida(
    templates,
    color_humano=None,
    motor=None,
    controlador_robot=None,
    blancas_abajo=None,
    fen_inicial=None,
    tiempo_confirmacion=None,
):
    orientacion = (
        bool(blancas_abajo)
        if blancas_abajo is not None
        else ((color_humano == chess.WHITE) if color_humano is not None else getattr(templates, 'blancas_abajo', True))
    )
    fen_efectivo = fen_inicial if fen_inicial is not None else getattr(templates, 'fen_inicial', None)
    fen_norm = validar_fen(fen_efectivo).fen() if fen_efectivo else chess.Board().fen()
    previa = getattr(templates, 'partida_actual', None)
    if (
        previa is not None
        and getattr(previa, 'color_humano', None) == color_humano
        and getattr(previa, 'fen_inicial', chess.Board().fen()) == fen_norm
    ):
        previa.blancas_abajo = orientacion
        if motor is not None:
            previa.motor = motor
        if controlador_robot is not None:
            previa.controlador_robot = controlador_robot
        if tiempo_confirmacion is not None:
            previa.tiempo_confirmacion = max(0.1, float(tiempo_confirmacion))
        previa.interrumpir()
        return previa
    kwargs = {
        'color_humano': color_humano,
        'blancas_abajo': orientacion,
        'motor': motor,
        'controlador_robot': controlador_robot,
        'fen_inicial': fen_efectivo,
    }
    if tiempo_confirmacion is not None:
        kwargs['tiempo_confirmacion'] = tiempo_confirmacion
    return SeguimientoPartida(**kwargs)


def analizar_en_vivo(
    templates,
    fuente=None,
    color_humano=None,
    motor=None,
    controlador_robot=None,
    blancas_abajo=None,
    rotacion=None,
    fen_inicial=None,
    archivo_calibracion=ARCHIVO_CALIBRACION_TABLERO,
    tiempo_confirmacion=None,
):
    cap = abrir_camara(fuente)
    analisis = AnalisisEnSegundoPlano()
    rotacion_actual = (
        leer_rotacion_camara() if rotacion is None else normalizar_rotacion(rotacion)
    )
    fen_efectivo = fen_inicial if fen_inicial is not None else getattr(templates, 'fen_inicial', None)
    seguimiento = _crear_o_reutilizar_partida(
        templates,
        color_humano=color_humano,
        motor=motor,
        controlador_robot=controlador_robot,
        blancas_abajo=blancas_abajo,
        fen_inicial=fen_efectivo,
        tiempo_confirmacion=tiempo_confirmacion,
    )
    if isinstance(templates, Plantillas):
        templates.partida_actual = seguimiento
    titulo = 'AJEDREZ EN VIVO - botones o teclas - Q/Esc: menu'
    esquinas, forma, resultado, ultima_matriz = None, None, None, None
    cal_pendiente = cargar_calibracion_tablero(archivo_calibracion)
    guardar_siguiente_auto = False
    tablero_referencia = getattr(templates, 'tablero_referencia', None)
    frame_anterior = None
    movimiento_hasta = -10.0
    modo, pausa = 'Buscando', False
    estado = 'Buscando tablero. Pulsa M para marcar o R para rotar camara.'
    ultimo_envio, ultimo_resultado = -10.0, None
    acciones = []
    panel, panel_visible = None, None
    fps, frames = 0.0, 0
    inicio_fps = time.monotonic()

    def raton(evento, x, y, flags, param):
        if evento == cv2.EVENT_LBUTTONDOWN:
            if panel_visible is None:
                return
            try:
                px, py = punto_desde_vista(x, y, panel_visible, panel)
            except DeteccionError:
                return
            accion = accion_panel(px, py)
            if accion is not None:
                acciones.append(accion)

    def _mostrar_hud_ahora(vista_act, mensaje_act, mov_act=False, prog_act=0.0, cand_act=None, pensando=False):
        nonlocal panel, panel_visible
        antig = None if ultimo_resultado is None else max(0.0, ahora - ultimo_resultado)
        panel = componer_panel(
            vista_act,
            resultado,
            seguimiento,
            mensaje_act,
            pausa,
            modo,
            fps,
            antig,
            movimiento_detectado=mov_act,
            progreso_confirmacion=prog_act,
            candidato_confirmacion=cand_act,
            pensando_ia=pensando,
        )
        panel_visible = ajustar_vista(panel)
        cv2.imshow(titulo, panel_visible)

    def _ejecutar_respuesta_ia(vista_act):
        nonlocal resultado, ultima_matriz, ultimo_resultado, ultimo_envio, frame_anterior, estado
        _mostrar_hud_ahora(vista_act, 'IA pensando y moviendo el Scorbot...', pensando=True)
        cv2.waitKey(1)
        resp_ia = seguimiento.ejecutar_turno_ia()
        analisis.invalidar()
        resultado, ultima_matriz, ultimo_resultado = None, None, None
        frame_anterior = None
        ultimo_envio = -10.0
        if resp_ia is not None:
            emitir_beep()
            print(f'[IA] {resp_ia["etiqueta"]}')
            estado = seguimiento.estado

    try:
        cv2.namedWindow(titulo, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(titulo, raton)
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                raise DeteccionError('Se perdió la conexión con la cámara.')
            validar_imagen(frame)
            frame = rotar_frame(frame, rotacion_actual)
            if esquinas is None and cal_pendiente is not None:
                pts_cal, res_cal = cal_pendiente
                cal_pendiente = None
                try:
                    esquinas = ajustar_esquinas_a_resolucion(
                        pts_cal, res_cal, frame.shape[:2]
                    )
                    modo = 'Calibrado JSON'
                    estado = 'Calibracion cargada de calibracion_tablero.json. M: remarcar.'
                except DeteccionError:
                    esquinas = None
            ahora = time.monotonic()
            frames += 1
            if ahora-inicio_fps >= 1:
                fps, frames, inicio_fps = frames/(ahora-inicio_fps), 0, ahora
            if forma is not None and frame.shape[:2] != forma:
                analisis.invalidar()
                esquinas, resultado, ultima_matriz = None, None, None
                tablero_referencia = None
                frame_anterior = None
                modo, ultimo_resultado = 'Buscando', None
                seguimiento.interrumpir()
                estado = 'Cambio la resolucion. Vuelve a marcar el tablero.'
            forma = frame.shape[:2]

            hay_mov, _ = _detectar_movimiento_frame(frame_anterior, frame, esquinas=esquinas)
            frame_anterior = frame
            if hay_mov and not pausa:
                movimiento_hasta = ahora + PAUSA_TRAS_MOVIMIENTO
                analisis.invalidar()
                seguimiento.interrumpir()
            movimiento_activo = (not pausa) and (ahora < movimiento_hasta)
            if movimiento_activo:
                estado = 'Movimiento detectado - esperando que se despeje el tablero...'

            vista = ajustar_vista(frame)
            if esquinas is not None:
                escala = np.float32([(vista.shape[1]-1)/(frame.shape[1]-1), (vista.shape[0]-1)/(frame.shape[0]-1)])
                vista = dibujar_cuadricula(vista, esquinas*escala)

            recibido = analisis.recibir()
            if recibido is not None and not movimiento_activo:
                instante, datos, error = recibido
                # Un resultado de hace >1.5s no representa el presente. Se
                # descarta para no registrar jugadas mientras llega video nuevo.
                if ahora-instante > 1.5:
                    seguimiento.interrumpir()
                    estado = 'Analisis atrasado; esperando una imagen reciente.'
                elif error is not None:
                    resultado, ultima_matriz, ultimo_resultado = None, None, None
                    seguimiento.interrumpir()
                    estado = 'No se encontro el tablero. Pulsa Marcar tablero y elige 4 esquinas.'
                elif not pausa:
                    esquinas, ultima_matriz, resultado = datos
                    ultimo_resultado = instante
                    if modo == 'Buscando':
                        modo = 'Auto fijado'
                    if guardar_siguiente_auto and esquinas is not None:
                        guardar_siguiente_auto = False
                        try:
                            guardar_calibracion_tablero(
                                esquinas,
                                forma_imagen=frame.shape[:2],
                                blancas_abajo=seguimiento.blancas_abajo,
                                ruta=archivo_calibracion,
                            )
                        except DeteccionError:
                            pass
                    try:
                        tablero_actual = rectificar_tablero(frame, esquinas)
                    except DeteccionError:
                        tablero_actual = None
                    puntajes_diff = None
                    if (
                        seguimiento.iniciada
                        and tablero_referencia is not None
                        and tablero_actual is not None
                    ):
                        puntajes_diff, _ = detectar_diferencias_tablero(
                            tablero_referencia, tablero_actual
                        )
                    estaba_iniciada = seguimiento.iniciada
                    estaba_esperando_ia = seguimiento.esperando_tablero_ia
                    jugada = seguimiento.observar(
                        ultima_matriz, instante, puntajes_diff=puntajes_diff
                    )
                    if tablero_actual is not None and (
                        (not estaba_iniciada and seguimiento.iniciada)
                        or jugada
                        or (estaba_esperando_ia and not seguimiento.esperando_tablero_ia)
                    ):
                        tablero_referencia = a_gris(tablero_actual).copy()
                    if jugada:
                        emitir_beep()
                        print(f'[JUGADA] {jugada}')
                    if seguimiento.iniciada and seguimiento.es_turno_ia:
                        _ejecutar_respuesta_ia(vista)
                    elif seguimiento.tablero.is_game_over():
                        estado = (
                            describir_fin_partida(seguimiento.tablero, seguimiento.color_humano)
                            or seguimiento.estado
                        )
                    else:
                        estado = 'Seguimiento activo. Haz una jugada y retira la mano.'
            if ultimo_resultado is not None and ahora-ultimo_resultado > 1.5 and not pausa:
                resultado, ultima_matriz, ultimo_resultado = None, None, None
                seguimiento.interrumpir()
                if not movimiento_activo:
                    estado = 'Esperando un analisis reciente...'
            # El hilo de UI sólo captura y dibuja. Clasificación a máximo 10Hz,
            # búsqueda sin ancla a 1Hz; como máximo un trabajo, sin cola de video.
            intervalo = 0.10 if esquinas is not None else 1.0
            if not pausa and not movimiento_activo and ahora-ultimo_envio >= intervalo:
                if analisis.enviar(frame, templates, esquinas, ahora):
                    ultimo_envio = ahora
            if not pausa and not movimiento_activo:
                prog_conf, cand_conf = seguimiento.progreso_confirmacion(ahora)
            else:
                prog_conf, cand_conf = 0.0, None
            mensaje = 'PAUSA: ultima imagen analizada; pulsa Continuar para registrar jugadas.' if pausa else estado
            _mostrar_hud_ahora(
                vista,
                mensaje,
                mov_act=movimiento_activo,
                prog_act=prog_conf,
                cand_act=cand_conf,
            )
            tecla = cv2.waitKey(1) & 0xFF
            # Acepta mayúsculas y minúsculas, además de los botones del panel.
            accion = chr(tecla).lower() if tecla < 128 else ''
            if acciones:
                accion = acciones.pop(0)
            if tecla == 27 or accion == 'q' or ventana_cerrada(titulo):
                break
            if accion == 'c':
                if ultima_matriz is not None:
                    imprimir_matriz(ultima_matriz, blancas_abajo=seguimiento.blancas_abajo)
                else:
                    estado = 'Todavia no hay una posicion reconocida para imprimir.'
                if seguimiento.es_modo_ia:
                    print(
                        '\n'
                        + formatear_tablero(
                            seguimiento.tablero,
                            seguimiento.blancas_abajo,
                            seguimiento.color_humano,
                        )
                    )
            elif accion == 'u':
                analisis.invalidar()
                seguimiento.interrumpir()
                ultimo_envio = -10.0
                if seguimiento.tablero.is_game_over():
                    estado = 'La partida ya termino.'
                else:
                    print('\n[Manual] Escribe la jugada en SAN (ej. e4, Nf3) o UCI (ej. e2e4). Enter para cancelar:')
                    try:
                        jugada_txt = input('Jugada > ').strip()
                    except EOFError:
                        jugada_txt = ''
                    if jugada_txt:
                        try:
                            mov = _parsear_jugada_manual(seguimiento.tablero, jugada_txt)
                            etiqueta = seguimiento.aplicar_jugada(mov, es_ia=False)
                            seguimiento.iniciada = True
                            tablero_referencia = None
                            frame_anterior = None
                            emitir_beep()
                            print(f'[JUGADA] {etiqueta}')
                            estado = seguimiento.estado
                            if seguimiento.es_turno_ia:
                                _ejecutar_respuesta_ia(vista)
                        except ValueError as error:
                            estado = f'Jugada invalida: {error}'
                    else:
                        estado = 'Entrada manual cancelada.'
            elif accion in ('m', 'a', 'p', 'n', 'r'):
                analisis.invalidar()
                seguimiento.interrumpir()
                # Al pausar se conserva una vista explícitamente congelada.
                # Al reanudar o cambiar geometría se espera evidencia nueva.
                if accion != 'p' or pausa:
                    resultado, ultima_matriz, ultimo_resultado = None, None, None
                ultimo_envio = -10.0
                if accion == 'r':
                    rotacion_actual = siguiente_rotacion(rotacion_actual)
                    guardar_rotacion_camara(rotacion_actual)
                    esquinas, modo = None, 'Buscando'
                    tablero_referencia = None
                    frame_anterior = None
                    estado = f'Rotacion {rotacion_actual} deg guardada. Buscando tablero...'
                elif accion == 'm':
                    res_sel = seleccionar_esquinas(
                        frame,
                        blancas_abajo=seguimiento.blancas_abajo,
                        rotacion_inicial=rotacion_actual,
                        devolver_rotacion=True,
                    )
                    if res_sel is not None:
                        if isinstance(res_sel, tuple):
                            nuevas, frame_sel, nueva_rot = res_sel
                            rotacion_actual = nueva_rot
                        else:
                            nuevas, frame_sel = res_sel, frame
                        esquinas, modo = nuevas, 'Manual fijo'
                        tablero_referencia = None
                        frame_anterior = None
                        try:
                            guardar_calibracion_tablero(
                                nuevas,
                                forma_imagen=frame_sel.shape[:2],
                                blancas_abajo=seguimiento.blancas_abajo,
                                ruta=archivo_calibracion,
                            )
                        except DeteccionError:
                            pass
                        estado = 'Tablero marcado y guardado en calibracion_tablero.json.'
                    else:
                        estado = 'Seleccion cancelada; se conserva el encuadre anterior.'
                elif accion == 'a':
                    esquinas, modo = None, 'Buscando'
                    guardar_siguiente_auto = True
                    estado = 'Buscando otro encuadre...'
                elif accion == 'p':
                    pausa = not pausa
                    frame_anterior = None
                    estado = 'PAUSA: el video sigue, pero no se registran jugadas.' if pausa else 'Seguimiento reanudado.'
                elif accion == 'n':
                    seguimiento = SeguimientoPartida(
                        color_humano=color_humano,
                        blancas_abajo=seguimiento.blancas_abajo,
                        motor=motor,
                        controlador_robot=controlador_robot,
                        fen_inicial=fen_efectivo,
                        tiempo_confirmacion=(
                            TIEMPO_CONFIRMACION_VIVO
                            if tiempo_confirmacion is None and getattr(seguimiento, 'tiempo_confirmacion', 0.6) == TIEMPO_CONFIRMACION_VIVO
                            else (tiempo_confirmacion if tiempo_confirmacion is not None else 0.6)
                        ),
                    )
                    if isinstance(templates, Plantillas):
                        templates.partida_actual = seguimiento
                    tablero_referencia = getattr(templates, 'tablero_referencia', None)
                    frame_anterior = None
                    estado = 'Nueva partida: coloca las piezas segun la posicion configurada.'
    except KeyboardInterrupt:
        print('\nVolviendo al menu; se conserva la calibracion.')
    finally:
        analisis.cerrar()
        cap.release()
        cerrar_ventanas()


def _parsear_jugada_manual(tablero, texto):
    """Interpreta una jugada manual en formato SAN (e4, Nf3) o UCI (e2e4, e7e8q)."""
    candidato = texto.strip()
    try:
        return tablero.parse_san(candidato)
    except ValueError:
        pass
    try:
        mov = chess.Move.from_uci(candidato.lower())
        if mov in tablero.legal_moves:
            return mov
    except ValueError:
        pass
    raise ValueError(f'Jugada inválida o ilegal: {texto!r}')


def jugar_por_turnos(
    templates,
    fuente=None,
    color_humano=chess.WHITE,
    motor=None,
    controlador_robot=None,
    blancas_abajo=None,
    detector=None,
    captura_fn=None,
    fen_inicial=None,
    rotacion=None,
):
    """Partida interactiva Persona vs IA capturando el tablero turno a turno."""
    from deteccion_tablero import DetectorTablero

    orientacion = (color_humano == chess.WHITE) if blancas_abajo is None else bool(blancas_abajo)
    fen_efectivo = fen_inicial if fen_inicial is not None else getattr(templates, 'fen_inicial', None)
    seguimiento = SeguimientoPartida(
        color_humano=color_humano,
        blancas_abajo=orientacion,
        motor=motor,
        controlador_robot=controlador_robot,
        fen_inicial=fen_efectivo,
    )
    detector_propio = False
    if captura_fn is None and detector is None:
        detector = DetectorTablero(
            fuente_camara=fuente, blancas_abajo=orientacion, rotacion=rotacion
        )
        detector_propio = True
        if detector.archivo_calibracion.exists():
            try:
                detector.cargar_calibracion(respetar_orientacion=True)
            except DeteccionError:
                pass

    tablero_anterior = getattr(templates, 'tablero_referencia', None)

    bando_h = 'Blancas' if color_humano == chess.WHITE else 'Negras'
    modo_hw = (
        'Simulación'
        if (controlador_robot is None or controlador_robot.simulacion)
        else f'Scorbot ({controlador_robot.puerto})'
    )
    print(f'\n=== INICIO PARTIDA PERSONA vs IA ===')
    print(f'Humano: {bando_h} | Orientación abajo: {"Blancas" if orientacion else "Negras"} | Robot: {modo_hw}')
    print(formatear_tablero(seguimiento.tablero, orientacion, color_humano))

    try:
        while not seguimiento.tablero.is_game_over():
            if seguimiento.es_turno_ia:
                print('\n[IA] Calculando jugada...')
                resp_ia = seguimiento.ejecutar_turno_ia()
                if resp_ia is None:
                    break
                emitir_beep()
                print(f'[IA] Jugada: {resp_ia["etiqueta"]}')
                print(formatear_tablero(seguimiento.tablero, orientacion, color_humano))
                if (
                    detector is not None
                    and captura_fn is None
                    and controlador_robot is not None
                    and not controlador_robot.simulacion
                ):
                    try:
                        _, tablero_post_ia, _ = detector.capturar_y_rectificar(
                            usar_calibracion_previa=True
                        )
                        tablero_anterior = a_gris(tablero_post_ia).copy()
                    except DeteccionError:
                        tablero_anterior = None
                else:
                    tablero_anterior = None
                continue

            entrada = input(
                '\nTu turno -> Realiza tu jugada en el tablero y pulsa [Enter] para capturar '
                '(m: recalibrar, c: ver tablero, u <jugada>: respaldo manual, q: salir): '
            ).strip()
            cmd = entrada.lower()

            if cmd == 'q':
                print('[INFO] Partida interrumpida por el usuario.')
                break
            if cmd == 'c':
                print(formatear_tablero(seguimiento.tablero, orientacion, color_humano))
                continue
            if cmd == 'm':
                if detector is None:
                    print('[!] No hay detector de cámara activo en este modo.')
                    continue
                try:
                    detector.calibrar(manual=True, guardar=True)
                    tablero_anterior = None
                except DeteccionError as error:
                    print(f'[!] Error al recalibrar: {error}')
                continue
            if cmd.startswith('u '):
                try:
                    mov = _parsear_jugada_manual(seguimiento.tablero, entrada[2:].strip())
                    etiqueta = seguimiento.aplicar_jugada(mov, es_ia=False)
                    tablero_anterior = None
                    print(f'[Humano] {etiqueta}')
                    print(formatear_tablero(seguimiento.tablero, orientacion, color_humano))
                except ValueError as error:
                    print(f'[!] {error}. Reintenta.')
                continue
            if entrada != '':
                print('[!] Opción no reconocida. Usa Enter, m, c, u <jugada> o q.')
                continue

            try:
                if captura_fn is not None:
                    img = captura_fn()
                    if img is None:
                        print('[!] Captura cancelada. Reintenta.')
                        continue
                    validar_imagen(img)
                    if img.shape[:2] == (LADO_TABLERO, LADO_TABLERO):
                        tablero_rect = img
                    elif detector is not None:
                        esquinas = detector.detectar(img, usar_calibracion_previa=True)
                        tablero_rect = detector.rectificar(img, esquinas)
                    else:
                        tablero_rect, _ = preparar_tablero(img)
                else:
                    _, tablero_rect, _ = detector.capturar_y_rectificar(usar_calibracion_previa=True)

                matriz, _ = analizar_tablero(tablero_rect, templates)
                puntajes_diff = None
                if tablero_anterior is not None:
                    puntajes_diff, _ = detectar_diferencias_tablero(
                        tablero_anterior, tablero_rect
                    )
                etiqueta, mensaje = seguimiento.registrar_jugada_humana_desde_matriz(
                    matriz, puntajes_diff=puntajes_diff
                )
                if etiqueta is None:
                    print(f'[!] {mensaje}')
                    continue
                tablero_anterior = a_gris(tablero_rect).copy()
                emitir_beep()
                print(f'[Humano] {etiqueta}')
                print(formatear_tablero(seguimiento.tablero, orientacion, color_humano))
            except DeteccionError as error:
                print(f'[!] No se pudo leer el tablero ({error}). Ajusta el encuadre y reintenta.')

        if seguimiento.tablero.is_game_over():
            fin = describir_fin_partida(seguimiento.tablero, color_humano)
            print(f'\n=== FIN DE LA PARTIDA ===\n{fin}')
            if seguimiento.historial:
                print('Historial:')
                for item in seguimiento.historial:
                    print(' ', item)
    except (KeyboardInterrupt, EOFError):
        print('\n[INFO] Partida finalizada.')
    finally:
        if detector_propio and detector is not None:
            detector.cerrar()

    return seguimiento


def procesar_tablero(
    templates,
    fuente=None,
    en_vivo=False,
    color_humano=None,
    motor=None,
    controlador_robot=None,
    blancas_abajo=None,
    rotacion=None,
    fen_inicial=None,
    archivo_calibracion=ARCHIVO_CALIBRACION_TABLERO,
):
    if not en_vivo:
        cal_previa = cargar_calibracion_tablero(archivo_calibracion)
        esquinas_cfg, res_cfg = cal_previa if cal_previa is not None else (None, None)
        captura = capturar_desde_camara(
            'CAPTURA - Enter/C: automatico / M: manual / R: rotar / Q: cancelar',
            fuente,
            con_modo=True,
            rotacion=rotacion,
            esquinas_guardadas=esquinas_cfg,
            resolucion_guardada=res_cfg,
        )
        if captura is None:
            return
        imagen, manual = captura
        orient = getattr(templates, 'blancas_abajo', True) if blancas_abajo is None else bool(blancas_abajo)
        preparado = preparar_tablero_interactivo(
            imagen,
            forzar_manual=manual,
            blancas_abajo=orient,
            usar_calibracion_guardada=True,
            guardar_calibracion=True,
            archivo_calibracion=archivo_calibracion,
        )
        if preparado is None:
            return
        tablero, puntos, _ = preparado
        matriz, vista = analizar_tablero(tablero, templates)
        cv2.polylines(imagen, [puntos.astype(np.int32)], True, (255, 0, 0), 2)
        imprimir_matriz(matriz, blancas_abajo=orient)
        try:
            cv2.imshow('Tablero detectado', ajustar_vista(imagen))
            cv2.imshow('Piezas', vista)
            while cv2.waitKey(30) & 0xFF not in (27, ord('q'), 13, 32):
                if ventana_cerrada('Piezas') or ventana_cerrada('Tablero detectado'):
                    break
        finally:
            cerrar_ventanas()
        return
    analizar_en_vivo(
        templates,
        fuente,
        color_humano=color_humano,
        motor=motor,
        controlador_robot=controlador_robot,
        blancas_abajo=blancas_abajo,
        rotacion=rotacion,
        fen_inicial=fen_inicial,
        archivo_calibracion=archivo_calibracion,
    )


def _solicitar_fen_interactivo(fen_arg=None, tipo_default='estandar', fen_default=None):
    """Permite elegir posición estándar, un preset despejado o un FEN personalizado."""
    if fen_arg is not None:
        tablero = validar_fen(fen_arg)
        return None if tablero.fen() == chess.STARTING_FEN else tablero.fen()

    mapa_opcion_default = {
        'estandar': '1',
        'despejado': '2',
        'final': '3',
        'medio': '4',
        'personalizado': '5',
    }
    op_def = mapa_opcion_default.get(tipo_default or 'estandar', '1')

    print('\nModo de tablero inicial:')
    print('  [1] Posición inicial estándar (32 piezas)')
    print(f'  [2] {POSICIONES_PREDEFINIDAS["despejado"]["nombre"]}')
    print(f'  [3] {POSICIONES_PREDEFINIDAS["final"]["nombre"]}')
    print(f'  [4] {POSICIONES_PREDEFINIDAS["medio"]["nombre"]}')
    print('  [5] Ingresar string FEN personalizado')
    while True:
        sel = input(f'Elige modo de inicio (Enter={op_def}): ').strip()
        if sel == '':
            if op_def == '5' and fen_default:
                return validar_fen(fen_default).fen()
            sel = op_def
        if sel == '1':
            return None
        if sel == '2':
            return POSICIONES_PREDEFINIDAS['despejado']['fen']
        if sel == '3':
            return POSICIONES_PREDEFINIDAS['final']['fen']
        if sel == '4':
            return POSICIONES_PREDEFINIDAS['medio']['fen']
        if sel == '5':
            while True:
                fen_txt = input('Pega el FEN (o vacío para volver): ').strip()
                if not fen_txt:
                    break
                try:
                    return validar_fen(fen_txt).fen()
                except ValueError as error:
                    print(f'[!] {error}')
        else:
            print('Opción inválida. Elige de 1 a 5.')


def configurar_partida_interactiva(
    args=None,
    forzar_interactivo=False,
    ruta_config=ARCHIVO_CAMARA_CONFIG,
):
    """Carga o solicita preferencias de partida y las guarda en camara_config.json."""
    prefs = leer_preferencias_partida(ruta_config)
    usar_guardadas = (not forzar_interactivo) and prefs['tiene_preferencias']
    debug = bool(getattr(args, 'debug', False)) if args is not None else False

    color_arg = getattr(args, 'color', None) if args is not None else None
    if color_arg == 'blancas':
        color_humano = chess.WHITE
    elif color_arg == 'negras':
        color_humano = chess.BLACK
    elif usar_guardadas:
        color_humano = chess.WHITE if prefs['color'] == 'blancas' else chess.BLACK
    else:
        default_col = '2' if prefs['color'] == 'negras' else '1'
        nom_def_col = 'Negras' if default_col == '2' else 'Blancas'
        while True:
            eleccion = input(
                f'\n¿Con qué color deseas jugar? [1] Blancas  [2] Negras (Enter={nom_def_col}): '
            ).strip().lower()
            if eleccion == '':
                eleccion = default_col
            if eleccion in ('1', 'b', 'blancas'):
                color_humano = chess.WHITE
                break
            if eleccion in ('2', 'n', 'negras'):
                color_humano = chess.BLACK
                break
            print('Opción inválida. Elige 1 (Blancas) o 2 (Negras).')

    blancas_abajo = color_humano == chess.WHITE

    if getattr(args, 'simulacion', False):
        simulacion = True
    elif getattr(args, 'scorbot', False):
        simulacion = False
    elif usar_guardadas:
        simulacion = prefs['modo_robot'] != 'scorbot'
    else:
        default_rob = '2' if prefs['modo_robot'] == 'scorbot' else '1'
        while True:
            modo = input(
                f'Modo de robot: [1] Simulación (sin hardware)  [2] Scorbot conectado (Enter={default_rob}): '
            ).strip().lower()
            if modo == '':
                modo = default_rob
            if modo in ('1', 's', 'simulacion'):
                simulacion = True
                break
            if modo in ('2', 'r', 'scorbot'):
                simulacion = False
                break
            print('Opción inválida. Elige 1 (Simulación) o 2 (Scorbot).')

    puerto = getattr(args, 'puerto', None) if args is not None else None
    if not simulacion:
        if puerto is None:
            puertos = obtener_puertos()
            if not puertos:
                print('[!] No se detectaron puertos USB-Serial. Cambiando a modo simulación.')
                simulacion = True
            elif len(puertos) == 1:
                puerto = puertos[0]
            else:
                print('Puertos USB-Serial detectados:')
                for idx, p in enumerate(puertos, 1):
                    print(f'  [{idx}] {p}')
                sel = input('Elige índice del puerto (Enter=1): ').strip()
                puerto = puertos[int(sel) - 1] if sel.isdecimal() and 1 <= int(sel) <= len(puertos) else puertos[0]

    apertura_cfg, plantilla_cfg = leer_config_pinza(ruta_config)
    apertura_arg = getattr(args, 'apertura_pinza', None) if args is not None else None
    if apertura_arg is not None:
        apertura_pinza = None if int(apertura_arg) >= 100 else int(apertura_arg)
        if apertura_pinza is not None and not (1 <= apertura_pinza <= 99):
            raise ValueError('La apertura de pinza debe estar entre 1 y 100.')
    elif usar_guardadas or (
        args is not None
        and (getattr(args, 'simulacion', False) or getattr(args, 'scorbot', False))
    ):
        apertura_pinza = apertura_cfg
    else:
        actual_txt = (
            f'{apertura_cfg}% ({resolver_comando_apertura(apertura_cfg, plantilla_cfg)})'
            if apertura_cfg is not None
            else 'OPEN completo'
        )
        resp_ap = input(
            f'Apertura de pinza al soltar [1-99 % parcial, 100/max=OPEN] (Enter={actual_txt}): '
        ).strip().lower()
        if resp_ap == '':
            apertura_pinza = apertura_cfg
        elif resp_ap in ('100', 'max', 'open'):
            apertura_pinza = None
        elif resp_ap.isdecimal() and 1 <= int(resp_ap) <= 99:
            apertura_pinza = int(resp_ap)
        else:
            print('[!] Valor no válido, se mantiene la configuración actual.')
            apertura_pinza = apertura_cfg

    controlador = ControladorScorbot(
        simulacion=simulacion,
        puerto=puerto,
        apertura_pinza=apertura_pinza,
        comando_apertura=plantilla_cfg,
        mostrar_serial=debug,
    )
    if not controlador.conectar():
        resp = input('No se pudo conectar con el Scorbot. ¿Continuar en modo simulación? [S/n]: ').strip().lower()
        if resp in ('', 's', 'si'):
            controlador = ControladorScorbot(
                simulacion=True,
                apertura_pinza=apertura_pinza,
                comando_apertura=plantilla_cfg,
                mostrar_serial=debug,
            )
            controlador.conectar()

    fen_arg = getattr(args, 'fen', None) if args is not None else None
    if fen_arg is not None:
        fen_inicial = _solicitar_fen_interactivo(fen_arg=fen_arg)
    elif usar_guardadas and prefs['tipo_tablero'] is not None:
        fen_inicial = prefs['fen']
    else:
        fen_inicial = _solicitar_fen_interactivo(
            tipo_default=prefs['tipo_tablero'] or 'estandar',
            fen_default=prefs['fen'],
        )

    tipo_tablero = _inferir_tipo_tablero(fen_inicial)
    guardar_preferencias_partida(
        color=color_humano,
        modo_robot='simulacion' if controlador.simulacion else 'scorbot',
        apertura_pinza=apertura_pinza,
        tipo_tablero=tipo_tablero,
        fen=fen_inicial,
        ruta=ruta_config,
    )

    profundidad = getattr(args, 'profundidad', 3) if args is not None else 3
    motor = MotorAjedrez(profundidad=profundidad)
    print(f'[OK] Motor IA activo: {motor.nombre_motor}')
    print(f'[OK] Comando de apertura de pinza: {controlador.comando_abrir_pinza}')
    print(
        f'[OK] Orientación configurada: {"Blancas" if blancas_abajo else "Negras"} abajo '
        f'({"a8" if blancas_abajo else "h1"} arriba a la izquierda).'
    )
    if fen_inicial:
        print(f'[OK] Posición inicial personalizada (FEN): {fen_inicial}')
    return color_humano, blancas_abajo, motor, controlador, fen_inicial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camara', help='Índice USB/webcam (0, 1, ...) o URL de cámara IP. '
                                         'Si se omite se usa camara_config.json')
    parser.add_argument('--seleccionar-camara', action='store_true',
                        help='Escanea los índices 0-4, muestra cada cámara y guarda la elegida en camara_config.json')
    parser.add_argument('--rotacion', type=int, choices=ROTACIONES_VALIDAS,
                        help='Rotación fija de cámara en grados (0, 90, 180, 270); se guarda en camara_config.json.')
    parser.add_argument('--fen', help='FEN inicial o preset (despejado, final, medio) para iniciar sin las 32 piezas.')
    parser.add_argument('--apertura-pinza', type=int,
                        help='Apertura parcial de la pinza en %% (1-99) o 100 para OPEN completo.')
    parser.add_argument('--color', choices=('blancas', 'negras'),
                        help='Color inicial del jugador humano.')
    parser.add_argument('--simulacion', action='store_true',
                        help='Ejecuta sin hardware Scorbot (imprime comandos ACL en consola).')
    parser.add_argument('--scorbot', action='store_true',
                        help='Conecta físicamente con el controlador Scorbot por puerto serial.')
    parser.add_argument('--puerto', help='Puerto serial explícito para Scorbot (ej. /dev/cu.usbserial-XXXX).')
    parser.add_argument('--profundidad', type=int, default=3,
                        help='Profundidad de búsqueda del motor integrado Python (por defecto 3).')
    parser.add_argument('--debug', action='store_true',
                        help='Muestra logs crudos del puerto serial (<- [Robot]:) para depuración.')
    args = parser.parse_args()
    if args.rotacion is not None:
        guardar_rotacion_camara(args.rotacion)
    fuente = int(args.camara) if args.camara is not None and args.camara.isdecimal() else args.camara
    if args.seleccionar_camara:
        try:
            indice = seleccionar_camara_interactiva()
        except (DeteccionError, EOFError, KeyboardInterrupt) as error:
            print(f'[!] {error}')
            return
        if fuente is None:
            fuente = indice

    templates = None
    color_humano, blancas_abajo, motor, controlador_robot, fen_inicial = configurar_partida_interactiva(args)
    rotacion = args.rotacion
    try:
        while True:
            limpiar_consola()
            print(formatear_encabezado_menu(color_humano, controlador_robot, fen_inicial, rotacion=rotacion))
            print(
                '1. Jugar Persona vs IA en vivo (cámara continua)\n'
                '2. Jugar Persona vs IA por turnos (captura por foto)\n'
                '3. Aprender piezas (calibrar posición configurada)\n'
                '4. Analizar una foto (depuración)\n'
                '5. Cambiar configuración (color / Scorbot / pinza / FEN)\n'
                '6. Recalibrar 4 esquinas del tablero (sobrescribir calibracion_tablero.json)\n'
                '7. Salir'
            )
            opcion = input('Opción: ').strip()
            if opcion == '7':
                break
            try:
                if opcion == '3':
                    nuevas = cargar_templates(
                        fuente,
                        blancas_abajo=blancas_abajo,
                        fen_inicial=fen_inicial,
                        rotacion=rotacion,
                    )
                    if nuevas is not None:
                        templates = nuevas
                elif opcion == '6':
                    nuevas = cargar_templates(
                        fuente,
                        blancas_abajo=blancas_abajo,
                        fen_inicial=fen_inicial,
                        rotacion=rotacion,
                        ignorar_calibracion_guardada=True,
                    )
                    if nuevas is not None:
                        templates = nuevas
                elif opcion == '5':
                    controlador_robot.desconectar()
                    motor.cerrar()
                    orient_anterior = blancas_abajo
                    fen_anterior = fen_inicial
                    args_reconfig = argparse.Namespace(debug=args.debug, profundidad=args.profundidad)
                    color_humano, blancas_abajo, motor, controlador_robot, fen_inicial = configurar_partida_interactiva(
                        args_reconfig, forzar_interactivo=True
                    )
                    if templates is not None and (orient_anterior != blancas_abajo or fen_anterior != fen_inicial):
                        print('[!] Cambió la orientación o el FEN del tablero: debes recalibrar las piezas.')
                        templates = None
                elif opcion in ('1', '2', '4'):
                    if templates is None:
                        templates = cargar_templates(
                            fuente,
                            blancas_abajo=blancas_abajo,
                            fen_inicial=fen_inicial,
                            rotacion=rotacion,
                        )
                    if templates is not None:
                        if opcion == '1':
                            analizar_en_vivo(
                                templates,
                                fuente,
                                color_humano=color_humano,
                                motor=motor,
                                controlador_robot=controlador_robot,
                                blancas_abajo=blancas_abajo,
                                rotacion=rotacion,
                                fen_inicial=fen_inicial,
                                tiempo_confirmacion=TIEMPO_CONFIRMACION_VIVO,
                            )
                        elif opcion == '2':
                            jugar_por_turnos(
                                templates,
                                fuente,
                                color_humano=color_humano,
                                motor=motor,
                                controlador_robot=controlador_robot,
                                blancas_abajo=blancas_abajo,
                                fen_inicial=fen_inicial,
                                rotacion=rotacion,
                            )
                        else:
                            procesar_tablero(
                                templates,
                                fuente,
                                en_vivo=False,
                                blancas_abajo=blancas_abajo,
                                rotacion=rotacion,
                                fen_inicial=fen_inicial,
                            )
                else:
                    print('Elige una opción de 1 a 7.')
            except (DeteccionError, cv2.error) as error:
                print(f'[!] {error}')
                input('Pulsa Enter para continuar...')
    except (KeyboardInterrupt, EOFError):
        print('\nSaliendo.')
    finally:
        controlador_robot.desconectar()
        motor.cerrar()
        cerrar_ventanas()


if __name__ == '__main__':
    main()
