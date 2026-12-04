"""Pruebas sin cámara: python -m unittest discover -s Proyecto -v."""
import unittest
from contextlib import ExitStack
from unittest.mock import patch, Mock

import cv2
import numpy as np

import CamTab as ct


LETRAS = dict(zip(('TOR', 'CAB', 'ALF', 'REI', 'REY', 'PEO'), 'RNBQKP'))


def tablero_sintetico(posicion=None):
    tablero = np.zeros((512, 512), np.uint8)
    for fila in range(8):
        for col in range(8):
            cv2.rectangle(tablero, (col*64, fila*64), (col*64+63, fila*64+63),
                          220 if (fila+col) % 2 == 0 else 95, -1)
    if posicion is None:
        posicion = {}
        for fila in (0, 1, 6, 7):
            for col in range(8):
                tipo = ct.NOMBRES[col] if fila in (0, 7) else 'PEO'
                posicion[fila, col] = tipo + ('_N' if fila < 2 else '_B')
    for (fila, col), pieza in posicion.items():
        tipo, bando = pieza.split('_')
        texto = LETRAS[tipo]
        origen = (col*64+20, fila*64+44)
        # Símbolos con contorno permiten contraste en ambos fondos.
        cv2.putText(tablero, texto, origen, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    245 if bando == 'N' else 15, 5, cv2.LINE_AA)
        cv2.putText(tablero, texto, origen, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    15 if bando == 'N' else 245, 2, cv2.LINE_AA)
    return tablero, posicion


def escena_perspectiva(tablero):
    origen = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
    destino = np.float32([[100, 70], [610, 110], [575, 610], [65, 555]])
    matriz = cv2.getPerspectiveTransform(origen, destino)
    escena = cv2.warpPerspective(tablero, matriz, (700, 700), borderValue=245)
    cv2.polylines(escena, [destino.astype(np.int32)], True, 20, 3)
    return escena, destino


class PruebasCamTab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tablero, cls.posicion = tablero_sintetico()
        cls.templates = ct.calibrar_tablero(cls.tablero)

    def test_recortes_invalidos_y_limites(self):
        imagen = np.zeros((17, 19), np.uint8)
        self.assertEqual(ct.recorte_seguro(imagen, -8, -3, 99, 100).shape, (17, 19))
        for limites in ((20, 0, 30, 10), (5, 5, 4, 4), (0, 0, 0, 2), (np.nan, 0, 9, 9)):
            with self.subTest(limites=limites), self.assertRaises(ct.DeteccionError):
                ct.recorte_seguro(imagen, *limites)
        for imagen_mala in (None, np.zeros((0, 3), np.uint8), np.zeros((2, 2, 4), np.uint8)):
            with self.assertRaises(ct.DeteccionError):
                ct.preparar_tablero(imagen_mala)

    def test_cuadricula_cubre_todos_los_pixeles(self):
        imagen = np.zeros((523, 517), np.uint8)
        total = sum(ct.extraer_casilla(imagen, f, c).size for f in range(8) for c in range(8))
        self.assertEqual(total, imagen.size)
        with self.assertRaises(ct.DeteccionError):
            ct.extraer_casilla(imagen, 8, 0)

    def test_perspectiva_y_margenes(self):
        escena, esquinas = escena_perspectiva(self.tablero)
        tablero, detectadas = ct.preparar_tablero(escena)
        self.assertEqual(tablero.shape, (512, 512))
        self.assertLess(np.max(np.linalg.norm(detectadas-esquinas, axis=1)), 8)
        self.assertGreater(ct.puntuacion_cuadricula(tablero), 0.8)

    def test_ruido_y_rectangulo_no_son_tablero(self):
        ruido = np.random.default_rng(42).integers(0, 256, (512, 512), dtype=np.uint8)
        rectangulo = np.full((512, 512), 220, np.uint8)
        cv2.rectangle(rectangulo, (30, 30), (480, 480), 20, 4)
        for imagen in (ruido, rectangulo, np.zeros((128, 128), np.uint8), np.ones((12, 12), np.uint8)):
            with self.assertRaises(ct.DeteccionError):
                ct.preparar_tablero(imagen)

    def test_tablero_sin_marco_sobre_papel(self):
        for fondo in (220, 245):
            escena = cv2.copyMakeBorder(self.tablero, 80, 80, 80, 80,
                                        cv2.BORDER_CONSTANT, value=fondo)
            _, esquinas = ct.preparar_tablero(escena)
            esperado = np.float32([[80, 80], [591, 80], [591, 591], [80, 591]])
            self.assertLess(np.max(np.linalg.norm(esquinas-esperado, axis=1)), 5)

    def test_flujo_completo_cambio_perspectiva_luz_y_ruido(self):
        escena, _ = escena_perspectiva(self.tablero)
        inicial, _ = ct.preparar_tablero(escena)
        templates = ct.calibrar_tablero(inicial)
        posicion = self.posicion.copy()
        posicion[4, 4] = posicion.pop((6, 4))
        movido, _ = tablero_sintetico(posicion)
        origen = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
        destino = np.float32([[75, 95], [590, 70], [620, 580], [100, 620]])
        escena = cv2.warpPerspective(movido, cv2.getPerspectiveTransform(origen, destino),
                                     (700, 700), borderValue=245)
        cv2.polylines(escena, [destino.astype(np.int32)], True, 20, 3)
        ruido = np.random.default_rng(15).normal(0, 1, escena.shape)
        escena = np.clip(escena.astype(float)*.85+10+ruido, 0, 255).astype(np.uint8)
        actual, _ = ct.preparar_tablero(escena)
        matriz, _ = ct.analizar_tablero(actual, templates)
        desconocidas = 0
        for fila in range(8):
            for col in range(8):
                esperado = posicion.get((fila, col), '')
                if matriz[fila][col] == '?':
                    self.assertTrue(esperado)  # Nunca ocupar un vacío por ruido.
                    desconocidas += 1
                else:
                    self.assertEqual(matriz[fila][col], esperado, (fila, col))
        # Se permite rechazar una pieza ambigua, pero ninguna identidad falsa.
        self.assertLessEqual(desconocidas, 1)

    def test_esquinas_invalidas(self):
        for puntos in ([[0, 0]]*4, [[0, 0], [512, 0], [511, 511], [0, 511]], [[np.inf, 0]]*4):
            with self.assertRaises(ct.DeteccionError):
                ct.rectificar_tablero(self.tablero, puntos)

    def test_calibracion_y_reconocimiento_inicial(self):
        self.assertEqual(len(self.templates), 32)
        matriz, _ = ct.analizar_tablero(self.tablero, self.templates)
        for fila in range(8):
            for col in range(8):
                self.assertEqual(matriz[fila][col], self.posicion.get((fila, col), ''), (fila, col))

    def test_calibracion_ignora_un_vacio_con_textura_atipica(self):
        tablero, _ = tablero_sintetico()
        # Una coordenada impresa puede tener más bordes que varias piezas.
        # El umbral debe resistir un atípico y aprender la tendencia central.
        cv2.putText(tablero, 'A8', (3*64+4, 3*64+40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, 15, 2, cv2.LINE_AA)
        templates = ct.calibrar_tablero(tablero)
        self.assertTrue(templates.piezas_mas_bordes)
        self.assertGreater(templates.umbral_ocupacion, 0)

    def test_calibracion_incompleta_rechazada(self):
        posicion = self.posicion.copy()
        del posicion[1, 3]
        incompleto, _ = tablero_sintetico(posicion)
        with self.assertRaises(ct.DeteccionError):
            ct.calibrar_tablero(incompleto)

    def test_movimiento_a_otro_color_y_captura(self):
        posicion = self.posicion.copy()
        posicion[4, 4] = posicion.pop((6, 4))  # e2-e4
        posicion[3, 3] = posicion.pop((0, 3))  # dama sobre otro color
        del posicion[1, 0]
        tablero, _ = tablero_sintetico(posicion)
        matriz, _ = ct.analizar_tablero(tablero, self.templates)
        for fila in range(8):
            for col in range(8):
                self.assertEqual(matriz[fila][col], posicion.get((fila, col), ''), (fila, col))

    def test_busqueda_con_desplazamiento(self):
        casilla = ct.extraer_casilla(self.tablero, 6, 0)
        trasladada = cv2.warpAffine(casilla, np.float32([[1, 0, 4], [0, 1, -3]]), (64, 64), borderValue=220)
        self.assertEqual(ct.identificar_pieza(ct.nucleo_casilla(trasladada, .10), self.templates), 'PEO_B')

    def test_plantilla_constante_y_ambiguedad(self):
        imagen = np.full((40, 40), 200, np.uint8)
        self.assertEqual(ct.identificar_pieza(imagen, {'TOR_N': imagen}), '?')
        template = self.templates['TOR_N']
        self.assertEqual(ct.identificar_pieza(template, {'TOR_N': template, 'ALF_N': template}), '?')

    def test_camara_fallida_libera_recursos(self):
        cap = Mock()
        cap.isOpened.return_value = False
        with patch.object(ct.cv2, 'VideoCapture', return_value=cap):
            with self.assertRaises(ct.DeteccionError):
                ct.abrir_camara(0)
        cap.release.assert_called_once()

    def test_captura_manual_entrega_frame_completo_y_modo(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        cap = Mock()
        cap.read.return_value = (True, frame)
        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
            stack.enter_context(patch.object(ct, 'leer_rotacion_camara', return_value=0))
            stack.enter_context(patch.object(ct.cv2, 'imshow'))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', return_value=ord('m')))
            imagen, manual = ct.capturar_desde_camara('Prueba', 0, con_modo=True)
        self.assertTrue(manual)
        np.testing.assert_array_equal(imagen, frame)
        self.assertEqual(np.count_nonzero(imagen), 0)
        cap.release.assert_called_once()

    def test_camara_conserva_todo_el_encuadre(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[20, 20] = (13, 24, 35)
        original = frame.copy()
        visor, vista = ct.vista_camara(frame)
        np.testing.assert_array_equal(visor, original)
        self.assertLessEqual(vista.shape[0], 700)
        self.assertLessEqual(vista.shape[1], 1120)
        np.testing.assert_allclose(ct.punto_desde_vista(0, 0, vista, frame), [0, 0])
        np.testing.assert_allclose(ct.punto_desde_vista(vista.shape[1]-1, vista.shape[0]-1, vista, frame), [1919, 1079])
        with self.assertRaises(ct.DeteccionError):
            ct.punto_desde_vista(vista.shape[1], 0, vista, frame)
        np.testing.assert_array_equal(frame, original)

    def test_seleccion_manual_usa_clics_a_resolucion_original(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        clics = [(100, 70), (900, 70), (900, 550), (100, 550)]
        callbacks = []
        llamadas = 0

        def teclado(_):
            nonlocal llamadas
            llamadas += 1
            if llamadas == 1:
                for x, y in clics:
                    callbacks[0](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                return -1
            return 13

        with ExitStack() as stack:
            for nombre in ('namedWindow', 'imshow', 'destroyWindow'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct.cv2, 'getWindowProperty', return_value=1))
            stack.enter_context(patch.object(ct.cv2, 'setMouseCallback', side_effect=lambda nombre, cb: callbacks.append(cb)))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=teclado))
            puntos = ct.seleccionar_esquinas(frame)
        esperado = [ct.punto_desde_vista(x, y, ct.ajustar_vista(frame), frame) for x, y in clics]
        np.testing.assert_allclose(puntos, esperado, rtol=1e-6)

    def test_cancelar_seleccion_manual(self):
        with ExitStack() as stack:
            for nombre in ('namedWindow', 'imshow', 'setMouseCallback', 'destroyWindow'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', return_value=ord('q')))
            self.assertIsNone(ct.seleccionar_esquinas(self.tablero))

    def test_fallo_automatico_ofrece_manual(self):
        escena, esquinas = escena_perspectiva(self.tablero)
        with patch.object(ct, 'preparar_tablero', side_effect=ct.DeteccionError('Sin grilla')), patch.object(ct, 'seleccionar_esquinas', return_value=esquinas) as selector:
            tablero, puntos, manual = ct.preparar_tablero_interactivo(escena)
        self.assertTrue(manual)
        self.assertEqual(tablero.shape, (512, 512))
        np.testing.assert_array_equal(puntos, esquinas)
        selector.assert_called_once()
        with patch.object(ct, 'preparar_tablero') as automatico, patch.object(ct, 'seleccionar_esquinas', return_value=None):
            self.assertIsNone(ct.preparar_tablero_interactivo(escena, forzar_manual=True))
            automatico.assert_not_called()

    def test_manual_no_repite_rechazo_de_grilla_ni_omite_ocupacion(self):
        with patch.object(ct, 'puntuacion_cuadricula', return_value=0):
            with self.assertRaises(ct.DeteccionError):
                ct.calibrar_tablero(self.tablero)
            self.assertEqual(len(ct.calibrar_tablero(self.tablero, cuadricula_confirmada=True)), 32)
            vacio, _ = tablero_sintetico({})
            with self.assertRaises(ct.DeteccionError):
                ct.calibrar_tablero(vacio, cuadricula_confirmada=True)

    def test_en_vivo_invalida_esquinas_si_cambia_resolucion(self):
        cap = Mock()
        frame = cv2.cvtColor(self.tablero, cv2.COLOR_GRAY2BGR)
        otro = cv2.resize(frame, (640, 480))
        cap.read.side_effect = [(True, frame), (True, otro), (True, otro)]
        puntos = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
        with ExitStack() as stack:
            asincrono = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
            asincrono.recibir.return_value = None
            stack.enter_context(patch.object(ct, 'cargar_calibracion_tablero', return_value=None))
            stack.enter_context(patch.object(ct, 'guardar_calibracion_tablero'))
            stack.enter_context(patch.object(ct, 'leer_rotacion_camara', return_value=0))
            stack.enter_context(patch.object(ct.cv2, 'namedWindow'))
            stack.enter_context(patch.object(ct.cv2, 'setMouseCallback'))
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
            stack.enter_context(patch.object(ct, 'preparar_tablero', side_effect=ct.DeteccionError('Sin grilla')))
            stack.enter_context(patch.object(ct, 'seleccionar_esquinas', return_value=puntos))
            stack.enter_context(patch.object(ct.cv2, 'imshow'))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[ord('m'), ord('c'), ord('q')]))
            stack.enter_context(patch.object(ct.time, 'monotonic', side_effect=range(1, 20)))
            imprimir = stack.enter_context(patch.object(ct, 'imprimir_matriz'))
            rectificar = stack.enter_context(patch.object(ct, 'rectificar_tablero'))
            ct.procesar_tablero(self.templates, 0, en_vivo=True)
            imprimir.assert_not_called()
            rectificar.assert_not_called()
        cap.release.assert_called_once()

    def test_fallo_lectura_libera_camara(self):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.read.return_value = (False, None)
        with patch.object(ct.cv2, 'VideoCapture', return_value=cap), patch.object(ct, 'cerrar_ventanas'):
            with self.assertRaises(ct.DeteccionError):
                ct.capturar_desde_camara('Prueba', 0)
        cap.release.assert_called_once()

    def test_config_camara_conserva_claves_y_rotacion(self):
        import tempfile
        from pathlib import Path
        from comunicacion_serial import guardar_config_pinza, leer_config_pinza

        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / 'camara_config.json'
            ct.guardar_config_camara(2, ruta=ruta)
            ct.guardar_rotacion_camara(90, ruta=ruta)
            guardar_config_pinza(45, ruta=ruta)

            self.assertEqual(ct.leer_config_camara(ruta), 2)
            self.assertEqual(ct.leer_rotacion_camara(ruta), 90)
            self.assertEqual(leer_config_pinza(ruta)[0], 45)
            with self.assertRaises(ValueError):
                ct.normalizar_rotacion(45)

    def test_rotar_frame_y_rotacion_interactiva(self):
        img = np.zeros((10, 20, 3), np.uint8)
        img[0, 0] = (1, 2, 3)
        self.assertEqual(ct.rotar_frame(img, 0).shape, (10, 20, 3))
        r90 = ct.rotar_frame(img, 90)
        self.assertEqual(r90.shape, (20, 10, 3))
        self.assertEqual(tuple(r90[0, 9]), (1, 2, 3))
        self.assertEqual(ct.rotar_frame(img, 180).shape, (10, 20, 3))
        self.assertEqual(ct.rotar_frame(img, 270).shape, (20, 10, 3))

        # Tecla 'r' durante capturar_desde_camara rota el frame devuelto y guarda config
        cap = Mock()
        cap.read.return_value = (True, img.copy())
        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
            stack.enter_context(patch.object(ct, 'leer_rotacion_camara', return_value=0))
            guardar_rot = stack.enter_context(patch.object(ct, 'guardar_rotacion_camara'))
            stack.enter_context(patch.object(ct.cv2, 'imshow'))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[ord('r'), ord('c')]))
            capturado = ct.capturar_desde_camara('Rotar', 0)
        self.assertEqual(capturado.shape, (20, 10, 3))
        guardar_rot.assert_called_once_with(90)

        # Tecla 'r' en seleccionar_esquinas rota la imagen antes de marcar
        frame_grande = np.zeros((480, 640, 3), np.uint8)
        clics = [(50, 50), (350, 50), (350, 350), (50, 350)]
        callbacks = []
        llamadas = 0

        def teclado(_):
            nonlocal llamadas
            llamadas += 1
            if llamadas == 1:
                return ord('r')
            if llamadas == 2:
                for x, y in clics:
                    callbacks[0](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
                return -1
            return 13

        with ExitStack() as stack:
            for nombre in ('namedWindow', 'imshow', 'destroyWindow'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct.cv2, 'getWindowProperty', return_value=1))
            stack.enter_context(patch.object(ct.cv2, 'setMouseCallback', side_effect=lambda n, cb: callbacks.append(cb)))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=teclado))
            guardar_rot2 = stack.enter_context(patch.object(ct, 'guardar_rotacion_camara'))
            puntos, img_rot, rot_final = ct.seleccionar_esquinas(
                frame_grande, rotacion_inicial=0, devolver_rotacion=True
            )
        self.assertEqual(rot_final, 90)
        self.assertEqual(img_rot.shape, (640, 480, 3))
        self.assertEqual(puntos.shape, (4, 2))
        guardar_rot2.assert_called_once_with(90)

    def test_calibracion_desde_fen_parcial_sin_exigir_32_piezas(self):
        import chess
        from partida import POSICIONES_PREDEFINIDAS, matriz_posicion

        for clave in ('final', 'despejado'):
            fen = POSICIONES_PREDEFINIDAS[clave]['fen']
            tablero_chess = chess.Board(fen)
            esperada = matriz_posicion(tablero_chess, blancas_abajo=True)
            pos = {(f, c): esperada[f][c] for f in range(8) for c in range(8) if esperada[f][c]}
            img, _ = tablero_sintetico(pos)
            templates = ct.calibrar_tablero(img, fen_inicial=fen)
            self.assertEqual(len(templates), len(tablero_chess.piece_map()))
            self.assertEqual(templates.fen_inicial, tablero_chess.fen())
            self.assertIsNotNone(templates.tablero_referencia)
            matriz, _ = ct.analizar_tablero(img, templates)
            self.assertEqual(tuple(tuple(f) for f in matriz), esperada)

    def test_detectar_diferencias_tablero_compensa_luz(self):
        import chess
        from partida import POSICIONES_PREDEFINIDAS, matriz_posicion

        fen = POSICIONES_PREDEFINIDAS['final']['fen']
        b = chess.Board(fen)
        esp1 = matriz_posicion(b, blancas_abajo=True)
        img1, _ = tablero_sintetico({(f, c): esp1[f][c] for f in range(8) for c in range(8) if esp1[f][c]})

        b.push_uci('f3f5')
        esp2 = matriz_posicion(b, blancas_abajo=True)
        img2, _ = tablero_sintetico({(f, c): esp2[f][c] for f in range(8) for c in range(8) if esp2[f][c]})
        # Cambio global de brillo (+25) en todo el tablero
        img2_luz = np.clip(img2.astype(np.int16) + 25, 0, 255).astype(np.uint8)

        _, cambiadas = ct.detectar_diferencias_tablero(img1, img2_luz)
        # f3 -> (5, 5), f5 -> (3, 5)
        self.assertEqual(cambiadas, {(5, 5), (3, 5)})

    def test_detector_tablero_aplica_rotacion(self):
        from deteccion_tablero import DetectorTablero

        frame = np.zeros((240, 320, 3), np.uint8)
        frame[0, 0] = (10, 20, 30)
        det = DetectorTablero(fuente_camara=0, rotacion=90)
        with patch.object(det, 'abrir', return_value=Mock()), patch(
            'deteccion_tablero._leer_frame_con_timeout', return_value=frame
        ):
            capturado = det.capturar()
        self.assertEqual(capturado.shape, (320, 240, 3))
        with patch('deteccion_tablero.guardar_rotacion_camara') as guardar_rot:
            nueva = det.rotar_siguiente(guardar=True)
        self.assertEqual(nueva, 180)
        guardar_rot.assert_called_once_with(180)

    def test_detector_automatico_tablero_azul_beige_sin_marco_con_piezas(self):
        from deteccion_tablero import DetectorTablero

        # Tablero 8x8 azul acero y beige sin marco negro exterior, con piezas de madera
        tablero_bgr = np.zeros((512, 512, 3), dtype=np.uint8)
        for fila in range(8):
            for col in range(8):
                color = (195, 222, 238) if (fila + col) % 2 == 0 else (165, 115, 70)
                cv2.rectangle(
                    tablero_bgr,
                    (col * 64, fila * 64),
                    (col * 64 + 63, fila * 64 + 63),
                    color,
                    -1,
                )
        # Piezas de madera (tonos café claros y oscuros) encima, incluso tapando esquinas
        piezas = [
            (0, 0, (125, 165, 195)),
            (0, 7, (70, 95, 130)),
            (3, 4, (130, 170, 200)),
            (4, 3, (65, 90, 125)),
            (7, 0, (135, 175, 205)),
            (7, 7, (60, 85, 120)),
        ]
        for fila, col, color_p in piezas:
            centro = (col * 64 + 32, fila * 64 + 32)
            cv2.circle(tablero_bgr, centro, 16, color_p, -1)
            cv2.circle(tablero_bgr, centro, 16, (40, 55, 80), 2)

        # Hoja blanca alrededor sin marco negro y mesa de cartón café en los bordes
        papel = cv2.copyMakeBorder(
            tablero_bgr, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=(242, 244, 245)
        )
        escena = np.full((760, 960, 3), (85, 125, 165), dtype=np.uint8)
        src = np.float32([[48, 48], [559, 48], [559, 559], [48, 559]])
        esquinas_reales = np.float32([[190, 110], [740, 135], [765, 650], [160, 625]])
        H_papel = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [607, 0], [607, 607], [0, 607]]),
            np.float32([[140, 65], [790, 90], [815, 700], [110, 675]]),
        )
        # Ajustar H exactamente desde esquinas del tablero para conocer el ground-truth
        H_tab = cv2.getPerspectiveTransform(src, esquinas_reales)
        papel_warp = cv2.warpPerspective(papel, H_tab, (960, 760), borderValue=(85, 125, 165))
        mascara_papel = cv2.warpPerspective(
            np.full(papel.shape[:2], 255, dtype=np.uint8), H_tab, (960, 760)
        )
        escena[mascara_papel > 0] = papel_warp[mascara_papel > 0]

        detectadas = ct.obtener_esquinas_tablero(escena)
        self.assertLess(np.max(np.linalg.norm(detectadas - esquinas_reales, axis=1)), 12)

        det = DetectorTablero()
        detectadas_det = det.detectar(escena)
        self.assertLess(np.max(np.linalg.norm(detectadas_det - esquinas_reales, axis=1)), 12)

    def test_calibracion_tablero_json_carga_y_guarda(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / 'calibracion_tablero.json'
            puntos = np.float32([[80, 60], [560, 60], [560, 540], [80, 540]])
            ct.guardar_calibracion_tablero(puntos, forma_imagen=(600, 800), blancas_abajo=True, ruta=ruta)

            cargado = ct.cargar_calibracion_tablero(ruta)
            self.assertIsNotNone(cargado)
            pts_cargados, res_cargada = cargado
            self.assertEqual(res_cargada, (800, 600))
            np.testing.assert_allclose(pts_cargados, puntos, atol=1e-4)

            # Reescalado automático al cargar para otra resolución
            pts_escalados = ct.cargar_calibracion_tablero(ruta, forma_imagen=(300, 400))
            self.assertLess(pts_escalados[:, 0].max(), 400)
            self.assertLess(pts_escalados[:, 1].max(), 300)

            escena, _ = escena_perspectiva(self.tablero)
            with patch.object(ct, 'seleccionar_esquinas') as sel_mock:
                tablero, pts_usados, _ = ct.preparar_tablero_interactivo(
                    escena,
                    forzar_manual=False,
                    usar_calibracion_guardada=True,
                    guardar_calibracion=True,
                    archivo_calibracion=ruta,
                )
            sel_mock.assert_not_called()
            self.assertEqual(tablero.shape, (512, 512))
            self.assertEqual(pts_usados.shape, (4, 2))

            # Si el usuario fuerza manual (M), sobrescribe calibracion_tablero.json
            nuevos = np.float32([[100, 70], [610, 110], [575, 610], [65, 555]])
            with patch.object(ct, 'seleccionar_esquinas', return_value=(nuevos, escena, 0)):
                ct.preparar_tablero_interactivo(
                    escena,
                    forzar_manual=True,
                    usar_calibracion_guardada=True,
                    guardar_calibracion=True,
                    archivo_calibracion=ruta,
                )
            pts_nuevos, res_nueva = ct.cargar_calibracion_tablero(ruta)
            self.assertEqual(res_nueva, (700, 700))
            np.testing.assert_allclose(pts_nuevos, ct.ordenar_esquinas(nuevos), atol=1e-4)

    def test_preferencias_partida_persisten_y_respetan_cli(self):
        import argparse
        import tempfile
        from pathlib import Path
        import chess

        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / 'camara_config.json'
            ct.guardar_config_camara(2, ruta=ruta)
            ct.guardar_rotacion_camara(90, ruta=ruta)
            ct.guardar_preferencias_partida(
                color='negras',
                modo_robot='simulacion',
                apertura_pinza=40,
                tipo_tablero='despejado',
                ruta=ruta,
            )

            prefs = ct.leer_preferencias_partida(ruta)
            self.assertTrue(prefs['tiene_preferencias'])
            self.assertEqual(prefs['color'], 'negras')
            self.assertEqual(prefs['modo_robot'], 'simulacion')
            self.assertEqual(prefs['apertura_pinza'], 40)
            self.assertEqual(prefs['tipo_tablero'], 'despejado')
            self.assertEqual(ct.leer_config_camara(ruta), 2)
            self.assertEqual(ct.leer_rotacion_camara(ruta), 90)

            # Sin flags CLI arranca directo sin pedir input()
            args_vacio = argparse.Namespace(profundidad=1, debug=False)
            with patch('builtins.input', side_effect=AssertionError('No debe pedir input')):
                color_h, blancas_abajo, motor, ctrl, fen = ct.configurar_partida_interactiva(
                    args_vacio, ruta_config=ruta
                )
            motor.cerrar()
            self.assertEqual(color_h, chess.BLACK)
            self.assertFalse(blancas_abajo)
            self.assertTrue(ctrl.simulacion)
            self.assertEqual(ctrl.apertura_pinza, 40)
            self.assertIn('2r4k', fen)

            # Flags CLI sobrescriben preferencias y las guardan
            args_cli = argparse.Namespace(
                color='blancas',
                simulacion=True,
                apertura_pinza=55,
                fen='final',
                profundidad=1,
                debug=False,
            )
            color_h2, blancas_abajo2, motor2, ctrl2, fen2 = ct.configurar_partida_interactiva(
                args_cli, ruta_config=ruta
            )
            motor2.cerrar()
            self.assertEqual(color_h2, chess.WHITE)
            self.assertTrue(blancas_abajo2)
            self.assertEqual(ctrl2.apertura_pinza, 55)
            self.assertIn('6k1', fen2)
            prefs2 = ct.leer_preferencias_partida(ruta)
            self.assertEqual(prefs2['color'], 'blancas')
            self.assertEqual(prefs2['tipo_tablero'], 'final')

    def test_detectar_movimiento_frame(self):
        f1 = np.full((240, 320, 3), 80, dtype=np.uint8)
        f2 = f1.copy()
        hay_mov_igual, _ = ct._detectar_movimiento_frame(f1, f2)
        self.assertFalse(hay_mov_igual)

        # Mano/brazo cruzando sobre el tablero
        f2[40:180, 90:230] = 235
        hay_mov, media = ct._detectar_movimiento_frame(f1, f2)
        self.assertTrue(hay_mov)
        self.assertGreater(media, 12.0)

        # Cambio de resolución no falla
        f_otro = np.zeros((120, 160, 3), dtype=np.uint8)
        self.assertFalse(ct._detectar_movimiento_frame(f1, f_otro)[0])


if __name__ == '__main__':
    unittest.main()
