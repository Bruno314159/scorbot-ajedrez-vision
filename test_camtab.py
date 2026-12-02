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


if __name__ == '__main__':
    unittest.main()
