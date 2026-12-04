"""Interfaz y concurrencia: sin usar cámaras ni abrir ventanas reales."""
import unittest
from unittest.mock import patch, Mock
from contextlib import ExitStack
from threading import Event
import numpy as np
import cv2
import CamTab as ct
from partida import SeguimientoPartida


class PruebasVivo(unittest.TestCase):
    def test_menu_conserva_partida_y_nueva_partida_la_reinicia(self):
        templates = ct.Plantillas(.05)
        anterior = SeguimientoPartida()
        anterior.historial.append('1. Blancas: e2 -> e4 (e4)')
        templates.partida_actual = anterior
        cap = Mock()
        cap.read.return_value = (True, np.zeros((480, 640, 3), np.uint8))
        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
            a = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
            a.recibir.return_value = None
            for nombre in ('namedWindow', 'imshow', 'setMouseCallback'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[ord('q'), ord('n'), ord('q')]))
            ct.analizar_en_vivo(templates)
            self.assertIs(templates.partida_actual, anterior)
            ct.analizar_en_vivo(templates)
            self.assertIsNot(templates.partida_actual, anterior)
            self.assertEqual(templates.partida_actual.historial, [])

    def test_pausar_conserva_vista_y_no_envia_otro_analisis(self):
        frame = np.zeros((512, 512, 3), np.uint8)
        puntos = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
        cap = Mock()
        cap.read.return_value = (True, frame)
        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
            a = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
            a.recibir.side_effect = [(0., (puntos, [['']*8 for _ in range(8)], frame), None), None]
            for nombre in ('namedWindow', 'imshow', 'setMouseCallback'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[ord('p'), ord('q')]))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch.object(ct.time, 'monotonic', side_effect=[0., .1, .2]))
            panel = stack.enter_context(patch.object(ct, 'componer_panel', wraps=ct.componer_panel))
            ct.analizar_en_vivo({})
            self.assertTrue(panel.call_args_list[1].args[4])
            self.assertIsNotNone(panel.call_args_list[1].args[1])
            a.enviar.assert_called_once()
        cap.release.assert_called_once()

    def test_botones_y_panel_no_deforman_fuente(self):
        imagen = np.zeros((600, 800, 3), np.uint8)
        original = imagen.copy()
        panel = ct.componer_panel(imagen, None, SeguimientoPartida(), 'Marca el tablero')
        self.assertEqual(panel.shape, (800, 1200, 3))
        for accion, _, (x1, y1, x2, y2) in ct.BOTONES_VIVO:
            self.assertEqual(ct.accion_panel((x1+x2)//2, (y1+y2)//2), accion)
        self.assertIsNone(ct.accion_panel(-1, -1))
        with self.assertRaises(ct.DeteccionError):
            ct.pegar_panel(panel, imagen, 1190, 5, 640, 400)
        np.testing.assert_array_equal(imagen, original)

    def test_un_solo_trabajo_y_resultado_anterior_descartado(self):
        liberar, iniciado = Event(), Event()
        frame = np.zeros((200, 200, 3), np.uint8)
        def trabajo(imagen, templates, esquinas):
            iniciado.set()
            liberar.wait(2)
            self.assertEqual(imagen[0, 0, 0], 0)  # Es una copia.
            return 'resultado antiguo'
        a = ct.AnalisisEnSegundoPlano()
        try:
            with patch.object(ct, 'analizar_frame_vivo', side_effect=trabajo):
                self.assertTrue(a.enviar(frame, {}, None, 0))
                self.assertTrue(iniciado.wait(1))
                frame.fill(255)
                self.assertFalse(a.enviar(frame, {}, None, .1))
                self.assertIsNone(a.recibir())  # La UI no espera el trabajo.
                a.invalidar()
                liberar.set()
                a.futuro.result(timeout=2)
                self.assertIsNone(a.recibir())
        finally:
            liberar.set()
            a.cerrar()

    def test_resultado_actual_y_error_recuperable(self):
        frame = np.zeros((200, 200, 3), np.uint8)
        a = ct.AnalisisEnSegundoPlano()
        try:
            with patch.object(ct, 'analizar_frame_vivo', return_value=('puntos', 'matriz', 'vista')):
                a.enviar(frame, {}, None, 12)
                a.futuro.result(timeout=2)
                self.assertEqual(a.recibir(), (12, ('puntos', 'matriz', 'vista'), None))
            with patch.object(ct, 'analizar_frame_vivo', side_effect=ct.DeteccionError('No tablero')):
                a.enviar(frame, {}, None, 13)
                try:
                    a.futuro.result(timeout=2)
                except ct.DeteccionError:
                    pass
                self.assertEqual(a.recibir(), (13, None, 'No tablero'))
        finally:
            a.cerrar()

    def test_volver_con_q_mayuscula_o_boton_libera_camara(self):
        for boton in (False, True):
            cap = Mock()
            cap.read.return_value = (True, np.zeros((480, 640, 3), np.uint8))
            callbacks = []
            def teclado(_):
                if boton:
                    callbacks[0](cv2.EVENT_LBUTTONDOWN, 920, 65, 0, None)
                    return -1
                return ord('Q')
            with ExitStack() as stack:
                stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
                a = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
                a.recibir.return_value = None
                stack.enter_context(patch.object(ct.cv2, 'namedWindow'))
                stack.enter_context(patch.object(ct.cv2, 'imshow'))
                stack.enter_context(patch.object(ct.cv2, 'setMouseCallback', side_effect=lambda titulo, cb: callbacks.append(cb)))
                stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=teclado))
                stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
                ct.analizar_en_vivo({})
                a.cerrar.assert_called_once()
            cap.release.assert_called_once()

    def test_importar_comunicacion_serial_no_abre_tk(self):
        import importlib
        import tkinter
        import comunicacion_serial

        with patch.object(tkinter, 'Tk') as mock_tk:
            importlib.reload(comunicacion_serial)
            mock_tk.assert_not_called()

    def test_componer_panel_modo_persona_vs_ia(self):
        import chess
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez

        imagen = np.zeros((600, 800, 3), np.uint8)
        ctrl = ControladorScorbot(simulacion=True)
        motor = MotorAjedrez(profundidad=1, usar_stockfish=False)
        s = SeguimientoPartida(color_humano=chess.BLACK, motor=motor, controlador_robot=ctrl)
        s.ejecutar_turno_ia()
        panel = ct.componer_panel(imagen, None, s, s.estado)
        self.assertEqual(panel.shape, (800, 1200, 3))
        self.assertIsNotNone(s.ultima_jugada_ia)

    def test_analizar_en_vivo_persona_vs_ia_humano_blancas_y_negras(self):
        import chess
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez
        from partida import matriz_posicion

        frame = np.zeros((480, 640, 3), np.uint8)
        puntos = np.float32([[0, 0], [511, 0], [511, 511], [0, 511]])
        b_e4 = chess.Board()
        b_e4.push_uci('e2e4')
        m_ini = matriz_posicion(chess.Board(), blancas_abajo=True)
        m_e4 = matriz_posicion(b_e4, blancas_abajo=True)

        # Caso 1: Humano Blancas -> confirma inicio, juega e2e4 y la IA responde
        cap1 = Mock()
        cap1.read.return_value = (True, frame)
        ctrl1 = ControladorScorbot(simulacion=True)
        motor1 = MotorAjedrez(profundidad=1, usar_stockfish=False)
        templates1 = ct.Plantillas(.05, blancas_abajo=True)
        resultados1 = [
            (0.0, (puntos, m_ini, frame), None),
            (0.3, (puntos, m_ini, frame), None),
            (0.7, (puntos, m_ini, frame), None),
            (2.0, (puntos, m_e4, frame), None),
            (2.3, (puntos, m_e4, frame), None),
            (2.7, (puntos, m_e4, frame), None),
            None,
        ]
        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap1))
            a = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
            a.recibir.side_effect = resultados1
            for nombre in ('namedWindow', 'imshow', 'setMouseCallback'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(
                patch.object(ct.time, 'monotonic', side_effect=[0.0, 0.3, 0.7, 2.0, 2.3, 2.7, 2.8, 2.9])
            )
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[-1, -1, -1, -1, -1, -1, ord('q')]))
            ct.analizar_en_vivo(
                templates1,
                color_humano=chess.WHITE,
                motor=motor1,
                controlador_robot=ctrl1,
            )
        self.assertEqual(len(templates1.partida_actual.historial), 2)
        self.assertTrue(len(ctrl1.historial_comandos) >= 6)
        a.invalidar.assert_called()

        # Caso 2: Humano Negras -> al confirmar tablero inicial, la IA abre como Blancas
        cap2 = Mock()
        cap2.read.return_value = (True, frame)
        ctrl2 = ControladorScorbot(simulacion=True)
        motor2 = MotorAjedrez(profundidad=1, usar_stockfish=False)
        templates2 = ct.Plantillas(.05, blancas_abajo=False)
        m_ini_rot = matriz_posicion(chess.Board(), blancas_abajo=False)
        resultados2 = [
            (0.0, (puntos, m_ini_rot, frame), None),
            (0.3, (puntos, m_ini_rot, frame), None),
            (0.7, (puntos, m_ini_rot, frame), None),
            None,
        ]
        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap2))
            a2 = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
            a2.recibir.side_effect = resultados2
            for nombre in ('namedWindow', 'imshow', 'setMouseCallback'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch.object(ct.time, 'monotonic', side_effect=[0.0, 0.3, 0.7, 0.8, 0.9]))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[-1, -1, -1, ord('q')]))
            ct.analizar_en_vivo(
                templates2,
                color_humano=chess.BLACK,
                motor=motor2,
                controlador_robot=ctrl2,
            )
        self.assertEqual(len(templates2.partida_actual.historial), 1)
        self.assertEqual(templates2.partida_actual.tablero.turn, chess.BLACK)
        self.assertTrue(len(ctrl2.historial_comandos) >= 6)

    def test_jugar_por_turnos_reintenta_ilegal_y_responde_ia(self):
        import chess
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez
        from partida import matriz_posicion
        from test_camtab import tablero_sintetico

        img_ini, _ = tablero_sintetico()
        templates = ct.calibrar_tablero(img_ini, blancas_abajo=True)

        # Tablero ilegal (e2 -> e5)
        m_ilegal = [list(f) for f in matriz_posicion(chess.Board(), blancas_abajo=True)]
        m_ilegal[3][4], m_ilegal[6][4] = m_ilegal[6][4], ''
        pos_ilegal = {(f, c): m_ilegal[f][c] for f in range(8) for c in range(8) if m_ilegal[f][c]}
        img_ilegal, _ = tablero_sintetico(pos_ilegal)

        # Tablero legal (e2 -> e4)
        b_e4 = chess.Board()
        b_e4.push_uci('e2e4')
        m_e4 = matriz_posicion(b_e4, blancas_abajo=True)
        pos_e4 = {(f, c): m_e4[f][c] for f in range(8) for c in range(8) if m_e4[f][c]}
        img_e4, _ = tablero_sintetico(pos_e4)

        capturas = iter([img_ilegal, img_e4])
        ctrl = ControladorScorbot(simulacion=True)
        motor = MotorAjedrez(profundidad=1, usar_stockfish=False)

        with patch('builtins.input', side_effect=['', '', 'q']):
            seg = ct.jugar_por_turnos(
                templates,
                color_humano=chess.WHITE,
                motor=motor,
                controlador_robot=ctrl,
                captura_fn=lambda: next(capturas),
            )

        self.assertEqual(len(seg.historial), 2)
        self.assertEqual(seg.tablero.turn, chess.WHITE)
        self.assertTrue(len(ctrl.historial_comandos) >= 6)

    def test_en_vivo_tecla_r_rota_y_guarda_config(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        cap = Mock()
        cap.read.return_value = (True, frame)
        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
            stack.enter_context(patch.object(ct, 'leer_rotacion_camara', return_value=0))
            guardar_rot = stack.enter_context(patch.object(ct, 'guardar_rotacion_camara'))
            a = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
            a.recibir.return_value = None
            for nombre in ('namedWindow', 'imshow', 'setMouseCallback'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[ord('r'), ord('q')]))
            ct.analizar_en_vivo({})
        guardar_rot.assert_called_once_with(90)
        a.invalidar.assert_called()

    def test_jugar_por_turnos_desde_fen_despejado(self):
        import chess
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez
        from partida import POSICIONES_PREDEFINIDAS, matriz_posicion
        from test_camtab import tablero_sintetico

        fen = POSICIONES_PREDEFINIDAS['final']['fen']
        b = chess.Board(fen)
        m_ini = matriz_posicion(b, blancas_abajo=True)
        img_ini, _ = tablero_sintetico(
            {(f, c): m_ini[f][c] for f in range(8) for c in range(8) if m_ini[f][c]}
        )
        templates = ct.calibrar_tablero(img_ini, blancas_abajo=True, fen_inicial=fen)

        b.push_uci('f3f5')
        m_mov = matriz_posicion(b, blancas_abajo=True)
        img_mov, _ = tablero_sintetico(
            {(f, c): m_mov[f][c] for f in range(8) for c in range(8) if m_mov[f][c]}
        )

        ctrl = ControladorScorbot(simulacion=True, apertura_pinza=40)
        motor = MotorAjedrez(profundidad=1, usar_stockfish=False)
        with patch('builtins.input', side_effect=['', 'q']):
            seg = ct.jugar_por_turnos(
                templates,
                color_humano=chess.WHITE,
                motor=motor,
                controlador_robot=ctrl,
                captura_fn=lambda: img_mov,
                fen_inicial=fen,
            )

        self.assertEqual(len(seg.historial), 2)
        self.assertIn('f3 -> f5', seg.historial[0])
        self.assertIn('JAW 40', ctrl.historial_comandos)

    def test_analizar_en_vivo_carga_calibracion_json_y_guarda_al_marcar(self):
        import tempfile
        from pathlib import Path

        frame = np.zeros((480, 640, 3), np.uint8)
        cap = Mock()
        cap.read.return_value = (True, frame)
        pts_iniciales = np.float32([[50, 40], [590, 40], [590, 440], [50, 440]])
        pts_nuevos = np.float32([[60, 50], [580, 50], [580, 430], [60, 430]])

        with tempfile.TemporaryDirectory() as tmp:
            ruta_cal = Path(tmp) / 'calibracion_tablero.json'
            ct.guardar_calibracion_tablero(pts_iniciales, forma_imagen=(480, 640), ruta=ruta_cal)

            with ExitStack() as stack:
                stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
                a = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
                a.recibir.return_value = None
                for nombre in ('namedWindow', 'imshow', 'setMouseCallback'):
                    stack.enter_context(patch.object(ct.cv2, nombre))
                stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
                stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
                stack.enter_context(
                    patch.object(ct, 'seleccionar_esquinas', return_value=(pts_nuevos, frame, 0))
                )
                panel = stack.enter_context(patch.object(ct, 'componer_panel', wraps=ct.componer_panel))
                stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[ord('m'), ord('q')]))
                ct.analizar_en_vivo({}, archivo_calibracion=ruta_cal)

            self.assertEqual(panel.call_args_list[0].kwargs.get('modo') or panel.call_args_list[0].args[5], 'Calibrado JSON')
            pts_guardados, _ = ct.cargar_calibracion_tablero(ruta_cal)
            np.testing.assert_allclose(pts_guardados, ct.ordenar_esquinas(pts_nuevos), atol=1e-4)

    def test_hud_en_vivo_movimiento_progreso_y_beep(self):
        import chess
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez

        # 1) Verificar renderizado HUD en los distintos estados
        imagen = np.zeros((480, 640, 3), np.uint8)
        ctrl = ControladorScorbot(simulacion=True, mostrar_serial=False)
        motor = MotorAjedrez(profundidad=1, usar_stockfish=False)
        s = SeguimientoPartida(color_humano=chess.WHITE, motor=motor, controlador_robot=ctrl)
        s.iniciada = True
        for mov_det, prog, cand, pens in (
            (False, 0.0, None, False),
            (True, 0.0, None, False),
            (False, 0.65, 'e2e4', False),
            (False, 0.0, None, True),
        ):
            panel = ct.componer_panel(
                imagen,
                None,
                s,
                'Estado prueba',
                movimiento_detectado=mov_det,
                progreso_confirmacion=prog,
                candidato_confirmacion=cand,
                pensando_ia=pens,
            )
            self.assertEqual(panel.shape, (800, 1200, 3))

        # 2) Movimiento brusco entre frames pausa análisis; tecla 'u' ejecuta jugada + IA + beep
        frame_base = np.full((240, 320, 3), 40, np.uint8)
        frame_mano = frame_base.copy()
        frame_mano[20:200, 40:260] = 240
        cap = Mock()
        cap.read.side_effect = [
            (True, frame_base),
            (True, frame_mano),
            (True, frame_mano),
            (True, frame_mano),
        ]

        with ExitStack() as stack:
            stack.enter_context(patch.object(ct, 'abrir_camara', return_value=cap))
            stack.enter_context(patch.object(ct, 'cargar_calibracion_tablero', return_value=None))
            stack.enter_context(patch.object(ct, 'leer_rotacion_camara', return_value=0))
            beep = stack.enter_context(patch.object(ct, 'emitir_beep'))
            a = stack.enter_context(patch.object(ct, 'AnalisisEnSegundoPlano')).return_value
            a.recibir.return_value = None
            for nombre in ('namedWindow', 'imshow', 'setMouseCallback'):
                stack.enter_context(patch.object(ct.cv2, nombre))
            stack.enter_context(patch.object(ct, 'ventana_cerrada', return_value=False))
            stack.enter_context(patch.object(ct, 'cerrar_ventanas'))
            stack.enter_context(patch('builtins.input', return_value='e4'))
            stack.enter_context(patch.object(ct.cv2, 'waitKey', side_effect=[-1, ord('u'), -1, ord('q')]))
            stack.enter_context(patch.object(ct.time, 'monotonic', side_effect=[0.0, 0.1, 0.2, 0.3, 0.4]))
            panel_spy = stack.enter_context(patch.object(ct, 'componer_panel', wraps=ct.componer_panel))
            templates = ct.Plantillas(0.05)
            ct.analizar_en_vivo(
                templates,
                color_humano=chess.WHITE,
                motor=motor,
                controlador_robot=ctrl,
            )

        # Frame 0 envía, Frame 1 detecta movimiento -> no envía y marca movimiento_detectado=True
        a.enviar.assert_called_once()
        self.assertTrue(any(call.kwargs.get('movimiento_detectado') for call in panel_spy.call_args_list))
        self.assertTrue(any(call.kwargs.get('pensando_ia') for call in panel_spy.call_args_list))
        self.assertEqual(beep.call_count, 2)
        self.assertEqual(templates.partida_actual.ultima_jugada_humano_corta, 'e2->e4')
        self.assertIsNotNone(templates.partida_actual.ultima_jugada_ia_corta)


if __name__ == '__main__':
    unittest.main()
