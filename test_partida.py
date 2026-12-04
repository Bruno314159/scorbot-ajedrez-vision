"""Seguimiento legal y estabilidad, sin cámara ni ventanas."""
import unittest
import chess
from partida import SeguimientoPartida, matriz_posicion


class PruebasPartida(unittest.TestCase):
    def setUp(self):
        self.s = SeguimientoPartida()
        self.inicio = matriz_posicion(chess.Board())
        for t in (0., .3, .7):
            self.s.observar(self.inicio, t)
        self.assertTrue(self.s.iniciada)

    def confirmar(self, posicion, inicio=2):
        respuestas = [self.s.observar(posicion, inicio+delta) for delta in (0, .3, .7)]
        return respuestas[-1]

    def tras(self, *uci):
        tablero = self.s.tablero.copy()
        for jugada in uci:
            tablero.push_uci(jugada)
        return matriz_posicion(tablero)

    def test_inicial_con_un_reflejo_y_jugada_en_otras_casillas(self):
        s = SeguimientoPartida()
        observada = [list(f) for f in self.inicio]
        observada[0][7] = '?'
        for t in (0, .3, .7):
            s.observar(observada, t)
        self.assertTrue(s.iniciada)
        b = chess.Board()
        b.push_uci('e2e4')
        observada = [list(f) for f in matriz_posicion(b)]
        observada[0][7] = '?'
        for t in (1, 1.3, 1.7):
            s.observar(observada, t)
        self.assertEqual(s.tablero.peek().uci(), 'e2e4')

    def test_no_registra_al_levantar_pieza_y_exige_estabilidad(self):
        levantada = [list(f) for f in self.inicio]
        levantada[6][4] = ''
        self.assertIsNone(self.confirmar(levantada))
        e4 = self.tras('e2e4')
        self.assertIsNone(self.s.observar(e4, 3))
        self.assertIsNone(self.s.observar(e4, 3.3))
        self.assertEqual(len(self.s.historial), 0)
        self.assertIn('e2 -> e4', self.s.observar(e4, 3.7))
        self.s.observar(e4, 4)
        self.assertEqual(len(self.s.historial), 1)

    def test_partida_con_captura(self):
        for i, uci in enumerate(('e2e4', 'd7d5', 'e4d5')):
            self.assertIsNotNone(self.confirmar(self.tras(uci), 2+i*2))
        self.assertEqual(len(self.s.historial), 3)
        self.assertIn('exd5', self.s.historial[-1])

    def test_jugada_ilegal_o_dos_jugadas_juntas_no_se_inventan(self):
        ilegal = [list(f) for f in self.inicio]
        ilegal[3][4], ilegal[6][4] = ilegal[6][4], ''  # e2-e5
        self.assertIsNone(self.confirmar(ilegal))
        self.assertIsNone(self.confirmar(self.tras('e2e4', 'e7e5'), 4))
        self.assertEqual(self.s.tablero.fen(), chess.Board().fen())

    def test_pieza_desconocida_en_destino_no_se_infiere(self):
        e4 = [list(f) for f in self.tras('e2e4')]
        e4[4][4] = '?'
        self.assertIsNone(self.confirmar(e4))
        self.assertEqual(self.s.historial, [])

    def test_incertidumbre_no_se_acepta_en_casilla_vacia(self):
        inicial = [list(f) for f in self.inicio]
        inicial[4][4] = '?'
        s = SeguimientoPartida()
        for t in (0, .3, .7):
            s.observar(inicial, t)
        self.assertFalse(s.iniciada)

    def test_interrupcion_y_hueco_temporal_reinician_evidencia(self):
        e4 = self.tras('e2e4')
        self.s.observar(e4, 2)
        self.s.observar(e4, 2.3)
        self.s.interrumpir()
        self.assertIsNone(self.s.observar(e4, 2.8))
        self.assertIsNone(self.s.observar(e4, 5))
        self.assertIsNone(self.s.observar(e4, 5.3))
        self.assertIsNotNone(self.s.observar(e4, 5.7))

    def test_timestamps_duplicados_no_son_muestras_nuevas(self):
        e4 = self.tras('e2e4')
        for t in (2, 2, 2, 2.7):
            self.assertIsNone(self.s.observar(e4, t))
        self.assertIsNotNone(self.s.observar(e4, 2.8))

    def test_enroque(self):
        self.s.tablero = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        self.assertIn('O-O', self.confirmar(self.tras('e1g1')))

    def test_promocion(self):
        self.s.tablero = chess.Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
        self.assertIn('=Q', self.confirmar(self.tras('a7a8q')))

    def test_en_passant(self):
        for uci in ('e2e4', 'a7a6', 'e4e5', 'd7d5'):
            self.s.tablero.push_uci(uci)
        self.assertIn('exd6', self.confirmar(self.tras('e5d6')))

    def test_mate_y_turnos(self):
        for i, uci in enumerate(('f2f3', 'e7e5', 'g2g4', 'd8h4')):
            self.assertIsNotNone(self.confirmar(self.tras(uci), 2+i*2))
        self.assertTrue(self.s.tablero.is_checkmate())
        self.s.observar(matriz_posicion(self.s.tablero), 10)
        self.assertIn('0-1', self.s.estado)

    def test_imagenes_a_reconocimiento_y_registro_de_partida(self):
        import CamTab as ct
        from test_camtab import tablero_sintetico
        imagen, _ = tablero_sintetico()
        templates = ct.calibrar_tablero(imagen)
        s, real = SeguimientoPartida(), chess.Board()
        for i, uci in enumerate((None, 'e2e4', 'd7d5', 'e4d5')):
            if uci:
                real.push_uci(uci)
            esperada = matriz_posicion(real)
            posicion = {(f, c): esperada[f][c] for f in range(8) for c in range(8) if esperada[f][c]}
            foto, _ = tablero_sintetico(posicion)
            reconocida, _ = ct.analizar_tablero(foto, templates)
            for delta in (0, .3, .7):
                s.observar(reconocida, i*2+delta)
        self.assertEqual(s.tablero.fen(), real.fen())
        self.assertEqual(len(s.historial), 3)


class PruebasPersonaVsIA(unittest.TestCase):
    def test_motor_ajedrez_mate_en_1_captura_y_fin_partida(self):
        from motor_ajedrez import MotorAjedrez

        motor = MotorAjedrez(profundidad=2, usar_stockfish=False)
        tablero_mate = chess.Board('6k1/5ppp/8/8/8/8/5PPP/4Q1K1 w - - 0 1')
        jugada_mate = motor.elegir_jugada(tablero_mate)
        self.assertIsNotNone(jugada_mate)
        self.assertEqual(jugada_mate.uci(), 'e1e8')

        tablero_captura = chess.Board('4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1')
        jugada_cap = motor.elegir_jugada(tablero_captura)
        self.assertIsNotNone(jugada_cap)
        self.assertEqual(jugada_cap.uci(), 'd2d5')

        tablero_ahogado = chess.Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')
        self.assertIsNone(motor.elegir_jugada(tablero_ahogado))

    def test_secuencias_acl_y_controlador_scorbot(self):
        from unittest.mock import patch, Mock
        from comunicacion_serial import ControladorScorbot, generar_secuencia_movimiento

        # Jugada normal
        tablero = chess.Board()
        sec_normal = generar_secuencia_movimiento(tablero, chess.Move.from_uci('e2e4'))
        self.assertEqual(sec_normal, ['OPEN', 'MOVE E2', 'CLOSE', 'MOVE E4', 'OPEN', 'MOVE 0'])

        # Captura normal
        tablero_cap = chess.Board('rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2')
        sec_cap = generar_secuencia_movimiento(tablero_cap, chess.Move.from_uci('e4d5'))
        self.assertEqual(
            sec_cap,
            ['OPEN', 'MOVE D5', 'CLOSE', 'MOVE CAP', 'OPEN', 'MOVE E4', 'CLOSE', 'MOVE D5', 'OPEN', 'MOVE 0'],
        )

        # Captura al paso
        tablero_ep = chess.Board('rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3')
        sec_ep = generar_secuencia_movimiento(tablero_ep, chess.Move.from_uci('e5f6'))
        self.assertEqual(
            sec_ep,
            ['OPEN', 'MOVE F5', 'CLOSE', 'MOVE CAP', 'OPEN', 'MOVE E5', 'CLOSE', 'MOVE F6', 'OPEN', 'MOVE 0'],
        )

        # Enroque corto y largo
        tablero_enr = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        sec_oo = generar_secuencia_movimiento(tablero_enr, chess.Move.from_uci('e1g1'))
        self.assertIn('MOVE H1', sec_oo)
        self.assertIn('MOVE F1', sec_oo)
        self.assertEqual(sec_oo[-1], 'MOVE 0')
        sec_ooo = generar_secuencia_movimiento(tablero_enr, chess.Move.from_uci('e1c1'))
        self.assertIn('MOVE A1', sec_ooo)
        self.assertIn('MOVE D1', sec_ooo)

        # Promoción
        tablero_promo = chess.Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
        sec_promo = generar_secuencia_movimiento(tablero_promo, chess.Move.from_uci('a7a8q'))
        self.assertEqual(
            sec_promo,
            ['OPEN', 'MOVE A7', 'CLOSE', 'MOVE CAP', 'OPEN', 'MOVE PROMO', 'CLOSE', 'MOVE A8', 'OPEN', 'MOVE 0'],
        )

        # Modo simulación
        ctrl_sim = ControladorScorbot(simulacion=True)
        self.assertTrue(ctrl_sim.conectar())
        ctrl_sim.ejecutar_movimiento(chess.Board(), chess.Move.from_uci('e2e4'))
        self.assertEqual(ctrl_sim.historial_comandos, sec_normal)

        # Modo hardware mockeado: verifica config macOS y terminador estricto \r
        mock_ser = Mock()
        mock_ser.is_open = True
        mock_ser.in_waiting = 0
        ctrl_hw = ControladorScorbot(
            simulacion=False, puerto='/dev/cu.usbserial-test', espera_entre_comandos=0
        )
        ctrl_hw.ser = mock_ser
        with patch('comunicacion_serial.time.sleep'):
            self.assertTrue(ctrl_hw.conectar())
            self.assertEqual(mock_ser.baudrate, 9600)
            self.assertEqual(mock_ser.timeout, 1)
            self.assertFalse(mock_ser.rtscts)
            self.assertFalse(mock_ser.dsrdtr)
            ctrl_hw.ejecutar_movimiento(chess.Board(), chess.Move.from_uci('e2e4'))
            ctrl_hw.desconectar()

        enviados = [llamada.args[0] for llamada in mock_ser.write.call_args_list]
        self.assertTrue(enviados)
        self.assertEqual(enviados[0], b'CON\r')
        self.assertEqual(enviados[-1], b'COFF\r')
        for carga in enviados:
            self.assertTrue(carga.endswith(b'\r'))
            self.assertFalse(carga.endswith(b'\r\n'))

    def test_orientacion_negras_abajo_calibracion_y_analisis(self):
        import CamTab as ct
        from test_camtab import tablero_sintetico

        esperada_inicio = matriz_posicion(chess.Board(), blancas_abajo=False)
        pos_inicio = {
            (f, c): esperada_inicio[f][c]
            for f in range(8)
            for c in range(8)
            if esperada_inicio[f][c]
        }
        img_inicio, _ = tablero_sintetico(pos_inicio)
        templates = ct.calibrar_tablero(img_inicio, blancas_abajo=False)
        self.assertFalse(templates.blancas_abajo)

        tablero_real = chess.Board()
        tablero_real.push_uci('e2e4')
        esperada_e4 = matriz_posicion(tablero_real, blancas_abajo=False)
        pos_e4 = {
            (f, c): esperada_e4[f][c]
            for f in range(8)
            for c in range(8)
            if esperada_e4[f][c]
        }
        img_e4, _ = tablero_sintetico(pos_e4)
        reconocida, _ = ct.analizar_tablero(img_e4, templates)
        self.assertEqual(tuple(tuple(f) for f in reconocida), esperada_e4)

    def test_persona_vs_ia_humano_blancas_y_reintento_ilegal(self):
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez

        motor = MotorAjedrez(profundidad=2, usar_stockfish=False)
        ctrl = ControladorScorbot(simulacion=True)
        s = SeguimientoPartida(color_humano=chess.WHITE, motor=motor, controlador_robot=ctrl)
        self.assertTrue(s.blancas_abajo)

        inicio = matriz_posicion(chess.Board(), blancas_abajo=True)
        for t in (0.0, 0.3, 0.7):
            s.observar_y_responder(inicio, t)
        self.assertTrue(s.iniciada)
        self.assertTrue(s.es_turno_humano)

        # Lectura ilegal e2-e5: pide reintentar sin romper la partida
        ilegal = [list(f) for f in inicio]
        ilegal[3][4], ilegal[6][4] = ilegal[6][4], ''
        etiqueta_err, msg_err = s.registrar_jugada_humana_desde_matriz(ilegal)
        self.assertIsNone(etiqueta_err)
        self.assertIn('ilegal', msg_err.lower())
        self.assertEqual(s.tablero.fen(), chess.Board().fen())

        # Jugada legal humana e2e4 -> respuesta automática de la IA
        b = chess.Board()
        b.push_uci('e2e4')
        m_e4 = matriz_posicion(b, blancas_abajo=True)
        resp_ia = None
        for idx, t in enumerate((2.0, 2.3, 2.7)):
            jugada_h, resp = s.observar_y_responder(m_e4, t)
            if idx == 2:
                self.assertIn('e2 -> e4', jugada_h)
                resp_ia = resp

        self.assertIsNotNone(resp_ia)
        self.assertEqual(len(s.historial), 2)
        self.assertEqual(s.tablero.turn, chess.WHITE)
        self.assertTrue(len(ctrl.historial_comandos) >= 6)

    def test_persona_vs_ia_humano_negras_abre_ia(self):
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez

        motor = MotorAjedrez(profundidad=2, usar_stockfish=False)
        ctrl = ControladorScorbot(simulacion=True)
        s = SeguimientoPartida(color_humano=chess.BLACK, motor=motor, controlador_robot=ctrl)
        self.assertFalse(s.blancas_abajo)

        inicio_rotado = matriz_posicion(chess.Board(), blancas_abajo=False)
        resp_ia = None
        for t in (0.0, 0.3, 0.7):
            _, resp = s.observar_y_responder(inicio_rotado, t)
            if resp is not None:
                resp_ia = resp

        self.assertTrue(s.iniciada)
        self.assertIsNotNone(resp_ia)
        self.assertEqual(len(s.historial), 1)
        self.assertEqual(s.tablero.turn, chess.BLACK)
        self.assertTrue(s.es_turno_humano)
        self.assertTrue(len(ctrl.historial_comandos) >= 6)

    def test_deteccion_jaque_mate_y_ahogado(self):
        from partida import describir_fin_partida, formatear_tablero

        tablero_mate = chess.Board('rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3')
        fin_mate = describir_fin_partida(tablero_mate, color_humano=chess.WHITE)
        self.assertIn('Jaque mate', fin_mate)
        self.assertIn('0-1', fin_mate)
        self.assertIn('IA', fin_mate)

        tablero_ahogado = chess.Board('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1')
        fin_ahogado = describir_fin_partida(tablero_ahogado, color_humano=chess.WHITE)
        self.assertIn('ahogado', fin_ahogado.lower())
        self.assertIn('1/2-1/2', fin_ahogado)

        tablero_jaque = chess.Board('rnbqkbnr/ppp2ppp/8/1B1pp3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq - 1 3')
        texto = formatear_tablero(tablero_jaque, blancas_abajo=True, color_humano=chess.WHITE)
        self.assertIn('JAQUE', texto)

    def test_posiciones_predefinidas_y_validar_fen(self):
        from partida import POSICIONES_PREDEFINIDAS, validar_fen

        for clave, info in POSICIONES_PREDEFINIDAS.items():
            tablero = validar_fen(info['fen'])
            self.assertTrue(tablero.is_valid(), clave)
            self.assertFalse(tablero.is_game_over(), clave)
            # Confirmar que las piezas están separadas (>= 2 casillas de distancia)
            casillas = list(tablero.piece_map().keys())
            for i in range(len(casillas)):
                for j in range(i + 1, len(casillas)):
                    dist = max(
                        abs(chess.square_file(casillas[i]) - chess.square_file(casillas[j])),
                        abs(chess.square_rank(casillas[i]) - chess.square_rank(casillas[j])),
                    )
                    self.assertGreaterEqual(dist, 2, (clave, casillas[i], casillas[j]))
            self.assertEqual(validar_fen(clave).fen(), tablero.fen())

        for invalido in ('', 'fen malo', '8/8/8/8/8/8/8/8 w - - 0 1', '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1'):
            with self.assertRaises(ValueError):
                validar_fen(invalido)

    def test_seguimiento_partida_desde_fen_personalizado(self):
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez
        from partida import POSICIONES_PREDEFINIDAS

        fen = POSICIONES_PREDEFINIDAS['despejado']['fen']
        motor = MotorAjedrez(profundidad=1, usar_stockfish=False)
        ctrl = ControladorScorbot(simulacion=True)
        s = SeguimientoPartida(
            color_humano=chess.WHITE,
            motor=motor,
            controlador_robot=ctrl,
            fen_inicial=fen,
        )
        m_ini = matriz_posicion(chess.Board(fen), blancas_abajo=True)
        for t in (0.0, 0.3, 0.7):
            s.observar_y_responder(m_ini, t)
        self.assertTrue(s.iniciada)
        self.assertTrue(s.es_turno_humano)

        b = chess.Board(fen)
        b.push_uci('d4e5')
        m_mov = matriz_posicion(b, blancas_abajo=True)
        resp_ia = None
        for idx, t in enumerate((2.0, 2.3, 2.7)):
            jugada_h, resp = s.observar_y_responder(m_mov, t)
            if idx == 2:
                self.assertIn('d4 -> e5', jugada_h)
                resp_ia = resp
        self.assertIsNotNone(resp_ia)
        self.assertEqual(len(s.historial), 2)

    def test_deducir_jugada_por_diferencia(self):
        import numpy as np
        from partida import POSICIONES_PREDEFINIDAS

        fen = POSICIONES_PREDEFINIDAS['final']['fen']
        s = SeguimientoPartida(fen_inicial=fen)

        # Movimiento Rf3 -> f5 con destino marcado como '?' (cambio de color de casilla)
        b = chess.Board(fen)
        b.push_uci('f3f5')
        m_dest_incierto = [list(f) for f in matriz_posicion(b, blancas_abajo=True)]
        m_dest_incierto[3][5] = '?'
        diff = np.zeros((8, 8), dtype=np.float32)
        diff[5, 5] = 45.0  # f3
        diff[3, 5] = 48.0  # f5
        res, mov, _ = s.deducir_jugada_por_diferencia(m_dest_incierto, puntajes_diff=diff)
        self.assertEqual(res, 'jugada')
        self.assertEqual(mov.uci(), 'f3f5')

        # Rechaza pieza levantada sin destino
        m_levantada = [list(f) for f in matriz_posicion(chess.Board(fen), blancas_abajo=True)]
        m_levantada[5][5] = ''
        diff_solo_uno = np.zeros((8, 8), dtype=np.float32)
        diff_solo_uno[5, 5] = 40.0
        res_lev, _, _ = s.deducir_jugada_por_diferencia(m_levantada, puntajes_diff=diff_solo_uno)
        self.assertEqual(res_lev, 'ilegal')

        # Enroque detectado por las 4 casillas afectadas
        s_enr = SeguimientoPartida(fen_inicial='r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        b_enr = chess.Board('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        b_enr.push_uci('e1g1')
        m_enr = matriz_posicion(b_enr, blancas_abajo=True)
        diff_enr = np.zeros((8, 8), dtype=np.float32)
        for f, c in ((7, 4), (7, 6), (7, 7), (7, 5)):
            diff_enr[f, c] = 50.0
        res_enr, mov_enr, _ = s_enr.deducir_jugada_por_diferencia(m_enr, puntajes_diff=diff_enr)
        self.assertEqual(res_enr, 'jugada')
        self.assertEqual(mov_enr.uci(), 'e1g1')

    def test_motor_elegir_jugada_desde_fen(self):
        from motor_ajedrez import MotorAjedrez

        motor = MotorAjedrez(profundidad=2, usar_stockfish=False)
        jugada = motor.elegir_jugada_desde_fen('6k1/5ppp/8/8/8/8/5PPP/4Q1K1 w - - 0 1')
        self.assertIsNotNone(jugada)
        self.assertEqual(jugada.uci(), 'e1e8')
        with self.assertRaises(ValueError):
            motor.elegir_jugada_desde_fen('fen invalido')

    def test_apertura_parcial_pinza_config_y_acl(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock, patch
        from comunicacion_serial import (
            ControladorScorbot,
            generar_secuencia_movimiento,
            guardar_config_pinza,
            leer_config_pinza,
            resolver_comando_apertura,
        )

        self.assertEqual(resolver_comando_apertura(None), 'OPEN')
        self.assertEqual(resolver_comando_apertura(100), 'OPEN')
        self.assertEqual(resolver_comando_apertura(40), 'JAW 40')

        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / 'camara_config.json'
            ruta.write_text('{"indice_webcam": 1, "rotacion": 90}', encoding='utf-8')
            guardar_config_pinza(35, ruta=ruta)
            ap, cmd = leer_config_pinza(ruta=ruta)
            self.assertEqual(ap, 35)
            self.assertEqual(cmd, 'JAW {apertura}')

        sec = generar_secuencia_movimiento(
            chess.Board(), chess.Move.from_uci('e2e4'), apertura_pinza=35
        )
        self.assertEqual(sec, ['JAW 35', 'MOVE E2', 'CLOSE', 'MOVE E4', 'JAW 35', 'MOVE 0'])

        mock_ser = Mock()
        mock_ser.is_open = True
        mock_ser.in_waiting = 0
        ctrl = ControladorScorbot(
            simulacion=False,
            puerto='/dev/cu.usbserial-test',
            espera_entre_comandos=0,
            apertura_pinza=40,
        )
        ctrl.ser = mock_ser
        with patch('comunicacion_serial.time.sleep'):
            ctrl.conectar()
            ctrl.ejecutar_movimiento(chess.Board(), chess.Move.from_uci('e2e4'))
            ctrl.desconectar()

        enviados = [llamada.args[0] for llamada in mock_ser.write.call_args_list]
        self.assertIn(b'JAW 40\r', enviados)
        self.assertNotIn(b'OPEN\r', enviados)
        for carga in enviados:
            self.assertTrue(carga.endswith(b'\r'))
            self.assertFalse(carga.endswith(b'\r\n'))

    def test_leer_respuestas_prompt_y_timeout_con(self):
        import time
        from unittest.mock import Mock, patch
        from comunicacion_serial import ControladorScorbot, leer_respuestas

        # Caso 1: el Scorbot responde 'CON' y luego '>.', debe terminar de inmediato
        mock_ser = Mock()
        chunks = [b'CON\r\n>.']

        def fake_read(n):
            return chunks.pop(0) if chunks else b'>.'

        mock_ser.in_waiting = 7
        mock_ser.read.side_effect = fake_read
        t0 = time.monotonic()
        resp = leer_respuestas(mock_ser, timeout_seg=2.0, timeout_total=3.0)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertIn('CON', resp)
        self.assertIn('>.', resp)

        # Caso 2: stream continuo de '>.' en in_waiting no debe entrar en bucle infinito
        mock_loop = Mock()
        mock_loop.in_waiting = 2
        mock_loop.read.return_value = b'>.'
        resp_loop = leer_respuestas(mock_loop, timeout_seg=2.0, timeout_total=3.0)
        self.assertEqual(resp_loop, '>.')
        self.assertEqual(mock_loop.read.call_count, 1)

        # Caso 3: prompt '>' simple sin salto de línea
        mock_gt = Mock()
        mock_gt.in_waiting = 1
        mock_gt.read.return_value = b'>'
        self.assertEqual(leer_respuestas(mock_gt, timeout_seg=1.0), '>')

        # Caso 4: ControladorScorbot.conectar() envía CON con timeout_total=3.0
        mock_hw = Mock()
        mock_hw.is_open = True
        mock_hw.in_waiting = 11
        mock_hw.read.return_value = b'Motors ON\r\n>.'
        ctrl = ControladorScorbot(simulacion=False, puerto='/dev/cu.usbserial-test')
        ctrl.ser = mock_hw
        with patch('comunicacion_serial.time.sleep'), patch.object(
            ctrl, 'enviar_comando', wraps=ctrl.enviar_comando
        ) as spy_env:
            self.assertTrue(ctrl.conectar())
            spy_env.assert_called_once_with('CON', timeout_resp=3.0, timeout_total=3.0)

    def test_progreso_confirmacion_y_tiempo_personalizado(self):
        from comunicacion_serial import ControladorScorbot
        from motor_ajedrez import MotorAjedrez

        motor = MotorAjedrez(profundidad=1, usar_stockfish=False)
        ctrl = ControladorScorbot(simulacion=True, mostrar_serial=False)
        s = SeguimientoPartida(
            color_humano=chess.WHITE,
            motor=motor,
            controlador_robot=ctrl,
            tiempo_confirmacion=1.5,
        )
        inicio = matriz_posicion(chess.Board(), blancas_abajo=True)
        self.assertIsNone(s.observar(inicio, 0.0))
        self.assertIsNone(s.observar(inicio, 0.75))
        prog, cand = s.progreso_confirmacion(0.75)
        self.assertEqual(cand, 'inicio')
        self.assertAlmostEqual(prog, 0.5, places=2)
        self.assertFalse(s.iniciada)

        s.observar(inicio, 1.6)
        self.assertTrue(s.iniciada)

        b = chess.Board()
        b.push_uci('e2e4')
        m_e4 = matriz_posicion(b, blancas_abajo=True)
        self.assertIsNone(s.observar(m_e4, 2.0))
        self.assertIsNone(s.observar(m_e4, 2.8))
        prog_jug, cand_jug = s.progreso_confirmacion(2.8)
        self.assertEqual(cand_jug, 'e2e4')
        self.assertGreater(prog_jug, 0.4)
        self.assertLess(prog_jug, 0.9)

        jugada_h, resp_ia = s.observar_y_responder(m_e4, 3.6)
        self.assertIn('e2 -> e4', jugada_h)
        self.assertIsNotNone(resp_ia)
        self.assertEqual(s.ultima_jugada_humano_corta, 'e2->e4')
        self.assertIsNotNone(s.ultima_jugada_ia_corta)

    def test_modo_silencioso_serial_oculta_logs_robot(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import Mock, patch
        from comunicacion_serial import ControladorScorbot, leer_respuestas

        mock_ser = Mock()
        mock_ser.is_open = True
        mock_ser.in_waiting = 11
        mock_ser.read.return_value = b'Motors ON\r\n>.'

        buf_sil = io.StringIO()
        with redirect_stdout(buf_sil):
            resp = leer_respuestas(mock_ser, timeout_seg=1.0, mostrar_serial=False)
        self.assertIn('Motors ON', resp)
        self.assertNotIn('<- [Robot]:', buf_sil.getvalue())

        ctrl = ControladorScorbot(
            simulacion=False,
            puerto='/dev/cu.usbserial-test',
            espera_entre_comandos=0,
            mostrar_serial=False,
        )
        ctrl.ser = mock_ser
        buf_ctrl = io.StringIO()
        with patch('comunicacion_serial.time.sleep'), redirect_stdout(buf_ctrl):
            ctrl.conectar()
            ctrl.ejecutar_movimiento(chess.Board(), chess.Move.from_uci('e2e4'))
        salida = buf_ctrl.getvalue()
        self.assertNotIn('<- [Robot]:', salida)
        self.assertIn('[Robot] Ejecutando e4', salida)


if __name__ == '__main__':
    unittest.main()
