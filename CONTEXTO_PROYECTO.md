# Contexto del proyecto: Scorbot juega ajedrez

> Archivo de referencia para toda modificación futura de código. Mantenerlo actualizado.

## 1. Entorno y hardware
- SO: macOS (MacBook Pro).
- Entorno virtual: Python 3.14+ en `.venv` dentro de `/Users/brunoaldanahernandez/Documents/Practica 1/Proyecto/`. Ejecutar siempre con ese intérprete (el `python3` del sistema no tiene numpy/opencv/chess).
- Robot: Scorbot-ER (Eshed Robotec), lenguaje ACL.
- Serial: conversor USB-Serial (`/dev/cu.usbserial-*`), 9600 baudios, 8N1, `timeout=1`, `rtscts=False`, `dsrdtr=False`, `xonxoff=False`.
- **Regla crítica ACL**: terminar comandos solo con `\r` (`b"\r"`). Nunca `\r\n` (provoca "ACL - unrecognized request").
- Enlace serial validado: `comunicacion_serial.py` implementa `enviar_instruccion(ser, cmd, pausa_char=0.0)` (terminador estricto `\r` y `flush()`) y `ControladorScorbot` (soporta modo simulación y hardware real con `CON`/`COFF` y secuencias `OPEN`, `MOVE`, `CLOSE`, enroques, capturas, captura al paso y promociones).

## 2. Cámaras en macOS (OpenCV)
- Índice 0: FaceTime integrada.
- Cámara de Continuidad (iPhone): macOS la vincula por defecto y altera índices o bloquea la captura ("Error de captura: la cámara está conectada pero no entregó imagen").
- Webcam del robot: USB externa montada sobre el Scorbot.
- Reglas para `deteccion_tablero.py` y `CamTab.py`:
  - `abrir_camara()` prioriza `--camara`, luego `camara_config.json`, y finalmente `seleccionar_camara_interactiva()` (nunca recorre índices a ciegas ni despierta FaceTime/iPhone).
  - `DetectorTablero.capturar()` utiliza lectura con timeout (`_leer_frame_con_timeout`) y ofrece `capturar_y_rectificar()`.

## 3. Módulos (Modo Persona vs 1 / Humano vs IA)
- `motor_ajedrez.py`: clase `MotorAjedrez` con búsqueda Negamax + poda Alfa-Beta y quiescencia en `python-chess` (funciona sin binarios externos; usa Stockfish automáticamente si está instalado en el sistema).
- `comunicacion_serial.py`: `ControladorScorbot`, `generar_secuencia_movimiento()`, `enviar_instruccion()`, `obtener_puertos()`, e interfaz Tkinter aislada en `iniciar_gui()` (solo se abre al ejecutar `python comunicacion_serial.py` directamente).
- `partida.py`: `SeguimientoPartida` con orientación dinámica (`blancas_abajo=True/False`), deducción y validación de jugadas legales (`deducir_jugada`, `registrar_jugada_humana_desde_matriz`), turno de la IA (`ejecutar_turno_ia`), formato ASCII (`formatear_tablero`) y detección de jaque, jaque mate y tablas/ahogado (`describir_fin_partida`).
- `deteccion_tablero.py`: clase `DetectorTablero`, calibración geométrica JSON en `calibracion_tablero.json`, centros `a1-h8` y `cargar_calibracion(..., respetar_orientacion=...)`.
- `CamTab.py`: flujo principal Persona vs IA (en vivo con `analizar_en_vivo` y por turnos con `jugar_por_turnos`), configuración inicial de bando (Blancas/Negras) y modo (Scorbot conectado o simulación) mediante `configurar_partida_interactiva()` o flags `--color`, `--simulacion`, `--scorbot`, `--puerto`, `--profundidad`.
- Dependencias: `numpy`, `opencv-python`, `chess`, `pyserial` (listadas en `requirements.txt`).

## 4. Comandos de ejecución y pruebas
- Ejecutar juego Persona vs IA:
  `./.venv/bin/python CamTab.py` (o `./.venv/bin/python CamTab.py --color blancas --simulacion`)
- Ejecutar depuración manual del Scorbot (Tkinter):
  `./.venv/bin/python comunicacion_serial.py`
- Ejecutar suite completa de pruebas unitarias:
  `./.venv/bin/python -m unittest discover -s . -p 'test_*.py' -v`
