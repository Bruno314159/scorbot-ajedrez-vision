# 🤖 Scorbot Chess Vision Controller

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![PySerial](https://img.shields.io/badge/PySerial-3.5%2B-007ACC)](https://pyserial.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Sistema integrado de **visión artificial**, **inteligencia artificial de ajedrez** y **control serial ACL** para jugar partidas completas *Persona vs IA* con un brazo robótico **Scorbot-ER** (Eshed Robotec).

El sistema captura el tablero mediante una cámara USB o IP, rectifica la perspectiva a una vista cenital de `512×512 px`, reconoce la posición de las 64 casillas (`a1–h8`), valida jugadas legales con `python-chess`, calcula la respuesta mediante un motor Minimax/Negamax con poda Alfa-Beta (o Stockfish UCI si está instalado) y traduce cada movimiento a secuencias de comandos ACL listas para ejecutarse en el robot o en modo simulación.

---

## ✨ Características principales

- **Calibración geométrica `512×512` (`deteccion_tablero.py`)**: detección de las 4 esquinas del tablero (automática con validación 8×8 o selección manual interactiva), diagnóstico de iluminación/contraste, rectificación por homografía a vista cenital, cálculo exacto del centro de cada casilla `a1–h8` y persistencia local en `calibracion_tablero.json`.
- **Detección y seguimiento de partidas 8×8 (`CamTab.py` y `partida.py`)**: calibración por plantillas desde la posición inicial, filtrado por estabilidad temporal (evita falsos positivos al mover la mano), soporte de orientación dinámica (`blancas_abajo`) y validación de todas las reglas oficiales de ajedrez (capturas, enroque, promoción, captura al paso, jaque mate y tablas).
- **Motor de ajedrez integrado (`motor_ajedrez.py`)**: búsqueda **Negamax / Minimax con poda Alfa-Beta**, ordenamiento heurístico MVV-LVA, búsqueda de quiescencia y tablas posicionales pieza-casilla (PST). Funciona 100 % en Python sin binarios externos y utiliza **Stockfish** automáticamente vía UCI si está disponible en el sistema.
- **Control serial ACL seguro para Scorbot-ER (`comunicacion_serial.py` y `control_encoder.py`)**: comunicación a `9600 baudios (8N1)` con terminador estricto de retorno de carro (`\r`, evitando `\r\n`), generación automática de secuencias (`OPEN`, `MOVE`, `CLOSE`, `CON`, `COFF`), modo simulación sin hardware, GUI Tkinter de depuración manual y control fino por encoders/coordenadas cartesianas.
- **Gestión robusta de cámaras en macOS**: selector interactivo persistido en `camara_config.json` y lectura de fotogramas con *timeout* para evitar bloqueos con *Continuity Camera* (iPhone).

---

## 🏗️ Arquitectura del proyecto

| Archivo | Rol | Descripción |
| :--- | :--- | :--- |
| `CamTab.py` | **Orquestador principal y visión** | Flujo *Persona vs IA* en vivo y por turnos, calibración por plantillas, panel OpenCV interactivo, selección de cámara y configuración CLI (`--color`, `--simulacion`, `--scorbot`, `--puerto`, `--profundidad`). |
| `deteccion_tablero.py` | **Calibración geométrica** | Clase `DetectorTablero` para detección de esquinas, diagnóstico de brillo/contraste, rectificación cenital `512×512`, mapeo de centros `a1–h8` y guardado/carga JSON. |
| `partida.py` | **Lógica y estado de partida** | Clase `SeguimientoPartida`: orientación dinámica del tablero, deducción legal de jugadas desde matriz 8×8, turno de IA, tablero ASCII y detección de fin de partida. |
| `motor_ajedrez.py` | **Motor de IA** | Clase `MotorAjedrez` con búsqueda Negamax + poda Alfa-Beta, quiescencia, evaluación material/posicional y soporte opcional para Stockfish UCI. |
| `comunicacion_serial.py` | **Controlador ACL y GUI** | Clase `ControladorScorbot`, traductor `generar_secuencia_movimiento()`, envío seguro con `\r` (`enviar_instruccion()`), detección de puertos USB-Serial e interfaz Tkinter de depuración (`iniciar_gui()`). |
| `control_encoder.py` | **Control de bajo nivel (CLI)** | Consola interactiva para desplazar ejes del Scorbot lentamente por pulsos de encoder (`SETPV`/`TEACHR`) o coordenadas cartesianas (`TEACH`). |
| `test_camtab.py` | **Pruebas de visión** | Pruebas unitarias sin cámara sobre recortes seguros, calibración y reconocimiento con tableros sintéticos. |
| `test_partida.py` | **Pruebas de reglas e IA** | Pruebas unitarias de estabilidad temporal, capturas, enroques, promociones y ciclo *Persona vs IA*. |
| `test_vivo.py` | **Pruebas de interfaz y concurrencia** | Pruebas unitarias con *mocks* del panel en vivo, modo por turnos y aislamiento de Tkinter. |

---

## 📦 Requisitos e instalación

- **Python 3.10+** (probado en macOS con entorno virtual `.venv`).
- Dependencias declaradas en `requirements.txt`: `numpy`, `opencv-python`, `chess` (`python-chess`) y `pyserial`.
- *(Opcional)* **Stockfish** instalado en el `PATH` del sistema para delegar la búsqueda de la IA vía UCI.

```sh
# 1. Clonar el repositorio
git clone https://github.com/Bruno314159/scorbot-ajedrez-vision.git
cd scorbot-ajedrez-vision

# 2. Crear y preparar el entorno virtual
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

> **Nota:** Se requiere `opencv-python` (no la variante `headless`) para mostrar las ventanas de calibración y el panel interactivo en vivo. En macOS, concede permiso de cámara a la terminal o editor desde donde ejecutes Python.

---

## 🚀 Guía de uso

### 1. Modo simulación (Persona vs IA sin hardware Scorbot)
Imprime las secuencias ACL generadas en consola sin requerir conexión serial con el robot:

```sh
./.venv/bin/python CamTab.py --color blancas --simulacion
```

También puedes elegir jugar con negras o ajustar la profundidad del motor integrado:

```sh
./.venv/bin/python CamTab.py --color negras --simulacion --profundidad 3
```

### 2. Modo con cámara y Scorbot físico
Primero (opcional, recomendado en macOS), selecciona y guarda el índice de tu cámara USB en `camara_config.json`:

```sh
./.venv/bin/python CamTab.py --seleccionar-camara
```

Luego inicia la partida conectando cámara y puerto USB-Serial del Scorbot:

```sh
./.venv/bin/python CamTab.py --camara 0 --color blancas --scorbot --puerto /dev/cu.usbserial-XXXX
```

> Si omites `--puerto`, el programa detectará automáticamente los adaptadores USB-Serial conectados. Si omites `--camara`, utilizará la cámara guardada en `camara_config.json`.

**Menú interactivo principal de `CamTab.py`:**
1. **Jugar Persona vs IA en vivo** (cámara continua con atajos: `M` marcar tablero, `A` búsqueda automática, `P` pausar/reanudar, `N` nueva partida, `C` imprimir posición, `Q`/`Esc` volver al menú).
2. **Jugar Persona vs IA por turnos** (captura bajo demanda).
3. **Aprender piezas** (calibración de plantillas desde la posición inicial).
4. **Analizar una foto** (modo depuración).
5. **Cambiar configuración** (bando, Scorbot o simulación).

**Calibración geométrica independiente del tablero (`deteccion_tablero.py`):**

```sh
./.venv/bin/python deteccion_tablero.py --calibrar
```

### 3. GUI de depuración serial (Tkinter)
Abre la interfaz gráfica independiente para probar comandos ACL directos (`CON`, `COFF`, `MOVE 0`, `OPEN`, `CLOSE`, `ABORT`, etc.) y registrar respuestas del controlador:

```sh
./.venv/bin/python comunicacion_serial.py
```

### 4. Control fino por encoders / coordenadas cartesianas (CLI)
Permite mover articulaciones lentamente por pulsos de encoder (`lento <eje 1-5> <pulsos>`) o en coordenadas cartesianas (`cart <x|y|z|p|r> <valor>`):

```sh
./.venv/bin/python control_encoder.py
```

### 5. Suite de pruebas unitarias
Ejecuta todas las pruebas automatizadas sin necesidad de cámara ni brazo robótico conectado:

```sh
./.venv/bin/python -m unittest discover -s . -p 'test_*.py' -v
```

---

## 👨‍💻 Autores y créditos

- **Bruno Aldana Hernández** — Laboratorio CIMUBB / Universidad del Bío-Bío.

## 📄 Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta el archivo [LICENSE](./LICENSE) para más detalles.
