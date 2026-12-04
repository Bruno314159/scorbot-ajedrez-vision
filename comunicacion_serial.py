"""Comunicación serial con el brazo robótico Scorbot (lenguaje ACL) y GUI Tkinter.

Puede usarse de dos formas:
1. Como módulo importable (`ControladorScorbot`, `generar_secuencia_movimiento`,
   `enviar_instruccion`, `obtener_puertos`) sin abrir ventanas Tkinter.
2. Ejecutando directamente `python comunicacion_serial.py` para abrir la interfaz
   gráfica de depuración manual.
"""

import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter.filedialog import asksaveasfilename
from typing import List, Optional, Tuple

import chess
import serial
import serial.tools.list_ports

ARCHIVO_CAMARA_CONFIG = Path(__file__).resolve().parent / "camara_config.json"
PLANTILLA_APERTURA_DEFAULT = "JAW {apertura}"


# ==============================================================================
# Funciones de Comunicación Serie (compatibles con macOS y ACL Scorbot)
# ==============================================================================
def obtener_puertos() -> List[str]:
    """Detecta los conversores USB-Serial reales en macOS y Windows."""
    puertos = list(serial.tools.list_ports.comports())
    claves = ["usb", "wch", "ftdi", "modem", "slab", "cp210", "prolific"]
    dispositivos = [
        p.device
        for p in puertos
        if any(c in p.device.lower() for c in claves) or p.device.startswith("/dev/cu.usb")
    ]
    if not dispositivos:
        dispositivos = [
            p.device
            for p in puertos
            if "bluetooth" not in p.device.lower() and "debug-console" not in p.device.lower()
        ]
    return dispositivos


def _es_prompt_acl(texto: str) -> bool:
    """Detecta si el texto recibido finaliza con el prompt ACL ('>' o '>.')."""
    limpio = texto.strip()
    if not limpio:
        return False
    lineas = [ln.strip() for ln in limpio.splitlines() if ln.strip()]
    if not lineas:
        return False
    ultima = lineas[-1]
    return ultima in (">", ">.") or ultima.endswith(">.") or ultima.endswith(">")


def leer_respuestas(
    ser: serial.Serial,
    timeout_seg: float = 0.5,
    timeout_total: Optional[float] = None,
    mostrar_serial: bool = True,
) -> str:
    """Lee el búfer serie de forma no bloqueante, deteniéndose al detectar '>' o '>.'."""
    lineas: List[str] = []
    buffer_parcial = ""
    t_absoluto = time.monotonic()
    t_silencio = t_absoluto
    limite_total = (
        float(timeout_total)
        if timeout_total is not None
        else max(float(timeout_seg), 3.0)
    )

    while (
        (time.monotonic() - t_absoluto) < limite_total
        and (time.monotonic() - t_silencio) < timeout_seg
    ):
        pendientes = ser.in_waiting
        if pendientes > 0:
            raw_bytes = ser.read(pendientes)
            if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes:
                raw_bytes = ser.readline()
            if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
                texto_chunk = (
                    bytes(raw_bytes)
                    .decode("utf-8", errors="ignore")
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                )
                buffer_parcial += texto_chunk
                prompt_detectado = False
                if "\n" in buffer_parcial:
                    partes = buffer_parcial.split("\n")
                    buffer_parcial = partes[-1]
                    for ln in partes[:-1]:
                        limpia = ln.strip()
                        if limpia:
                            lineas.append(limpia)
                            if mostrar_serial:
                                print(f"<- [Robot]: {limpia}")
                            if _es_prompt_acl(limpia):
                                prompt_detectado = True
                if prompt_detectado or _es_prompt_acl(buffer_parcial):
                    cola = buffer_parcial.strip()
                    if cola:
                        lineas.append(cola)
                        if mostrar_serial:
                            print(f"<- [Robot]: {cola}")
                        buffer_parcial = ""
                    break
            t_silencio = time.monotonic()
        else:
            time.sleep(0.02)

    cola = buffer_parcial.strip()
    if cola:
        lineas.append(cola)
        if mostrar_serial:
            print(f"<- [Robot]: {cola}")
    return "\n".join(lineas)


def enviar_instruccion(
    ser: serial.Serial,
    cmd: str,
    pausa_char: float = 0.0,
    espera_post: float = 0.15,
    timeout_resp: float = 0.5,
    timeout_total: Optional[float] = None,
    mostrar_serial: bool = True,
) -> str:
    """Envía un comando ACL terminado estrictamente en retorno de carro (`\\r`).

    Nunca envía `\\r\\n` (que produce 'ACL - unrecognized request' en el Scorbot).
    Si `pausa_char > 0`, transmite carácter por carácter antes de `flush()`.
    """
    cmd_limpio = cmd.replace("\r", "").replace("\n", "").strip()
    if not cmd_limpio:
        return ""

    ser.reset_input_buffer()
    carga = f"{cmd_limpio}\r".encode("utf-8")
    if pausa_char > 0:
        for idx in range(len(carga)):
            ser.write(carga[idx : idx + 1])
            ser.flush()
            time.sleep(pausa_char)
    else:
        ser.write(carga)
        ser.flush()

    if espera_post > 0:
        time.sleep(espera_post)
    return leer_respuestas(
        ser,
        timeout_seg=timeout_resp,
        timeout_total=timeout_total,
        mostrar_serial=mostrar_serial,
    )


def leer_config_pinza(ruta: Path = ARCHIVO_CAMARA_CONFIG) -> Tuple[Optional[int], str]:
    """Lee apertura parcial de pinza y plantilla ACL desde camara_config.json."""
    try:
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        if not isinstance(datos, dict):
            return None, PLANTILLA_APERTURA_DEFAULT
    except (OSError, ValueError, TypeError):
        return None, PLANTILLA_APERTURA_DEFAULT

    raw_ap = datos.get("apertura_pinza")
    apertura = (
        raw_ap
        if isinstance(raw_ap, int) and not isinstance(raw_ap, bool) and 1 <= raw_ap <= 100
        else None
    )
    raw_cmd = datos.get("comando_apertura_pinza")
    comando = raw_cmd.strip() if isinstance(raw_cmd, str) and raw_cmd.strip() else PLANTILLA_APERTURA_DEFAULT
    return apertura, comando


def guardar_config_pinza(
    apertura_pinza: Optional[int],
    comando_apertura: Optional[str] = None,
    ruta: Path = ARCHIVO_CAMARA_CONFIG,
) -> dict:
    """Guarda `apertura_pinza` (1..100 o None) preservando el resto de camara_config.json."""
    if apertura_pinza is not None:
        if (
            not isinstance(apertura_pinza, int)
            or isinstance(apertura_pinza, bool)
            or not (1 <= apertura_pinza <= 100)
        ):
            raise ValueError("La apertura de pinza debe ser un entero entre 1 y 100, o None.")

    destino = Path(ruta)
    try:
        datos = json.loads(destino.read_text(encoding="utf-8"))
        if not isinstance(datos, dict):
            datos = {}
    except (OSError, ValueError, TypeError):
        datos = {}

    datos["apertura_pinza"] = apertura_pinza
    if comando_apertura is not None:
        datos["comando_apertura_pinza"] = str(comando_apertura).strip() or PLANTILLA_APERTURA_DEFAULT

    destino.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    return datos


def resolver_comando_apertura(
    apertura_pinza: Optional[int] = None,
    comando_apertura: Optional[str] = None,
) -> str:
    """Devuelve el comando ACL en mayúsculas para abrir la pinza (total o parcial)."""
    if apertura_pinza is not None:
        if (
            not isinstance(apertura_pinza, int)
            or isinstance(apertura_pinza, bool)
            or not (1 <= apertura_pinza <= 100)
        ):
            raise ValueError("La apertura de pinza debe ser un entero entre 1 y 100, o None.")

    if apertura_pinza is None or apertura_pinza >= 100:
        if isinstance(comando_apertura, str):
            limpio = comando_apertura.replace("\r", "").replace("\n", "").strip()
            if limpio and "{apertura}" not in limpio:
                return limpio.upper()
        return "OPEN"

    plantilla = (comando_apertura or PLANTILLA_APERTURA_DEFAULT).strip()
    if "{apertura}" in plantilla:
        cmd = plantilla.format(apertura=apertura_pinza)
    else:
        cmd = plantilla
    return cmd.replace("\r", "").replace("\n", "").strip().upper()


def generar_secuencia_movimiento(
    tablero_antes: chess.Board,
    movimiento: chess.Move,
    punto_reposo: str = "0",
    punto_captura: str = "CAP",
    punto_promocion: str = "PROMO",
    apertura_pinza: Optional[int] = None,
    comando_apertura: Optional[str] = None,
) -> List[str]:
    """Traduce una jugada legal de ajedrez a comandos ACL en mayúsculas para el Scorbot.

    Maneja jugadas normales, capturas, captura al paso, enroques y promociones,
    regresando siempre al `punto_reposo` para despejar el campo de visión.
    """
    if movimiento not in tablero_antes.legal_moves:
        raise ValueError(f"Jugada ilegal para generar secuencia Scorbot: {movimiento.uci()}")

    origen = chess.square_name(movimiento.from_square).upper()
    destino = chess.square_name(movimiento.to_square).upper()
    reposo = str(punto_reposo).strip().upper()
    captura = str(punto_captura).strip().upper()
    promo = str(punto_promocion).strip().upper()
    cmd_abrir = resolver_comando_apertura(
        apertura_pinza=apertura_pinza, comando_apertura=comando_apertura
    )

    comandos: List[str] = [cmd_abrir]

    # 1. Retirar pieza capturada (al paso o en casilla de destino)
    if tablero_antes.is_en_passant(movimiento):
        casilla_capturada = chess.square(
            chess.square_file(movimiento.to_square),
            chess.square_rank(movimiento.from_square),
        )
        coord_cap = chess.square_name(casilla_capturada).upper()
        comandos.extend([f"MOVE {coord_cap}", "CLOSE", f"MOVE {captura}", cmd_abrir])
    elif tablero_antes.is_capture(movimiento):
        comandos.extend([f"MOVE {destino}", "CLOSE", f"MOVE {captura}", cmd_abrir])

    # 2. Desplazar la pieza (o cambiar peón por pieza promocionada)
    if movimiento.promotion is not None:
        comandos.extend(
            [
                f"MOVE {origen}",
                "CLOSE",
                f"MOVE {captura}",
                cmd_abrir,
                f"MOVE {promo}",
                "CLOSE",
                f"MOVE {destino}",
                cmd_abrir,
            ]
        )
    else:
        comandos.extend([f"MOVE {origen}", "CLOSE", f"MOVE {destino}", cmd_abrir])

    # 3. Completar movimiento de la torre en caso de enroque
    if tablero_antes.is_castling(movimiento):
        fila_rey = chess.square_rank(movimiento.from_square)
        es_corto = chess.square_file(movimiento.to_square) == 6
        if fila_rey == 0:
            torre_origen, torre_destino = ("H1", "F1") if es_corto else ("A1", "D1")
        else:
            torre_origen, torre_destino = ("H8", "F8") if es_corto else ("A8", "D8")
        comandos.extend([f"MOVE {torre_origen}", "CLOSE", f"MOVE {torre_destino}", cmd_abrir])

    # 4. Retirar brazo a posición de reposo para liberar la cámara
    comandos.append(f"MOVE {reposo}")
    return comandos


class ControladorScorbot:
    """Controlador de alto nivel para enviar jugadas al Scorbot o simularlas."""

    def __init__(
        self,
        simulacion: bool = True,
        puerto: Optional[str] = None,
        baudrate: int = 9600,
        pausa_char: float = 0.0,
        espera_entre_comandos: float = 1.0,
        punto_reposo: str = "0",
        punto_captura: str = "CAP",
        punto_promocion: str = "PROMO",
        apertura_pinza: Optional[int] = None,
        comando_apertura: Optional[str] = None,
        cargar_config_pinza: bool = False,
        mostrar_serial: bool = True,
    ):
        self.simulacion = bool(simulacion)
        self.puerto = puerto
        self.baudrate = int(baudrate)
        self.pausa_char = float(pausa_char)
        self.espera_entre_comandos = float(espera_entre_comandos)
        self.punto_reposo = punto_reposo
        self.punto_captura = punto_captura
        self.punto_promocion = punto_promocion
        self.mostrar_serial = bool(mostrar_serial)
        if cargar_config_pinza and apertura_pinza is None:
            ap_cfg, cmd_cfg = leer_config_pinza()
            self.apertura_pinza = ap_cfg
            self.comando_apertura = comando_apertura or cmd_cfg
        else:
            self.apertura_pinza = apertura_pinza
            self.comando_apertura = comando_apertura
        self.ser = serial.Serial()
        self.historial_comandos: List[str] = []

    @property
    def comando_abrir_pinza(self) -> str:
        return resolver_comando_apertura(self.apertura_pinza, self.comando_apertura)

    def abrir_pinza(self) -> str:
        """Abre la pinza usando la apertura total o parcial configurada."""
        return self.enviar_comando(self.comando_abrir_pinza)

    def cerrar_pinza(self) -> str:
        """Cierra la pinza del Scorbot."""
        return self.enviar_comando("CLOSE")

    @property
    def conectado(self) -> bool:
        if self.simulacion:
            return True
        return bool(self.ser is not None and self.ser.is_open)

    def conectar(self, puerto: Optional[str] = None) -> bool:
        if puerto is not None:
            self.puerto = puerto
        if self.simulacion:
            print("[SIMULACIÓN SCORBOT] Modo simulación activo (sin hardware conectado).")
            return True

        if not self.puerto:
            puertos = obtener_puertos()
            if not puertos:
                print("[!] No se detectó ningún puerto USB-Serial disponible.")
                return False
            self.puerto = puertos[0]

        try:
            if self.ser.is_open:
                self.ser.close()
            self.ser.port = self.puerto
            self.ser.baudrate = self.baudrate
            self.ser.bytesize = serial.EIGHTBITS
            self.ser.parity = serial.PARITY_NONE
            self.ser.stopbits = serial.STOPBITS_ONE
            self.ser.timeout = 1
            self.ser.rtscts = False
            self.ser.dsrdtr = False
            self.ser.xonxoff = False
            self.ser.open()

            if self.ser.is_open:
                time.sleep(1.2)
                self.enviar_comando("CON", timeout_resp=3.0, timeout_total=3.0)
                print(f"[OK] Scorbot conectado en {self.puerto} (motores energizados).")
                return True
        except (serial.SerialException, OSError) as error:
            print(f"[!] Error al conectar con Scorbot en {self.puerto}: {error}")
        return False

    def desconectar(self) -> None:
        if self.simulacion:
            return
        try:
            if self.ser is not None and self.ser.is_open:
                try:
                    self.enviar_comando("COFF")
                finally:
                    self.ser.close()
                    print("[OK] Scorbot desconectado de forma segura.")
        except (serial.SerialException, OSError) as error:
            print(f"[!] Error al desconectar Scorbot: {error}")

    def enviar_comando(
        self,
        cmd: str,
        timeout_resp: float = 0.5,
        timeout_total: Optional[float] = None,
    ) -> str:
        cmd_limpio = cmd.replace("\r", "").replace("\n", "").strip()
        if not cmd_limpio:
            return ""

        self.historial_comandos.append(cmd_limpio)
        if self.simulacion:
            if self.mostrar_serial:
                print(f"[SIMULACIÓN SCORBOT] -> {cmd_limpio}\\r")
            return ""

        if not self.ser.is_open:
            raise serial.SerialException("El puerto serial del Scorbot no está abierto.")

        if self.mostrar_serial:
            print(f"-> [Scorbot]: {cmd_limpio}")
        return enviar_instruccion(
            self.ser,
            cmd_limpio,
            pausa_char=self.pausa_char,
            timeout_resp=timeout_resp,
            timeout_total=timeout_total,
            mostrar_serial=self.mostrar_serial,
        )

    def ejecutar_secuencia(
        self, comandos: List[str], espera_entre_comandos: Optional[float] = None
    ) -> List[str]:
        pausa = (
            self.espera_entre_comandos
            if espera_entre_comandos is None
            else float(espera_entre_comandos)
        )
        respuestas: List[str] = []
        for idx, cmd in enumerate(comandos):
            respuestas.append(self.enviar_comando(cmd))
            if not self.simulacion and idx < len(comandos) - 1 and pausa > 0:
                time.sleep(pausa)
        return respuestas

    def ejecutar_movimiento(
        self, tablero_antes: chess.Board, movimiento: chess.Move
    ) -> List[str]:
        comandos = generar_secuencia_movimiento(
            tablero_antes,
            movimiento,
            punto_reposo=self.punto_reposo,
            punto_captura=self.punto_captura,
            punto_promocion=self.punto_promocion,
            apertura_pinza=self.apertura_pinza,
            comando_apertura=self.comando_apertura,
        )
        san = tablero_antes.san(movimiento)
        modo = "SIMULACIÓN" if self.simulacion else f"SCORBOT ({self.puerto})"
        if self.mostrar_serial:
            print(f"\n=== Ejecución física [{modo}] para {san} ({movimiento.uci()}) ===")
            self.ejecutar_secuencia(comandos)
        else:
            print(f"[Robot] Ejecutando {san} ({movimiento.uci()})...")
            self.ejecutar_secuencia(comandos)
            print("[Robot] Movimiento completado.")
        return comandos


# ==============================================================================
# Interfaz Gráfica Tkinter (solo se instancia al ejecutar este archivo directo)
# ==============================================================================
def iniciar_gui() -> None:
    """Abre la ventana Tkinter de comunicación serial manual con el Scorbot."""
    serial_port = serial.Serial()

    def click_conectar():
        puerto = combo_puertos.get()
        if not puerto or "No hay" in puerto:
            messagebox.showerror("Error", "No hay ningún cable USB-Serial seleccionado.")
            return

        try:
            if serial_port.is_open:
                serial_port.close()

            serial_port.port = puerto
            serial_port.baudrate = 9600
            serial_port.bytesize = serial.EIGHTBITS
            serial_port.parity = serial.PARITY_NONE
            serial_port.stopbits = serial.STOPBITS_ONE
            serial_port.timeout = 1
            serial_port.rtscts = False
            serial_port.dsrdtr = False
            serial_port.xonxoff = False
            serial_port.open()

            ventana.update()
            time.sleep(1.2)  # Pausa de estabilización requerida en macOS

            resp_con = enviar_instruccion(
                serial_port, "CON", timeout_resp=3.0, timeout_total=3.0
            )
            lbl_estado.config(text="Conectado", bg="#2E7D32")
            txt_recibidos.delete(1.0, tk.END)
            txt_recibidos.insert(tk.END, f"--- Conectado a {puerto} ---\n{resp_con}\n")
        except Exception as e:
            lbl_estado.config(text="Desconectado", bg="#C62828")
            messagebox.showerror("Error de Conexión", f"No se pudo conectar:\n{e}")

    def click_desconectar():
        try:
            if serial_port.is_open:
                enviar_instruccion(serial_port, "COFF")
                serial_port.close()
        except Exception as e:
            print(f"[!] Error al desconectar: {e}")
        finally:
            lbl_estado.config(text="Desconectado", bg="#C62828")
            txt_recibidos.insert(tk.END, "\n--- Conexión finalizada ---\n")

    def enviar_comando_robot(cmd):
        if not serial_port.is_open:
            messagebox.showwarning("Sin conexión", "Primero debes conectarte al robot.")
            return ""
        cmd_limpio = cmd.strip()
        if not cmd_limpio:
            return ""
        print(f"\n-> [Enviando]: {cmd_limpio}")
        try:
            return enviar_instruccion(serial_port, cmd_limpio)
        except Exception as e:
            print(f"[!] Error al enviar: {e}")
            return f"Error: {e}"

    def ejecutar_comando_directo(cmd):
        resp = enviar_comando_robot(cmd)
        txt_recibidos.insert(tk.END, f"> {cmd}\n{resp}\n")
        txt_recibidos.see(tk.END)
        ventana.update()

    def click_enviar():
        if not serial_port.is_open:
            messagebox.showwarning("Aviso", "Primero presiona 'Conectar'.")
            return

        contenido = txt_enviar.get(1.0, tk.END).strip()
        if not contenido:
            return

        try:
            segundos = int(combo_t.get())
        except ValueError:
            segundos = 0

        lineas = [l.strip() for l in contenido.splitlines() if l.strip()]
        for idx, linea in enumerate(lineas):
            resp = enviar_comando_robot(linea)
            txt_recibidos.insert(tk.END, f"> {linea}\n{resp}\n")
            txt_recibidos.see(tk.END)
            ventana.update()

            if idx < len(lineas) - 1 and segundos > 0:
                for _ in range(segundos * 10):
                    time.sleep(0.1)
                    ventana.update()

        txt_enviar.delete(1.0, tk.END)
        messagebox.showinfo("Resultado", "Comandos ejecutados correctamente.")

    def click_guardar():
        ruta = asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Archivos de Texto", "*.txt"), ("Todos los archivos", "*.*")],
            title="Guardar Registro",
        )
        if ruta:
            try:
                with open(ruta, "w", encoding="utf-8") as f:
                    f.write(txt_recibidos.get(1.0, tk.END))
                messagebox.showinfo("Guardado", "Archivo exportado con éxito.")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar el archivo:\n{e}")

    def al_cerrar():
        click_desconectar()
        ventana.destroy()

    ventana = tk.Tk()
    ventana.title("Comunicación Serial")
    ventana.geometry("690x490")
    ventana.resizable(False, False)
    ventana.configure(bg="#ECEFF1")

    style = ttk.Style()
    style.theme_use("clam")
    style.configure(
        "TButton",
        font=("Helvetica", 10, "bold"),
        background="#E0E0E0",
        foreground="#212121",
        borderwidth=1,
        padding=4,
    )
    style.map("TButton", background=[("active", "#BDBDBD"), ("pressed", "#9E9E9E")])
    style.configure(
        "Accent.TButton",
        font=("Helvetica", 10, "bold"),
        background="#1976D2",
        foreground="white",
        padding=5,
    )
    style.map("Accent.TButton", background=[("active", "#1565C0"), ("pressed", "#0D47A1")])
    style.configure("TCombobox", font=("Helvetica", 10), padding=3)

    lbl_estado = tk.Label(
        ventana,
        text="Desconectado",
        bg="#C62828",
        fg="white",
        font=("Helvetica", 11, "bold"),
        relief="flat",
        padx=12,
        pady=3,
    )
    lbl_estado.place(x=245, y=14, width=200, height=26)

    btn_conectar = ttk.Button(ventana, text="Conectar", style="Accent.TButton", command=click_conectar)
    btn_conectar.place(x=30, y=52, width=115, height=28)

    puertos_disp = obtener_puertos() or ["No hay dispositivos"]
    combo_puertos = ttk.Combobox(
        ventana,
        state="readonly",
        values=puertos_disp,
        postcommand=lambda: combo_puertos.configure(
            values=obtener_puertos() or ["No hay dispositivos"]
        ),
    )
    combo_puertos.place(x=155, y=53, width=250, height=26)
    if combo_puertos["values"]:
        combo_puertos.current(0)

    btn_desconectar = ttk.Button(ventana, text="Desconectar", command=click_desconectar)
    btn_desconectar.place(x=415, y=52, width=120, height=28)

    btn_con_quick = ttk.Button(
        ventana, text="CON (Power)", command=lambda: ejecutar_comando_directo("CON")
    )
    btn_con_quick.place(x=545, y=52, width=115, height=28)

    combo_t = ttk.Combobox(ventana, state="readonly", values=[str(i) for i in range(10)])
    combo_t.place(x=155, y=85, width=250, height=26)
    combo_t.set("0")

    botones = [
        ("Run pcplc", "RUN PCPLC"),
        ("Abortar", "ABORT"),
        ("Run ppnb", "RUN PPNB"),
        ("Coff", "COFF"),
        ("Move 0", "MOVE 0"),
        ("Open", "OPEN"),
        ("Close", "CLOSE"),
    ]
    y_offset = 125
    for texto, comando in botones:
        btn = ttk.Button(
            ventana, text=texto, command=lambda c=comando: ejecutar_comando_directo(c)
        )
        btn.place(x=30, y=y_offset, width=115, height=28)
        y_offset += 34

    apertura_guardada, plantilla_guardada = leer_config_pinza()
    lbl_pinza = tk.Label(
        ventana,
        text="Apertura pinza (%)",
        bg="#ECEFF1",
        fg="#37474F",
        font=("Helvetica", 9, "bold"),
    )
    lbl_pinza.place(x=30, y=366)
    combo_pinza = ttk.Combobox(
        ventana,
        values=["MAX (OPEN)", "25", "35", "45", "55", "65", "75"],
    )
    combo_pinza.place(x=30, y=388, width=115, height=26)
    combo_pinza.set(str(apertura_guardada) if apertura_guardada is not None else "MAX (OPEN)")

    def click_apertura_parcial():
        raw = combo_pinza.get().strip().upper()
        if raw in ("", "MAX (OPEN)", "MAX", "OPEN", "100"):
            apertura = None
        else:
            try:
                apertura = int(raw)
                if not (1 <= apertura <= 99):
                    raise ValueError
            except ValueError:
                messagebox.showerror(
                    "Valor inválido",
                    "Ingresa un entero de 1 a 99 (%) o 'MAX (OPEN)'.",
                )
                return
        guardar_config_pinza(apertura)
        cmd = resolver_comando_apertura(apertura, plantilla_guardada)
        ejecutar_comando_directo(cmd)

    btn_pinza_parcial = ttk.Button(
        ventana, text="Abrir Parcial", command=click_apertura_parcial
    )
    btn_pinza_parcial.place(x=30, y=420, width=115, height=28)

    lbl_env = tk.Label(
        ventana, text="Datos Enviados", bg="#ECEFF1", fg="#37474F", font=("Helvetica", 10, "bold")
    )
    lbl_env.place(x=165, y=125)

    txt_enviar = tk.Text(
        ventana,
        font=("Menlo", 10),
        bg="#FFFFFF",
        fg="#212121",
        relief="solid",
        bd=1,
        padx=6,
        pady=6,
    )
    txt_enviar.place(x=165, y=148, width=230, height=160)

    btn_enviar = ttk.Button(ventana, text="Enviar", style="Accent.TButton", command=click_enviar)
    btn_enviar.place(x=215, y=318, width=130, height=32)

    lbl_nota = tk.Label(
        ventana,
        text="NOTA: Recuerde seleccionar\nun valor para el temporizador",
        bg="#ECEFF1",
        fg="#546E7A",
        font=("Helvetica", 9, "italic"),
        justify="center",
    )
    lbl_nota.place(x=185, y=362)

    lbl_rec = tk.Label(
        ventana, text="Datos Recibidos", bg="#ECEFF1", fg="#37474F", font=("Helvetica", 10, "bold")
    )
    lbl_rec.place(x=415, y=125)

    txt_recibidos = tk.Text(
        ventana,
        font=("Menlo", 9),
        bg="#FFFFFF",
        fg="#212121",
        relief="solid",
        bd=1,
        padx=6,
        pady=6,
    )
    txt_recibidos.place(x=415, y=148, width=245, height=245)

    btn_guardar = ttk.Button(ventana, text="Guardar", command=click_guardar)
    btn_guardar.place(x=475, y=405, width=125, height=30)

    ventana.protocol("WM_DELETE_WINDOW", al_cerrar)
    ventana.mainloop()


if __name__ == "__main__":
    iniciar_gui()
