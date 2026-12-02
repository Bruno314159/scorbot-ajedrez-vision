import sys
import time
import re
import serial
import serial.tools.list_ports

def obtener_puerto():
    """Busca y filtra exclusivamente adaptadores USB-Serial reales en macOS."""
    puertos = list(serial.tools.list_ports.comports())
    claves_usb = ["usb", "wch", "ftdi", "modem", "slab", "cp210", "prolific"]
    
    puertos_validos = [
        p.device for p in puertos 
        if any(clave in p.device.lower() for clave in claves_usb)
    ]
    
    if not puertos_validos:
        print("\n[!] ERROR: No se detectó ningún conversor USB-Serial o robot.")
        sys.exit(1)
        
    return puertos_validos[0]

def limpiar_eco(ser):
    """Lee e imprime todo lo que haya en el búfer del robot."""
    lineas = []
    while ser.in_waiting > 0:
        linea = ser.readline().decode("utf-8", errors="ignore").strip()
        if linea:
            lineas.append(linea)
            print(f"<- [Robot]: {linea}")
    return "\n".join(lineas)

def enviar_cmd(ser, cmd, espera=0.35):
    """Envía un comando al Scorbot respetando los tiempos de procesamiento de ACL."""
    ser.reset_input_buffer()
    ser.write((cmd + "\r").encode("utf-8"))
    time.sleep(espera)
    return limpiar_eco(ser)

def dialogar_interactivo(ser, cmd_inicial, lista_valores):
    """
    Envía un comando que abre prompts interactivos (como SETPV o TEACH)
    y responde uno por uno cada valor solicitado por la controladora.
    """
    ser.reset_input_buffer()
    ser.write((cmd_inicial + "\r").encode("utf-8"))
    time.sleep(0.35)
    limpiar_eco(ser)
    
    salida_total = ""
    for val in lista_valores:
        ser.write(f"{val}\r".encode("utf-8"))
        time.sleep(0.25)
        salida_total += limpiar_eco(ser) + "\n"
        
    time.sleep(0.3)
    salida_total += limpiar_eco(ser)
    return salida_total

def mover_eje_lento(ser, eje, delta_pulsos, velocidad=3):
    """
    Lee los encoders actuales del Scorbot, suma delta_pulsos al eje indicado,
    graba la nueva postura articular en P2 usando SETPV y ejecuta MOVE P2.
    """
    print(f"\n[Auto] Moviendo Eje {eje} ({delta_pulsos:+} pulsos) a SPEED {velocidad}...")
    enviar_cmd(ser, f"SPEED {velocidad}")
    enviar_cmd(ser, "DEFP P2")
    enviar_cmd(ser, "HERE P2")
    
    # Leer las cuentas de encoder actuales guardadas en P2
    resp = enviar_cmd(ser, "LISTPV P2", espera=0.6)
    pares = re.findall(r"([1-5]):\s*(-?\d+)", resp)
    
    if len(pares) < 5:
        print("[!] No se pudieron leer los encoders de P2. Verifica que esté en CON.")
        return

    valores = {int(k): int(v) for k, v in pares}
    valores[eje] += delta_pulsos
    lista_nuevos = [valores[i] for i in range(1, 6)]
    
    # Método 1: SETPV P2 (Define la posición directamente en pulsos de encoder 1..5)
    res_setpv = dialogar_interactivo(ser, "SETPV P2", lista_nuevos)
    
    # Si esta versión de ACL pide SETPV en una sola línea o usa TEACHR relativo:
    if "unrecognized" in res_setpv.lower() or "error" in res_setpv.lower():
        deltas = [delta_pulsos if i == eje else 0 for i in range(1, 6)]
        dialogar_interactivo(ser, "TEACHR P2", deltas)

    print("[Auto] Ejecutando MOVE P2...")
    enviar_cmd(ser, "MOVE P2", espera=0.5)

def mover_xyz_lento(ser, eje_cart, delta_decimas, velocidad=3):
    """
    Mueve el brazo en coordenadas cartesianas (X, Y, Z, P, R) usando TEACH P2.
    Nota: En ACL las coordenadas X, Y, Z están expresadas en décimas de milímetro (10 = 1 mm).
    """
    indices = {"x": 0, "y": 1, "z": 2, "p": 3, "r": 4}
    if eje_cart not in indices:
        print("[!] Eje cartesiano inválido. Usa: x, y, z, p, o r")
        return

    print(f"\n[Auto] Moviendo Cartesiano {eje_cart.upper()} ({delta_decimas:+}) a SPEED {velocidad}...")
    enviar_cmd(ser, f"SPEED {velocidad}")
    enviar_cmd(ser, "DEFP P2")
    enviar_cmd(ser, "HERE P2")
    
    # Enviar Enter vacío ("\r") en los ejes que queremos mantener iguales, y el nuevo valor o relativo
    resp = enviar_cmd(ser, "LISTPV P2", espera=0.6)
    coords = re.findall(r"([XYZPR]):\s*(-?\d+)", resp)
    if len(coords) < 5:
        print("[!] No hay coordenadas cartesianas válidas (el robot puede requerir HOME).")
        return
        
    mapa_c = {k.lower(): int(v) for k, v in coords}
    mapa_c[eje_cart] += delta_decimas
    lista_cart = [mapa_c["x"], mapa_c["y"], mapa_c["z"], mapa_c["p"], mapa_c["r"]]
    
    dialogar_interactivo(ser, "TEACH P2", lista_cart)
    print("[Auto] Ejecutando MOVE P2...")
    enviar_cmd(ser, "MOVE P2", espera=0.5)

def main():
    BAUDRATE = 9600
    puerto = obtener_puerto()

    try:
        ser = serial.Serial(
            port=puerto,
            baudrate=BAUDRATE,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1
        )
        time.sleep(2)
        
        print("\n" + "=" * 62)
        print(f" Conectado a {puerto} ({BAUDRATE} baudios)")
        print(" Comandos rápidos integrados:")
        print("  - lento <eje 1-5> <pulsos>   : Mueve motor por encoder a SPEED 3")
        print("                                 Ej: lento 5 50  |  lento 1 -100")
        print("  - cart <x|y|z|p|r> <valor>   : Mueve en coordenadas cartesianas")
        print("                                 Ej: cart z 50   |  cart r 20")
        print("  - salir                      : Cerrar sesión")
        print("=" * 62 + "\n")
        
        while True:
            entrada = input("Encoder > ").strip()
            
            if entrada.lower() in ["salir", "exit", "quit"]:
                break
            if not entrada:
                continue

            partes = entrada.split()
            
            # Comando: lento <eje 1-5> <pulsos> [velocidad_opcional]
            if partes[0].lower() == "lento" and len(partes) in [3, 4]:
                try:
                    eje = int(partes[1])
                    pulsos = int(partes[2])
                    vel = int(partes[3]) if len(partes) == 4 else 3
                    mover_eje_lento(ser, eje, pulsos, vel)
                except ValueError:
                    print("[!] Uso: lento <eje 1-5> <pulsos> [velocidad]")
                continue

            # Comando: cart <x|y|z|p|r> <valor> [velocidad_opcional]
            if partes[0].lower() == "cart" and len(partes) in [3, 4]:
                try:
                    eje_c = partes[1].lower()
                    val_c = int(partes[2])
                    vel = int(partes[3]) if len(partes) == 4 else 3
                    mover_xyz_lento(ser, eje_c, val_c, vel)
                except ValueError:
                    print("[!] Uso: cart <x|y|z|p|r> <valor> [velocidad]")
                continue

            for linea_cmd in entrada.splitlines():
                cmd_limpio = linea_cmd.strip()
                if cmd_limpio:
                    enviar_cmd(ser, cmd_limpio)

    except serial.SerialException as error:
        print(f"\n[!] Error en el puerto serie: {error}")
    finally:
        if 'ser' in locals() and ser.is_open:
            ser.close()
            print("\nConexión serie cerrada de forma segura.")

if __name__ == "__main__":
    main()