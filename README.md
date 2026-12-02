# Detector de tablero por cámara

Instalación y ejecución (primero entra en `Proyecto`, aunque la terminal esté en `Practica 1`):

```sh
cd "/Users/brunoaldanahernandez/Documents/Practica 1/Proyecto"
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python CamTab.py --camara 0
```

Para volver a ejecutar después de instalar, basta con el comando `cd` anterior y `./.venv/bin/python CamTab.py --camara 0`. No necesitas activar el entorno: estos comandos usan directamente el Python de `Proyecto/.venv`. Mantén las comillas en las rutas con espacios.

Si aparece `can't open file .../Practica 1/CamTab.py` o no encuentra `requirements.txt`, la terminal está en la carpeta incorrecta. En VS Code, selecciona **Python: Select Interpreter** y elige `Proyecto/.venv/bin/python` para que el editor use el mismo entorno.

Sin `--camara`, intenta los índices 1, 2 y 0. También acepta una URL de cámara IP que OpenCV pueda abrir. En macOS, permite el acceso a la cámara a la aplicación desde la que ejecutas Python. Utiliza `opencv-python`, no la variante `headless`, porque el programa muestra ventanas.

1. Muestra el tablero inicial completo en la imagen, con blancas abajo y **a8 arriba a la izquierda**. Se usa todo el encuadre del iPhone/webcam: ya no hay que encajarlo en un cuadro verde pequeño. La orientación no se determina automáticamente. Las ventanas se reducen para caber en pantalla; el procesamiento conserva la resolución original.
2. Selecciona **3** para calibrar. Pulsa **C** para detectar automáticamente o **M** para marcar las cuatro esquinas. Si la detección automática falla, se abre la selección manual. También se solicita calibración al intentar analizar sin plantillas.
3. En la selección manual, la imagen queda congelada. Haz clic en las **cuatro esquinas exteriores del área de 64 casillas**, excluyendo márgenes y letras. Revisa que las líneas verdes coincidan con las divisiones del tablero y pulsa **Enter**. **R** reinicia, clic derecho deshace un punto y **Q/Esc** cancela. Mantén visibles las cuatro esquinas; el software no puede recuperar partes fuera del encuadre.
4. Selecciona **1** para seguir una partida desde la posición inicial o **2** para analizar una sola foto. El modo en vivo reúne cámara, tablero, estado e historial en **una ventana con botones**. Pulsa **Marcar tablero** para elegir las esquinas o **Buscar auto** para intentar localizarlas. Ambos modos fijan el encuadre: **no muevas el iPhone ni el tablero después**; si los mueves, vuelve a marcar. Una vez que indique **Partida lista**, haz una jugada, retira la mano y espera su confirmación antes de hacer la siguiente.
5. Recalibra si cambias el diseño de las piezas, la orientación o la iluminación. Cancelar una recalibración conserva las plantillas anteriores.

En vivo puedes pulsar los botones o sus teclas: **M** marca el tablero, **A** busca automáticamente, **P** pausa/continúa el registro (el video sigue), **N** borra el historial para una nueva partida, **C** imprime la posición y **Q/Esc** vuelve al menú. Se aceptan mayúsculas y minúsculas. Nueva partida requiere volver a colocar las piezas en posición inicial; no recalibra las plantillas. Volver al menú conserva la partida y la calibración en memoria; al entrar otra vez en vivo vuelve a marcar el encuadre. Nueva partida, recalibrar o cerrar el programa reinicia el historial. No se guarda en disco. En una captura analizada también puedes usar Enter o espacio para volver.

El registro exige una única jugada legal compatible con la imagen, observada al menos tres veces durante 0.6 segundos. Lleva turnos e historial, y contempla capturas, enroque, promoción y captura al paso mediante [python-chess](https://python-chess.readthedocs.io/en/latest/core.html). Tolera hasta dos piezas `?` en casillas ocupadas sin cambios, pero no inventa la identidad de la pieza movida. Levantar una pieza, pasar una mano o perder reconocimiento normalmente deja la jugada pendiente. No hagas dos jugadas sin esperar confirmación: no reconstruye movimientos omitidos. Si no confirma, revisa las etiquetas, devuelve la posición al último estado confirmado y repite la jugada. Pausar conserva ese estado, pero no registra lo ocurrido durante la pausa.

El video y los controles se actualizan mientras un hilo aparte analiza la imagen; hay como máximo un análisis pendiente, para evitar una cola de fotogramas atrasados. Se intenta analizar hasta 10 veces por segundo; la velocidad real depende del equipo y de la cámara. La detección automática se usa para localizar y fijar las esquinas, no para seguir una cámara en movimiento. La selección manual sigue siendo la alternativa cuando no encuentra el tablero. Las piezas desconocidas se muestran como `?`, sin adjudicarles arbitrariamente una identidad. La correlación 0.65 no representa una probabilidad de acierto.

En calibración, el umbral de casilla ocupada se estima con la mediana de densidad de las 32 casillas iniciales con piezas y las 32 vacías. Esto tolera algunas casillas vacías con etiquetas o textura y también aprende si las piezas impresas producen más o menos bordes que el fondo. Si la diferencia entre las medianas no alcanza aproximadamente 8 píxeles de borde por núcleo, la cámara no da una señal fiable: llena el encuadre con el tablero, enfoca, evita reflejos y verifica la posición inicial completa.

El reconocimiento conserva el enfoque por plantillas: funciona con el mismo diseño y una vista semejante a la calibración. Está pensado principalmente para tableros impresos o mostrados en pantalla. Piezas físicas altas, sombras fuertes, manos, oclusión, desenfoque, reflejos o perspectiva extrema pueden impedir la detección. No deduce automáticamente la orientación. La legalidad y la estabilidad reducen errores visuales, pero no garantizan que una lectura falsa nunca coincida con una jugada legal. Las pruebas automatizadas usan imágenes sintéticas y controles simulados; falta validar la fluidez y precisión del nuevo panel con el iPhone real.

Pruebas sin abrir cámara, desde esta carpeta:

```sh
./.venv/bin/python -m unittest discover -s . -p 'test_*.py' -v
```

Los recortes espaciales se centralizan en `recorte_seguro`. Los comentarios documentan los cambios numéricos y sus compromisos; no hay un umbral universalmente superior para todas las cámaras. La perspectiva se corrige mediante las cuatro esquinas, siguiendo la [transformación de perspectiva de OpenCV](https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html). Las plantillas se buscan en una ventana mayor para tolerar traslación, de acuerdo con el [funcionamiento de matchTemplate](https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html).
