"""
Configuración central del proyecto "Recicla bien, clasifica con IA" (UIDE Loja).

Todo lo que se toca con frecuencia vive aquí: clases, rutas, hiperparámetros y
el umbral de confianza que decide si el sistema responde o pide otra foto.
"""

from pathlib import Path

# --- Rutas -----------------------------------------------------------------

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "datos"
DIR_RAW = DIR_DATOS / "raw"                # fotos tal como salen del celular
DIR_PROCESADO = DIR_DATOS / "procesado"    # train/val/test ya separados
DIR_RESULTADOS = RAIZ / "resultados"
DIR_MODELOS = RAIZ / "modelos"

# --- Clases ----------------------------------------------------------------
# Las 4 obligatorias del MVP. Vidrio y metal se dejan comentadas: solo se
# activan si el equipo consigue al menos 50 fotos propias de cada una, porque
# con menos el modelo las confunde con plástico transparente.

CLASES = [
    "plastico",
    "papel_carton",
    "organico",
    "no_reciclable",
    # "vidrio",
    # "metal",
]

# Mensaje que ve el usuario en la app. Los colores siguen la señalética del
# campus; si en tu punto de acopio son otros, cámbialos aquí y en ningún otro lado.
MENSAJES = {
    "plastico": "Va al contenedor azul. Vacíalo y aplástalo antes de botarlo.",
    "papel_carton": "Va al contenedor azul de papel. Si está mojado o engrasado, ya no sirve.",
    "organico": "Va al contenedor verde. Restos de comida, cáscaras y servilletas usadas.",
    "no_reciclable": "Va al contenedor gris. No mezclarlo con reciclables.",
    "vidrio": "Va al contenedor blanco. Cuidado si está roto.",
    "metal": "Va al contenedor amarillo. Latas enjuagadas y aplastadas.",
}

# --- Entrenamiento ---------------------------------------------------------

TAM_IMAGEN = 224          # entrada estándar de las redes preentrenadas usadas
BATCH = 16                # con 80-200 fotos, batches grandes no aportan
EPOCAS_CABEZA = 8         # fase 1: backbone congelado
EPOCAS_FINETUNE = 12      # fase 2: se descongela el último bloque
LR_CABEZA = 1e-3
LR_FINETUNE = 1e-4
SEMILLA = 42

# Proporciones del split. Con dataset pequeño conviene un test decente.
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}

# --- Inferencia ------------------------------------------------------------
# Debajo de este valor el sistema NO afirma una categoría: pide otra foto o
# muestra las dos opciones más probables. Se calibra con el set de validación
# (ver evaluar.py --calibrar-umbral), no se elige a dedo.

UMBRAL_CONFIANZA = 0.65
UMBRAL_DUDA_ALTA = 0.45   # por debajo de esto ni siquiera se sugieren opciones

MODELO_POR_DEFECTO = "mobilenet_v3_large"
