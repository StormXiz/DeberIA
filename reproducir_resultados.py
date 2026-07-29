"""
Reproduce fuera de la interfaz los números que aparecen en el informe.

Recorre las imágenes de la carpeta imagenes/, las clasifica con MobileNetV2 y con
ResNet50, y escribe un CSV por modelo con el mismo formato que exporta app.py.
Sirve para verificar los resultados sin tener que levantar Streamlit y para dejar
constancia de cómo se obtuvieron las tablas del informe.

Uso:
    python reproducir_resultados.py

Autor: Angel Paladines
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from app import MODELOS, clasificar

CARPETA_IMAGENES = Path("imagenes")
REPETICIONES = 5  # inferencias por imagen para promediar la latencia


def medir_latencia(imagen: Image.Image, modelo, configuracion, repeticiones: int) -> float:
    """Promedia la latencia descartando la primera inferencia.

    La primera llamada a predict incluye la construcción del grafo de ejecución y
    tarda un orden de magnitud más que las siguientes. Medir una sola pasada
    da un número que habla del arranque, no del modelo.
    """
    clasificar(imagen, modelo, configuracion, k=5)  # calentamiento, se descarta
    tiempos = [clasificar(imagen, modelo, configuracion, k=5)[1] for _ in range(repeticiones)]
    return float(np.mean(tiempos))


def main() -> None:
    rutas = sorted(CARPETA_IMAGENES.glob("*.jpg"))
    if not rutas:
        raise SystemExit(f"No hay imágenes .jpg en {CARPETA_IMAGENES.resolve()}")

    for nombre_modelo, configuracion in MODELOS.items():
        print(f"\n{'=' * 60}\n{nombre_modelo}\n{'=' * 60}")
        modelo = configuracion.constructor(weights="imagenet")
        filas = []

        for ruta in rutas:
            imagen = Image.open(ruta)
            tabla, _ = clasificar(imagen, modelo, configuracion, k=5)
            latencia = medir_latencia(imagen, modelo, configuracion, REPETICIONES)

            print(f"\n{ruta.name}  ({latencia:.0f} ms de media en {REPETICIONES} inferencias)")
            print(tabla.to_string(index=False))
            print(f"Acumulado Top-5: {tabla['Confianza (%)'].sum():.2f} %")

            for fila in tabla.to_dict("records"):
                filas.append({"Imagen": ruta.name, "Modelo": nombre_modelo,
                              "Latencia (ms)": round(latencia, 1), **fila})

        salida = Path(f"resultados_{nombre_modelo.lower()}.csv")
        pd.DataFrame(filas).to_csv(salida, index=False, encoding="utf-8")
        print(f"\nEscrito: {salida}")


if __name__ == "__main__":
    main()
