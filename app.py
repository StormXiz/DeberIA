"""
Clasificación de imágenes con un modelo preentrenado (inferencia directa sobre ImageNet).

Aplicación Streamlit que carga un clasificador ya entrenado sobre ImageNet
(MobileNetV2 o ResNet50, framework Keras/TensorFlow), ejecuta la inferencia
sobre las imágenes que suba el usuario y muestra el Top-1 y el Top-5 de cada
predicción junto con el porcentaje de confianza.

La aplicación también permite registrar el veredicto humano de cada imagen
(correcto / parcialmente correcto / incorrecto) y exportar todo el análisis a
CSV, que es el insumo del informe escrito.

Ejecución:
    streamlit run app.py

Autor: Angel Paladines
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Las clases de aplicaciones de Keras traen tres piezas por modelo:
# la arquitectura con pesos, su función de preprocesado y el decodificador
# que traduce el vector de 1000 logits a etiquetas legibles de ImageNet.
from tensorflow.keras.applications import mobilenet_v2, resnet50


# --------------------------------------------------------------------------
# Configuración de modelos disponibles
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfiguracionModelo:
    """Agrupa todo lo que cambia entre una arquitectura y otra.

    Se usa un dataclass en vez de varios if/else repartidos por el código:
    así, añadir un modelo nuevo es añadir una entrada al diccionario MODELOS.
    """

    nombre: str
    constructor: Callable          # función que instancia la red con pesos de ImageNet
    preprocesar: Callable          # normalización específica de cada arquitectura
    decodificar: Callable          # índices -> (id, etiqueta, probabilidad)
    tamano_entrada: tuple[int, int]
    parametros_millones: float
    descripcion: str


MODELOS: dict[str, ConfiguracionModelo] = {
    "MobileNetV2": ConfiguracionModelo(
        nombre="MobileNetV2",
        constructor=mobilenet_v2.MobileNetV2,
        preprocesar=mobilenet_v2.preprocess_input,     # escala los píxeles al rango [-1, 1]
        decodificar=mobilenet_v2.decode_predictions,
        tamano_entrada=(224, 224),
        parametros_millones=3.5,
        descripcion="Red ligera basada en convoluciones separables en profundidad y bloques "
                    "residuales invertidos. Pensada para dispositivos móviles: pocos "
                    "parámetros y baja latencia.",
    ),
    "ResNet50": ConfiguracionModelo(
        nombre="ResNet50",
        constructor=resnet50.ResNet50,
        preprocesar=resnet50.preprocess_input,         # convierte a BGR y resta la media de ImageNet
        decodificar=resnet50.decode_predictions,
        tamano_entrada=(224, 224),
        parametros_millones=25.6,
        descripcion="Red residual de 50 capas. Más pesada que MobileNetV2, pero con "
                    "mayor exactitud Top-1 en el benchmark de ImageNet.",
    ),
}

VEREDICTOS = ["Correcto", "Parcialmente correcto", "Incorrecto", "Sin evaluar"]


# --------------------------------------------------------------------------
# Carga del modelo
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Descargando y cargando el modelo preentrenado…")
def cargar_modelo(nombre_modelo: str):
    """Instancia la red con los pesos de ImageNet.

    El decorador cache_resource mantiene el modelo vivo entre reruns de
    Streamlit. Sin él, cada interacción del usuario volvería a construir la red
    (varios segundos por clic), porque Streamlit reejecuta el script completo
    ante cualquier cambio de widget.
    """
    configuracion = MODELOS[nombre_modelo]
    return configuracion.constructor(weights="imagenet")


# --------------------------------------------------------------------------
# Preprocesado e inferencia
# --------------------------------------------------------------------------


def preparar_imagen(imagen: Image.Image, tamano: tuple[int, int], preprocesar: Callable) -> np.ndarray:
    """Convierte una imagen PIL en el tensor que espera la red.

    Pasos:
      1. Forzar RGB (descarta el canal alfa de los PNG y evita imágenes en escala de grises).
      2. Redimensionar a la resolución con la que se entrenó la red (224x224).
      3. Añadir la dimensión de lote: (224, 224, 3) -> (1, 224, 224, 3).
      4. Aplicar la normalización propia de la arquitectura.

    Saltarse el paso 4, o usar el preprocesado de otra red, degrada las
    probabilidades aunque el código no lance ningún error.
    """
    imagen_rgb = imagen.convert("RGB").resize(tamano)
    arreglo = np.asarray(imagen_rgb, dtype=np.float32)
    lote = np.expand_dims(arreglo, axis=0)
    return preprocesar(lote)


def clasificar(imagen: Image.Image, modelo, configuracion: ConfiguracionModelo, k: int = 5):
    """Ejecuta la inferencia y devuelve el Top-k como DataFrame más la latencia.

    Returns:
        (DataFrame con columnas Posición / Clase / Confianza (%) / ID ImageNet,
         milisegundos que tardó la llamada a predict)
    """
    lote = preparar_imagen(imagen, configuracion.tamano_entrada, configuracion.preprocesar)

    inicio = time.perf_counter()
    probabilidades = modelo.predict(lote, verbose=0)
    latencia_ms = (time.perf_counter() - inicio) * 1000

    # decode_predictions devuelve una lista por cada imagen del lote;
    # aquí el lote tiene una sola imagen, por eso el índice [0].
    decodificadas = configuracion.decodificar(probabilidades, top=k)[0]

    tabla = pd.DataFrame(
        [
            {
                "Posición": posicion,
                "Clase": etiqueta.replace("_", " "),
                "Confianza (%)": round(float(probabilidad) * 100, 2),
                "ID ImageNet": identificador,
            }
            for posicion, (identificador, etiqueta, probabilidad) in enumerate(decodificadas, start=1)
        ]
    )
    return tabla, latencia_ms


# --------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Clasificación de imágenes con modelo preentrenado",
                       page_icon="🖼️", layout="wide")

    st.title("Clasificación de imágenes con modelo preentrenado")
    st.write(
        "Sube una o varias imágenes y el modelo devuelve el Top-5 de clases de ImageNet "
        "con su porcentaje de confianza. El Top-1 es la primera fila de cada tabla."
    )

    # ---------------- Barra lateral: configuración del experimento -------------
    with st.sidebar:
        st.header("Configuración")
        nombre_modelo = st.selectbox("Modelo preentrenado", list(MODELOS.keys()))
        configuracion = MODELOS[nombre_modelo]
        k = st.slider("Número de predicciones (Top-k)", min_value=3, max_value=10, value=5)

        st.divider()
        st.subheader("Ficha del modelo")
        st.write("**Framework:** Keras / TensorFlow")
        st.write("**Dataset de entrenamiento:** ImageNet (1000 clases)")
        st.write(f"**Entrada:** {configuracion.tamano_entrada[0]}x{configuracion.tamano_entrada[1]} px RGB")
        st.write(f"**Parámetros:** ~{configuracion.parametros_millones} millones")
        st.caption(configuracion.descripcion)

    modelo = cargar_modelo(nombre_modelo)

    archivos = st.file_uploader(
        "Imágenes a clasificar (JPG o PNG)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )

    if not archivos:
        st.info("Carga al menos una imagen para iniciar el análisis. "
                "La actividad pide tres, incluyendo un caso difícil.")
        return

    # session_state guarda las evaluaciones humanas para que no se pierdan
    # cuando Streamlit reejecuta el script al mover cualquier widget.
    if "evaluaciones" not in st.session_state:
        st.session_state.evaluaciones = {}

    resumen: list[dict] = []

    for indice, archivo in enumerate(archivos):
        imagen = Image.open(io.BytesIO(archivo.getvalue()))
        tabla, latencia_ms = clasificar(imagen, modelo, configuracion, k=k)

        st.divider()
        st.subheader(f"Imagen {indice + 1}: {archivo.name}")

        columna_imagen, columna_tabla = st.columns([1, 2])

        with columna_imagen:
            # Miniatura de la imagen evaluada.
            st.image(imagen, width=260, caption=f"{imagen.width}x{imagen.height} px")
            st.metric("Top-1", tabla.loc[0, "Clase"], f"{tabla.loc[0, 'Confianza (%)']} %")
            st.caption(f"Tiempo de inferencia: {latencia_ms:.0f} ms")

        with columna_tabla:
            st.dataframe(tabla, hide_index=True, width="stretch")
            # La suma del Top-5 indica cuánta probabilidad concentra el modelo:
            # un valor bajo significa que la reparte entre muchas clases (duda).
            suma_top5 = tabla["Confianza (%)"].sum()
            st.caption(f"Probabilidad acumulada en el Top-{k}: {suma_top5:.2f} %")

            veredicto = st.radio(
                "Veredicto sobre el Top-1",
                VEREDICTOS,
                index=VEREDICTOS.index(st.session_state.evaluaciones.get(archivo.name, {}).get("veredicto", "Sin evaluar")),
                horizontal=True,
                key=f"veredicto_{archivo.name}",
            )
            justificacion = st.text_area(
                "Justificación (2-3 líneas)",
                value=st.session_state.evaluaciones.get(archivo.name, {}).get("justificacion", ""),
                key=f"justificacion_{archivo.name}",
                height=90,
            )

        st.session_state.evaluaciones[archivo.name] = {
            "veredicto": veredicto,
            "justificacion": justificacion,
        }

        for fila in tabla.to_dict("records"):
            resumen.append(
                {
                    "Imagen": archivo.name,
                    "Modelo": nombre_modelo,
                    "Latencia (ms)": round(latencia_ms, 1),
                    "Veredicto Top-1": veredicto,
                    "Justificación": justificacion,
                    **fila,
                }
            )

    # ---------------- Resumen exportable ----------------
    st.divider()
    st.subheader("Resumen del experimento")

    marco_resumen = pd.DataFrame(resumen)
    solo_top1 = marco_resumen[marco_resumen["Posición"] == 1][
        ["Imagen", "Clase", "Confianza (%)", "Veredicto Top-1", "Latencia (ms)"]
    ]
    st.dataframe(solo_top1, hide_index=True, width="stretch")

    aciertos = int((solo_top1["Veredicto Top-1"] == "Correcto").sum())
    total = len(solo_top1)
    st.write(f"Top-1 marcados como correctos: **{aciertos} de {total}**")

    st.download_button(
        "Descargar resultados en CSV",
        data=marco_resumen.to_csv(index=False).encode("utf-8"),
        file_name="resultados_clasificacion.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
