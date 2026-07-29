# Clasificación de imágenes con un modelo preentrenado

Aplicación en Streamlit que clasifica imágenes con **MobileNetV2** o **ResNet50**
preentrenados sobre ImageNet (Keras / TensorFlow) y muestra el Top-1 y el Top-5 de
cada predicción con su porcentaje de confianza.

## Contenido

| Archivo | Qué es |
|---|---|
| `app.py` | Aplicación Streamlit. Sube imágenes, devuelve el Top-5, permite registrar el veredicto de cada Top-1 y exportar todo a CSV. |
| `reproducir_resultados.py` | Genera las mismas tablas desde la terminal, promediando cinco inferencias por imagen. Es lo que produjo los números del informe. |
| `imagenes/` | Las tres imágenes evaluadas. |
| `resultados_mobilenetv2.csv`, `resultados_resnet50.csv` | Salida de los dos modelos sobre las tres imágenes. |
| `Informe_Clasificacion_Imagenes_MobileNetV2.docx` | Informe del análisis. |
| `requirements.txt` | Versiones exactas usadas. |

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py            # interfaz web
python reproducir_resultados.py # mismas tablas desde la terminal
```

La primera ejecución descarga los pesos de ImageNet (14,5 MB para MobileNetV2 y
103 MB para ResNet50) y los guarda en `~/.keras/models`, así que hace falta
conexión a internet una sola vez.

## Resultados obtenidos (MobileNetV2)

| Imagen | Top-1 | Confianza | Acumulado Top-5 | Veredicto |
|---|---|---|---|---|
| Gato doméstico | Egyptian cat | 68,99 % | 93,07 % | Parcialmente correcto |
| Taza de café | espresso | 93,74 % | 95,81 % | Correcto |
| Retrato de una persona | jersey | 9,02 % | 26,72 % | Incorrecto |

El tercer caso falla porque ImageNet-1k no tiene una clase para "persona": de las
1000 clases, ninguna se llama `person` ni `human`. Como la salida es un softmax
sobre esas 1000 clases, el modelo está obligado a repartir toda la probabilidad
entre lo que sí conoce y no puede responder "no sé". El detalle está desarrollado
en el informe.

## Notas sobre las imágenes

Las tres son de licencia libre y vienen incluidas en `scikit-image`:

- Gato: fotografía CC0 de Stefan van der Walt.
- Café: fotografía CC0 de Rachel Michetti, cortesía de Pikolo Espresso Bar.
- Retrato: fotografía de la NASA (astronauta Eileen Collins), dominio público.
