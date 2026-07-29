# Verificación de datos del informe

Revisión hecha antes de redactar, sobre las afirmaciones factuales que aparecen
en el documento. El entorno de trabajo no tuvo acceso a internet salvo al índice
de paquetes de Python, así que la verificación se apoya en dos fuentes: los
metadatos que el propio paquete `torchvision` trae embebidos y las mediciones
ejecutadas en la máquina. Las afirmaciones que dependían de fuentes externas se
marcaron como no verificables y se sacaron del informe o se etiquetaron como tales.

## 1. Resumen general

El texto quedó limpio después de corregir dos puntos que sí habrían sido errores:
la accuracy que se atribuye a ResNet50 y a MobileNetV3-Large, y la mención inicial
a YOLOv8-cls con cifras concretas. Ambos están resueltos en la versión final.

## 2. Tabla de verificación

| Afirmación | Clasificación | Evidencia o motivo | Corrección aplicada |
| --- | --- | --- | --- |
| ImageNet-1K tiene 1000 clases | Correcta | `ResNet50_Weights.DEFAULT.meta["categories"]` devuelve 1000 entradas | — |
| ResNet50 alcanza 80.86 % top-1 | Mayormente correcta | Cierto solo para los pesos `IMAGENET1K_V2`. Los `IMAGENET1K_V1`, que son los del paper de 2015, dan 76.13 % | Se aclara en el informe que la cifra corresponde a los pesos V2 y que la diferencia viene de la receta de entrenamiento, no de la arquitectura |
| MobileNetV3-Large alcanza 75.27 % top-1 | Mayormente correcta | También son pesos `IMAGENET1K_V2` en torchvision | Misma aclaración |
| EfficientNet-B0 alcanza 77.69 % top-1 | Correcta | Metadatos de `EfficientNet_B0_Weights.IMAGENET1K_V1` | — |
| ConvNeXt-Tiny alcanza 82.52 % top-1 | Correcta | Metadatos de `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | — |
| MobileNetV3-Small alcanza 67.67 % top-1 | Correcta | Metadatos de `MobileNet_V3_Small_Weights.IMAGENET1K_V1` | — |
| ShuffleNetV2 x1.0 alcanza 69.36 % top-1 | Correcta | Metadatos de `ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1` | — |
| ResNet18 alcanza 69.76 % top-1 | Correcta | Metadatos de `ResNet18_Weights.IMAGENET1K_V1` | — |
| "YOLOv8n-cls obtiene 69.0 % top-1 y pesa 2.7 M de parámetros" | Dudosa / No verificable | Cifra recordada, no comprobable: la descarga de los pesos y de la documentación de Ultralytics está bloqueada en este entorno | Se eliminaron las cifras. YOLOv8-cls se menciona como alternativa razonable, indicando que no se midió aquí y por qué |
| Las latencias de la tabla comparativa | Correcta | Medidas con `benchmark_modelos.py` en esta máquina: CPU x86-64, 4 hilos de PyTorch, 30 repeticiones por modelo | Se indica el entorno junto a la tabla, porque una latencia sin máquina asociada no significa nada |
| "El modelo entrenado desde cero se queda en nivel de azar" | Correcta | Medido: accuracy de validación 0.2308–0.2692 durante las 40 épocas, con 4 clases el azar está en 0.25 | — |
| "El modelo desde cero memoriza el set de entrenamiento" | Mayormente correcta | La accuracy de entrenamiento llegó a 0.9154 mientras la de validación no se movió. Eso es consistente con memorización, pero con BatchNorm y lotes de 16 también puede influir la inestabilidad de las estadísticas acumuladas | Se describe lo medido y se mencionan las dos causas posibles en lugar de afirmar una sola |
| "Las métricas del dataset sintético indican el desempeño esperado en residuos reales" | Incorrecta | Las imágenes son manchas de color generadas por código, no fotos de residuos | Se eliminó. El informe dice explícitamente que esas métricas solo validan que el pipeline corre |
| GFLOPs por modelo | Correcta | Campo `_ops` de los metadatos de cada conjunto de pesos, calculado a 224×224 | — |
| Tamaño de checkpoint en MB | Correcta | Calculado sumando parámetros y buffers en float32, y contrastado con el campo `_file_size` de torchvision | — |
| "Transfer learning permite trabajar con 80–200 fotos" | Mayormente correcta | Es la práctica habitual y la ablación de este trabajo apunta en esa dirección, pero no se pudo ejecutar el brazo con pesos preentrenados por el bloqueo de red | Se formula como expectativa a comprobar, con el comando exacto para comprobarla |
| Colores de contenedores del campus | Dudosa / No verificable | No hay fuente sobre la señalética real de la UIDE Loja | Se marca en el informe como un dato a confirmar con Servicios Generales antes de mostrarlo en la app |

## 3. Errores o riesgos principales

1. Atribuir a ResNet50 y MobileNetV3-Large una accuracy que corresponde a los pesos V2 sin decirlo. Es el error más fácil de cometer y el más fácil de detectar por un lector con experiencia.
2. Dar cifras de YOLOv8-cls de memoria. Sin fuente comprobable no entran al informe.
3. Presentar las métricas del dataset sintético como si dijeran algo sobre residuos reales.
4. Publicar los colores de contenedores sin confirmarlos con el campus.

## 4. Recomendación final

Publicar con cambios menores. Las cuatro correcciones están aplicadas en el
documento final. Queda pendiente confirmar la señalética real del campus y
volver a correr la comparación en un entorno con acceso a los pesos preentrenados.
