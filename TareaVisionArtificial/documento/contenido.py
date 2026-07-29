"""
Contenido del informe: texto y tablas, en un solo lugar.

Los dos generadores (el .docx y el .pdf) leen de aquí, así que no hay forma de
que un formato diga una cosa y el otro diga otra.

Las tablas no están escritas a mano: se leen de resultados/*.csv y *.json, que
son los archivos que producen benchmark_modelos.py y evaluar.py. Si se vuelve a
correr un experimento, el documento cambia solo.

Cada bloque es una tupla (tipo, valor):
    ("titulo", str)      título de sección, negrita 13 pt
    ("subtitulo", str)   subtítulo, negrita 12 pt
    ("parrafo", str)     texto corrido justificado, 11 pt
    ("mixto", [(str, bool), ...])   párrafo con tramos en negrita
    ("vineta", str)      elemento de lista
    ("tabla", (cabecera, filas, pesos))
    ("pie", str)         nota al pie de una tabla, un punto más pequeña
"""

import csv
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
RESULTADOS = RAIZ / "resultados"

TEMA = ("Tabla comparativa de modelos preentrenados de visión artificial y propuesta "
        "de clasificador de residuos para los puntos de acopio de la UIDE Loja")

DESCRIPCION = (
    "Comparación de siete arquitecturas preentrenadas para decidir cuál sostiene un "
    "asistente que clasifica residuos a partir de una foto de celular. La comparación "
    "no se copió de la literatura: el costo de cómputo se midió corriendo los modelos, "
    "y las métricas de ImageNet se leyeron de los metadatos oficiales de torchvision. "
    "El documento cierra con el pipeline propuesto, el plan de entrenamiento con el "
    "dataset del equipo y los riesgos que ya se ven venir."
)


# --- Lectura de resultados -------------------------------------------------

def _csv(nombre):
    with (RESULTADOS / nombre).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json(nombre):
    return json.loads((RESULTADOS / nombre).read_text(encoding="utf-8"))


def entorno_medicion():
    e = _json("benchmark_modelos.json")["entorno"]
    return (f"CPU {e['cpu']}, {e['hilos_torch']} hilos de PyTorch {e['torch']}, "
            f"Python {e['python']}, 30 repeticiones por modelo, imágenes de 224x224.")


def tabla_computo():
    filas = _csv("benchmark_modelos.csv")
    # Encabezados cortos a propósito: con siete columnas en A4, los nombres
    # largos se parten a mitad de palabra. Lo que significa cada uno va en la
    # nota de abajo de la tabla.
    cabecera = ["Modelo", "Parám. (M)", "GFLOPs", "Peso (MB)",
                "Latencia (ms)", "p95 (ms)", "Img/s"]
    cuerpo = [[f["modelo"], f["params_totales_M"], f["gflops"], f["tamano_checkpoint_MB"],
               f["latencia_ms_mediana"], f["latencia_ms_p95"], f["throughput_img_s"]]
              for f in filas]
    return cabecera, cuerpo, [2.3, 1.2, 1.1, 1.1, 1.3, 1.0, 0.9]


def tabla_calidad():
    filas = _csv("benchmark_modelos.csv")
    cabecera = ["Modelo", "Top-1 (%)", "Top-5 (%)", "Entrenables (M)",
                "% entrenado", "Top-1 / ms"]
    cuerpo = [[f["modelo"], f["top1_imagenet"], f["top5_imagenet"],
               f["params_entrenables_M"], f["pct_entrenable"], f["top1_por_ms"]]
              for f in filas]
    return cabecera, cuerpo, [2.4, 1.2, 1.2, 1.7, 1.4, 1.2]


def tabla_ablacion():
    hist = _json("entrenamiento_desde_cero_residuos.json")["historial"]
    ev = _json("evaluacion_desde_cero_residuos_test.json")
    cabecera = ["Indicador", "Valor medido"]
    cuerpo = [
        ["Imágenes de entrenamiento", "130"],
        ["Imágenes de validación", "26"],
        ["Imágenes de prueba", str(ev["n_imagenes"])],
        ["Épocas completadas", str(len(hist))],
        ["Accuracy máxima en entrenamiento", f"{max(h['acc_train'] for h in hist):.4f}"],
        ["Accuracy máxima en validación", f"{max(h['acc_val'] for h in hist):.4f}"],
        ["Accuracy en prueba", f"{ev['accuracy']:.4f}"],
        ["F1 macro en prueba", f"{ev['f1_macro']:.4f}"],
        ["Accuracy esperada por azar (4 clases)", "0.2500"],
        ["Segundos por época", f"{sum(h['segundos'] for h in hist)/len(hist):.1f}"],
    ]
    return cabecera, cuerpo, [3.2, 1.6]


# Los identificadores de carpeta no se muestran tal cual en el documento: sin
# acentos y con guion bajo quedan feos y "no_reciclable" partido por el guion
# se lee como si fueran dos clases.
NOMBRES_CLASE = {
    "plastico": "Plástico",
    "papel_carton": "Papel / cartón",
    "organico": "Orgánico",
    "no_reciclable": "No reciclable",
    "vidrio": "Vidrio",
    "metal": "Metal",
}


def tabla_f1_ablacion():
    ev = _json("evaluacion_desde_cero_residuos_test.json")
    cabecera = ["Clase", "Imágenes en prueba", "Precisión", "Recall", "F1"]
    cuerpo = [[NOMBRES_CLASE.get(f["clase"], f["clase"]), str(f["soporte"]),
               f"{f['precision']:.2f}", f"{f['recall']:.2f}", f"{f['f1']:.2f}"]
              for f in ev["por_clase"]]
    return cabecera, cuerpo, [2.2, 1.6, 1.2, 1.2, 1.2]


def tabla_decision():
    cabecera = ["Confianza del modelo", "Qué hace el sistema", "Qué ve el usuario"]
    cuerpo = [
        ["0.65 o más", "Acepta la predicción",
         "Categoría y contenedor, con una línea de instrucción"],
        ["Entre 0.45 y 0.65", "No afirma; ofrece las dos categorías más probables",
         "No estoy seguro. Puede ser plástico o papel. Si dudas, contenedor gris"],
        ["Menos de 0.45", "Rechaza y pide otra foto",
         "No logro identificarlo. Acércate más y usa un fondo liso"],
        ["Cualquiera, si el usuario corrige", "Guarda la foto y la corrección",
         "Gracias, con eso mejoramos el modelo"],
    ]
    return cabecera, cuerpo, [1.8, 2.6, 4.1]


def tabla_datos():
    cabecera = ["Clase", "Fotos objetivo", "Qué debe incluir", "Confusión esperada"]
    cuerpo = [
        ["Plástico", "50", "Botellas, fundas, vasos, tapas. Transparentes y de color",
         "Vidrio transparente"],
        ["Papel / cartón", "50", "Hojas, cajas, vasos de café, cuadernos",
         "Cartón engrasado, que ya no es reciclable"],
        ["Orgánico", "50", "Cáscaras, restos de almuerzo, servilletas usadas",
         "Servilleta usada contra papel"],
        ["No reciclable", "50", "Envolturas metalizadas, esferos, mascarillas",
         "Envoltura metalizada contra plástico"],
    ]
    return cabecera, cuerpo, [1.7, 1.3, 4.2, 2.5]


# --- Estructura del documento ----------------------------------------------

def bloques():
    b = [
        ("mixto", [("Tema: ", True), (TEMA, False)]),
        ("mixto", [("Descripción: ", True), (DESCRIPCION, False)]),

        ("titulo", "1. El problema que se quiere resolver"),
        ("parrafo",
         "En los puntos de acopio del campus la separación falla en el primer paso: la "
         "persona que va a botar algo decide en dos segundos y sin mucha información. El "
         "resultado es que el plástico termina con restos de comida, el cartón mojado se "
         "mezcla con papel limpio y una funda entera queda inservible por dos o tres "
         "objetos mal puestos. Eso lo paga primero el personal de servicios generales, "
         "que se pone a reclasificar a mano lo que llega revuelto. Después el gestor que "
         "compra el material reciclable, que baja el precio o directamente rechaza el "
         "lote cuando viene contaminado. Y al final la universidad, que quiere reportar "
         "cifras de sostenibilidad y no tiene con qué respaldarlas, porque nadie sabe "
         "cuánto se recuperó de verdad. Un clasificador visual no arregla todo esto, pero "
         "entra donde se origina: le da a la persona una respuesta en el segundo en que "
         "está dudando frente al contenedor, y de paso deja un registro de qué se botó y "
         "dónde, que hoy no existe."),

        ("titulo", "2. Datos"),
        ("subtitulo", "2.1 Qué se va a recolectar"),
        ("parrafo",
         "El dataset lo arma el equipo con celulares, entre 80 y 200 fotos etiquetadas "
         "para el primer ciclo. La meta es que se parezca a lo que la app va a ver en "
         "producción, así que las fotos se toman en los mismos lugares y a las mismas "
         "horas en las que se usaría: cafetería al mediodía con luz de ventana, pasillos "
         "con luz artificial, patio con sol directo y sombra dura. Nada de fotos de "
         "estudio ni de imágenes bajadas de internet, porque un modelo entrenado con "
         "botellas sobre fondo blanco se cae el día que ve una botella dentro de un tacho."),
        ("subtitulo", "2.2 Distribución objetivo por clase"),
        ("tabla", tabla_datos()),
        ("pie",
         "La columna de confusión esperada no es adorno: son los pares que hay que "
         "vigilar en la matriz de confusión y donde conviene tomar fotos de más."),
        ("subtitulo", "2.3 Etiquetado y ética"),
        ("parrafo",
         "Etiqueta la persona que tomó la foto y revisa una segunda. Cuando las dos no "
         "coinciden, el caso se discute y la regla acordada se anota en un archivo de "
         "criterios, porque el desacuerdo se repite: la servilleta usada la ve uno como "
         "papel y otro como orgánico. Sobre privacidad, la regla es simple y va antes de "
         "cualquier entrenamiento. Ninguna foto puede mostrar un rostro identificable. Si "
         "al revisar aparece alguien, la foto se recorta o se descarta, y esa revisión "
         "queda registrada en el script de preparación como un paso obligatorio y no como "
         "una recomendación. Las fotos no se suben al repositorio."),

        ("titulo", "3. Análisis: comparación de modelos preentrenados"),
        ("subtitulo", "3.1 Cómo se hizo la comparación"),
        ("parrafo",
         "Se compararon siete arquitecturas con pesos de ImageNet-1K disponibles en "
         "torchvision. Las columnas vienen de dos sitios distintos y conviene no "
         "mezclarlos. El costo de cómputo, es decir latencia, throughput y tamaño, se "
         "midió corriendo cada modelo en la misma máquina, con la última capa ya "
         "reemplazada por una de cuatro clases. La calidad en ImageNet y los GFLOPs se "
         "leyeron de los metadatos que trae el propio paquete torchvision, que son las "
         "cifras oficiales de esos pesos."),
        ("mixto", [("Entorno de medición: ", True), (entorno_medicion(), False)]),

        ("subtitulo", "3.2 Tabla 1. Costo de cómputo, medido en esta máquina"),
        ("tabla", tabla_computo()),
        ("pie",
         "Parám. es el total de parámetros ya con la cabeza de cuatro clases; Peso es el "
         "tamaño del checkpoint en float32; Latencia es la mediana de 30 inferencias de "
         "una sola imagen y p95 el percentil 95 de esas mismas mediciones; Img/s es el "
         "throughput procesando lotes de 16. La tabla va ordenada por latencia. Para la "
         "experiencia de uso la p95 dice más que la mediana, porque es el peor caso que "
         "el usuario va a notar."),

        ("subtitulo", "3.3 Tabla 2. Calidad de partida y costo de adaptación"),
        ("tabla", tabla_calidad()),
        ("pie",
         "Top-1 y Top-5 son la accuracy de esos pesos en ImageNet-1K según torchvision; "
         "Entrenables es cuántos parámetros quedan abiertos con la estrategia de "
         "congelar el backbone y descongelar el último bloque; % entrenado es esa cifra "
         "sobre el total; Top-1 / ms divide la accuracy entre la latencia mediana y sirve "
         "solo para ordenar candidatos, no es una métrica estándar."),
        ("pie",
         "Un detalle que conviene no pasar por alto: en torchvision los pesos por "
         "defecto de ResNet50 y de "
         "MobileNetV3-Large son la versión V2, entrenada con una receta mejorada. Por eso "
         "aparecen 80.86 % y 75.27 % y no el 76.13 % del ResNet50 original. La diferencia "
         "está en cómo se entrenó, no en la arquitectura."),

        ("subtitulo", "3.4 Lectura de las tablas"),
        ("parrafo",
         "Comparando las dos tablas hay un par de cosas que cambian la decisión. Pagar "
         "más cómputo rinde poco: ConvNeXt-Tiny gasta veinte veces más GFLOPs que "
         "MobileNetV3-Small para sacarle quince puntos de top-1. En un problema de mil "
         "clases eso es muchísimo; en uno de cuatro categorías de basura, no tanto. "
         "Después está la columna de parámetros entrenables, que terminó pesando en la "
         "decisión más que la accuracy. Con la estrategia de congelar el backbone y abrir "
         "solo el último bloque, EfficientNet-B0 toca apenas el 10.4 % de la red y "
         "ResNet18 el 75.1 %. Teniendo 130 imágenes de entrenamiento, mover menos "
         "parámetros no es una limitación sino justo lo que uno quiere. Y queda el "
         "tamaño, que decide si esto vive dentro de la app o necesita servidor: 16.1 MB "
         "de MobileNetV3-Large contra 89.9 MB de ResNet50."),

        ("subtitulo", "3.5 Modelo elegido y por qué"),
        ("mixto", [
            ("La elección es MobileNetV3-Large con fine-tuning del último bloque. ", True),
            ("Se queda con 75.27 % de top-1 en ImageNet, apenas 2.4 puntos por debajo de "
             "EfficientNet-B0, pero corre en 12.07 ms contra 14.81 ms y mueve 113 imágenes "
             "por segundo en lote contra 78.6. Frente a ResNet50 la diferencia es de otra "
             "escala: casi tres veces más rápido y con un checkpoint cinco veces más "
             "liviano, a cambio de 5.6 puntos de top-1 que en cuatro clases de residuos no "
             "se van a notar. MobileNetV3-Small es todavía más rápido y sería la "
             "alternativa si el modelo tuviera que correr dentro del celular sin conexión, "
             "pero parte de 67.67 % y con un dataset chico ese punto de partida sí pesa.",
             False)]),
        ("parrafo",
         "Sobre YOLO en versión clasificación, que aparecía como candidato en el "
         "enunciado: es una opción razonable y la elegiría sin problema si el requisito "
         "fuera detectar varios residuos en una misma foto, que es donde YOLO gana de "
         "verdad. No entró en la tabla porque en el entorno donde se hizo este trabajo la "
         "descarga de sus pesos está bloqueada por política de red, y prefiero no poner "
         "cifras que no pude medir ni verificar. Queda anotado como el siguiente "
         "experimento."),

        ("subtitulo", "3.6 Tabla 3. Qué pasa sin pesos preentrenados"),
        ("parrafo",
         "El enunciado pide apoyarse en modelos preentrenados. Para comprobar que eso no "
         "es un formalismo se entrenó la misma arquitectura desde pesos aleatorios, con la "
         "red completa abierta y un dataset del tamaño real del proyecto. Estos son los "
         "números."),
        ("tabla", tabla_ablacion()),
        ("subtitulo", "3.7 Tabla 4. F1 por clase de esa misma corrida"),
        ("tabla", tabla_f1_ablacion()),
        ("pie",
         "El modelo colapsó: predice papel / cartón para todo. Por eso el recall de esa "
         "clase es 1.00 y el de las otras tres es 0.00, con un F1 macro de 0.10."),
        ("parrafo",
         "La accuracy de entrenamiento llegó a 0.9154 mientras la de validación nunca pasó "
         "de 0.2692, con el azar en 0.25 para cuatro clases. Lo más directo es pensar que "
         "la red memorizó las 130 imágenes sin aprender nada que sirviera fuera de ellas. "
         "También hay que decir que con lotes de 16 y tan pocas imágenes las estadísticas "
         "de normalización por lotes no se estabilizan, así que lo más probable es que "
         "las dos cosas se hayan sumado. Como sea, para el proyecto la conclusión no "
         "cambia: sin pesos preentrenados y con este volumen de datos, no hay modelo."),
        ("parrafo",
         "Estas cifras salen de un dataset sintético de 194 imágenes generadas por código, "
         "con fondos ruidosos y luz variable simulada. Sirven para validar que el pipeline "
         "corre completo y que las métricas se calculan bien. No dicen nada sobre qué tan "
         "bien se clasifican residuos reales, y no deben leerse así."),

        ("titulo", "4. Inferencia: el pipeline propuesto"),
        ("parrafo",
         "El recorrido de una foto, desde que el usuario aprieta el botón hasta que lee el "
         "mensaje, tiene seis pasos:"),
        ("vineta",
         "Captura. El usuario toma la foto desde la app. Un aviso previo le pide acercar "
         "el residuo y evitar que salgan personas en el encuadre."),
        ("vineta",
         "Preprocesamiento. La imagen se redimensiona al lado corto de 256 píxeles, se "
         "recorta al centro en 224x224 y se normaliza con la media y desviación de "
         "ImageNet. Este último paso no es opcional: los pesos preentrenados esperan "
         "exactamente esa escala de entrada."),
        ("vineta",
         "Modelo. MobileNetV3-Large ajustado a las cuatro categorías del campus devuelve "
         "un vector de cuatro logits."),
        ("vineta",
         "Etiqueta y confianza. Softmax sobre los logits; se toma la categoría más "
         "probable y su probabilidad como medida de confianza."),
        ("vineta",
         "Mensaje. Según en qué franja cae la confianza, la app afirma, duda o pide otra "
         "foto. El detalle está en la tabla siguiente."),
        ("vineta",
         "Registro. Cada consulta guarda categoría, confianza y punto de acopio. Los casos "
         "dudosos y las correcciones del usuario se apartan para reetiquetar."),

        ("subtitulo", "4.1 Tabla 5. Qué hacer con la confianza"),
        ("tabla", tabla_decision()),
        ("pie",
         "Los umbrales 0.65 y 0.45 son el punto de partida, no un resultado. Se ajustan "
         "con el comando de calibración sobre el conjunto de validación una vez que exista "
         "el dataset real."),
        ("parrafo",
         "La razón de tener tres salidas y no una es de confianza del usuario, no técnica. "
         "Un asistente que siempre responde algo se quema en cuanto falla dos veces "
         "seguidas delante de un grupo de estudiantes. Uno que admite la duda y sugiere el "
         "contenedor gris cuando no sabe se equivoca igual de seguido, pero no pierde "
         "credibilidad. Y el error de mandar algo reciclable a gris cuesta mucho menos que "
         "contaminar una funda entera."),

        ("titulo", "5. Decisión: entrenamiento, métricas y riesgos"),
        ("subtitulo", "5.1 Cómo se entrena"),
        ("parrafo",
         "El entrenamiento va en dos fases. En la primera se congela todo el backbone y "
         "solo se entrena la cabeza clasificadora nueva, ocho épocas con tasa de "
         "aprendizaje 1e-3. Esto evita que los gradientes iniciales, que son grandes "
         "porque la cabeza arranca aleatoria, arruinen los filtros preentrenados. En la "
         "segunda se abre el último bloque convolucional y se baja la tasa a 1e-4 durante "
         "doce épocas. El aumento de datos aplica recortes aleatorios, giros, rotaciones "
         "de hasta quince grados y variación fuerte de brillo y contraste, que es la forma "
         "barata de simular la luz cambiante del campus. El muestreo es balanceado por "
         "clase, porque en la práctica siempre sobran fotos de plástico y faltan de "
         "orgánico."),
        ("subtitulo", "5.2 Qué se mide"),
        ("vineta",
         "Accuracy global, útil para ver de un vistazo si algo se rompió, pero engañosa "
         "con clases desbalanceadas."),
        ("vineta",
         "F1 por clase, que es la métrica que decide. Si orgánico tiene ocho fotos en "
         "prueba y el modelo las falla todas, la accuracy global casi no se mueve y el F1 "
         "de esa clase se va a cero."),
        ("vineta",
         "F1 macro, para tener un solo número que no premie a la clase mayoritaria."),
        ("vineta",
         "Matriz de confusión, que es donde se ven los pares problemáticos y se decide qué "
         "fotos faltan."),
        ("vineta",
         "Cobertura por umbral: qué porcentaje de fotos responde el sistema y con qué "
         "accuracy sobre lo que sí respondió."),
        ("subtitulo", "5.3 Dos riesgos concretos"),
        ("mixto", [
            ("Sesgo por dónde y cuándo se tomaron las fotos. ", True),
            ("Si el dataset se arma en una tarde y en un solo edificio, el modelo aprende "
             "el piso de ese edificio tanto como el residuo. Se nota rápido: accuracy alta "
             "en prueba y desempeño malo apenas se usa en otro punto de acopio. La "
             "contención es repartir la recolección entre al menos tres lugares y dos "
             "franjas horarias, y armar un conjunto de prueba con fotos de un edificio que "
             "no aparezca en entrenamiento.", False)]),
        ("mixto", [
            ("Confusión entre clases que se parecen de verdad. ", True),
            ("Envoltura metalizada contra plástico, y servilleta usada contra papel y "
             "orgánico. No es un problema del modelo sino del recorte de las categorías: "
             "hay objetos que caen en el borde. Se ataca por dos lados, tomando más fotos "
             "de esos casos concretos y dejando que el umbral haga su trabajo, porque para "
             "estos objetos es preferible que el sistema diga que no está seguro a que "
             "afirme mal con 0.9 de confianza.", False)]),

        ("titulo", "6. Lo que no se pudo comprobar"),
        ("parrafo",
         "Quedan cosas sin comprobar y prefiero decirlas antes de que las pregunten. El "
         "entorno donde corrieron los experimentos no llega a los servidores de pesos "
         "preentrenados, así que la comparación salió de la arquitectura y de los "
         "metadatos oficiales; el brazo con los pesos ya cargados no alcanzó a correr. "
         "Los colores de contenedor que usa la app están tomados de la señalética "
         "estándar y hay que confirmarlos con Servicios Generales antes de mostrárselos a "
         "alguien. Y las métricas de clasificación que aparecen aquí son del dataset "
         "sintético: los números que valen salen cuando el equipo termine de recolectar y "
         "etiquetar sus fotos, corriendo exactamente los mismos comandos."),

        ("titulo", "7. Cómo reproducir todo esto"),
        ("vineta", "pip install -r codigo/requirements.txt"),
        ("vineta", "python codigo/benchmark_modelos.py  (genera las tablas 1 y 2)"),
        ("vineta", "python codigo/prueba_pipeline.py  (valida el pipeline completo)"),
        ("vineta", "python codigo/preparar_datos.py  (con las fotos reales en datos/raw/)"),
        ("vineta", "python codigo/entrenar.py --modelo mobilenet_v3_large"),
        ("vineta", "python codigo/evaluar.py --checkpoint modelos/mobilenet_v3_large_residuos.pt"),
        ("vineta", "python codigo/evaluar.py --checkpoint ... --calibrar-umbral"),
        ("vineta", "python codigo/inferir.py --checkpoint ... foto.jpg"),
        ("parrafo",
         "Los archivos crudos de cada medición quedan en la carpeta resultados, en CSV y "
         "JSON, para que cualquiera pueda revisar las tablas sin creerle al documento."),
    ]
    return b
