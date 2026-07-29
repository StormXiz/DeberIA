# Recicla bien, clasifica con IA — UIDE Loja

Tarea individual: tabla comparativa de modelos preentrenados de visión artificial y
propuesta de clasificador de residuos para los puntos de acopio del campus.

## Qué hay aquí

```
TareaVisionArtificial/
├── documento/
│   ├── Informe_ModelosPreentrenados_VisionArtificial.pdf   <- entregable principal
│   ├── Informe_ModelosPreentrenados_VisionArtificial.docx  <- el mismo, editable
│   ├── contenido.py          texto y tablas del informe (fuente única)
│   ├── generar_documento.py  arma el .docx sobre la plantilla del docente
│   ├── generar_pdf.py        arma el .pdf con la misma información
│   └── plantilla.docx        formato original de la asignatura
├── codigo/
│   ├── config.py             clases, rutas, hiperparámetros, umbrales
│   ├── utils.py              transforms, catálogo de modelos, métricas auxiliares
│   ├── benchmark_modelos.py  compara los 7 candidatos -> tablas 1 y 2
│   ├── preparar_datos.py     revisa las fotos y hace el split estratificado
│   ├── entrenar.py           transfer learning en dos fases
│   ├── evaluar.py            accuracy, F1 por clase, matriz de confusión, umbrales
│   ├── inferir.py            clasifica una foto y devuelve el mensaje al usuario
│   ├── prueba_pipeline.py    corre todo de punta a punta con datos sintéticos
│   └── requirements.txt
├── resultados/               salidas crudas en CSV y JSON de cada corrida
├── datos/                    aquí van las fotos (no se suben al repositorio)
└── modelos/                  checkpoints entrenados (tampoco se suben)
```

## Instalación

```bash
pip install -r codigo/requirements.txt
```

Con GPU NVIDIA, instala primero torch desde https://pytorch.org/get-started/locally/
y después el requirements.

## Lo que ya está hecho

- Comparación de siete arquitecturas preentrenadas, con latencia, throughput,
  tamaño y parámetros medidos en máquina, y accuracy de ImageNet leída de los
  metadatos oficiales de torchvision.
- Ablación entrenando desde pesos aleatorios, que muestra por qué el proyecto
  necesita transfer learning y no puede partir de cero.
- Pipeline completo funcionando de punta a punta sobre un dataset sintético.
- Informe en PDF y en Word, con el formato de la asignatura.
- Verificación de las afirmaciones del informe en `resultados/verificacion_datos.md`.

## Lo que falta hacer (esto es tuyo)

1. **Tomar las fotos.** Entre 80 y 200, repartidas en al menos tres puntos del
   campus y dos horarios distintos. Guárdalas en `datos/raw/<clase>/`, usando
   exactamente estos nombres de carpeta: `plastico`, `papel_carton`, `organico`,
   `no_reciclable`.

2. **Revisar que no haya rostros.** Antes de nada. Recorta o descarta las fotos
   donde salga alguien identificable.

3. **Pasar la revisión automática:**
   ```bash
   python codigo/preparar_datos.py --revisar
   ```
   Te va a avisar de duplicados, fotos muy pequeñas, archivos rotos y desbalance
   entre clases. Corrige lo que reporte y después corre el mismo comando sin
   `--revisar` para generar el split.

4. **Entrenar con los pesos preentrenados de verdad.** En una máquina con acceso
   a internet, para que torchvision pueda descargarlos:
   ```bash
   python codigo/entrenar.py --modelo mobilenet_v3_large
   ```

5. **Evaluar y calibrar el umbral:**
   ```bash
   python codigo/evaluar.py --checkpoint modelos/mobilenet_v3_large_residuos.pt
   python codigo/evaluar.py --checkpoint modelos/mobilenet_v3_large_residuos.pt --calibrar-umbral
   ```
   Con la tabla de cobertura que sale del segundo comando, ajusta
   `UMBRAL_CONFIANZA` y `UMBRAL_DUDA_ALTA` en `codigo/config.py`.

6. **Volver a generar el informe** para que las tablas tomen tus números reales:
   ```bash
   python documento/generar_documento.py
   python documento/generar_pdf.py
   ```
   No hay que editar el texto a mano: las tablas se leen de `resultados/`.

7. **Confirmar los colores de contenedor** del campus con Servicios Generales y
   actualizarlos en `MENSAJES` dentro de `codigo/config.py`.

8. **Revisar el membrete.** El nombre y la carrera vienen de la plantilla del
   docente. Si algo no corresponde, cámbialo en `MEMBRETE` dentro de
   `documento/generar_pdf.py` y en `word/header1.xml` de `plantilla.docx`.

## Sobre los números del informe actual

Las tablas 1 y 2 son mediciones reales y no cambian con tus fotos: dependen de la
arquitectura y de la máquina donde se corra el benchmark.

Las tablas 3 y 4 salen de un dataset sintético generado por código. Sirven para
demostrar que el pipeline funciona y para la ablación sin pesos preentrenados. No
son resultados sobre residuos reales, y el informe lo dice de forma explícita. Se
reemplazan solas cuando entrenes con tus fotos.

## Notas del entorno donde se preparó esto

El contenedor donde se ejecutaron los experimentos solo tiene salida a PyPI. Los
servidores de pesos preentrenados (`download.pytorch.org`, Hugging Face) y GitHub
están bloqueados por política de red, así que:

- el benchmark corrió con `--sin-pesos`, lo que no afecta a las mediciones de
  latencia, parámetros ni tamaño, porque son propiedades de la arquitectura;
- la accuracy de ImageNet se leyó de los metadatos que trae el paquete torchvision;
- YOLOv8-cls quedó fuera de la comparación por no poder descargar sus pesos;
- el PDF se compone con ReportLab en vez de convertir el .docx, porque la
  instalación de LibreOffice de este contenedor no incluye el módulo Writer.

En tu máquina, con internet, nada de esto aplica: corre los comandos tal cual.
