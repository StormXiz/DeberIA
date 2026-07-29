"""
Genera la tabla comparativa de modelos preentrenados con mediciones reales.

Qué mide en tu máquina (números medidos, no copiados):
  - parámetros totales y entrenables tras cambiar la cabeza a 4 clases
  - tamaño del checkpoint en MB
  - latencia por imagen en CPU (mediana y p95) y throughput en lote

Qué lee de los metadatos oficiales de torchvision (números publicados, no medidos):
  - accuracy top-1 y top-5 en ImageNet-1K
  - GFLOPs por imagen a 224x224

La distinción importa: la latencia depende de tu CPU, la accuracy de ImageNet no.
En el informe las dos cosas van en columnas separadas y con su fuente.

Uso:
    python benchmark_modelos.py                      # todos los candidatos
    python benchmark_modelos.py --modelos resnet50 mobilenet_v3_large
    python benchmark_modelos.py --sin-pesos          # sin descargar nada
    python benchmark_modelos.py --repeticiones 50
"""

import argparse
import csv
import platform
import statistics
import time
from datetime import datetime

import torch

import config
import utils

CANDIDATOS = [
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "shufflenet_v2_x1_0",
    "resnet18",
    "resnet50",
    "convnext_tiny",
]


def metadatos_oficiales(nombre: str) -> dict:
    """Accuracy y GFLOPs publicados por torchvision para los pesos ImageNet-1K.

    Vienen dentro del propio paquete, así que no dependen de tener internet.
    """
    _, pesos = utils.CATALOGO[nombre]
    meta = pesos.DEFAULT.meta
    metricas = meta.get("_metrics", {}).get("ImageNet-1K", {})
    return {
        "top1_imagenet": round(metricas.get("acc@1", float("nan")), 2),
        "top5_imagenet": round(metricas.get("acc@5", float("nan")), 2),
        "gflops": meta.get("_ops"),
        "params_originales_M": round(meta.get("num_params", 0) / 1e6, 2),
        "peso_oficial_MB": round(meta.get("_file_size", 0), 1),
    }


def medir_latencia(modelo, repeticiones: int, batch: int, dev) -> dict:
    """Latencia de inferencia con el modelo en modo evaluación.

    Se descartan las primeras pasadas porque la primera siempre es más lenta
    (asignación de memoria y planificación de kernels).
    """
    modelo.eval().to(dev)
    entrada = torch.randn(1, 3, config.TAM_IMAGEN, config.TAM_IMAGEN, device=dev)
    lote = torch.randn(batch, 3, config.TAM_IMAGEN, config.TAM_IMAGEN, device=dev)

    with torch.no_grad():
        for _ in range(5):
            modelo(entrada)

        tiempos = []
        for _ in range(repeticiones):
            inicio = time.perf_counter()
            modelo(entrada)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            tiempos.append((time.perf_counter() - inicio) * 1000)

        inicio = time.perf_counter()
        for _ in range(3):
            modelo(lote)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        seg_lote = (time.perf_counter() - inicio) / 3

    tiempos.sort()
    return {
        "latencia_ms_mediana": round(statistics.median(tiempos), 2),
        "latencia_ms_p95": round(tiempos[int(len(tiempos) * 0.95) - 1], 2),
        "throughput_img_s": round(batch / seg_lote, 1),
    }


def evaluar_candidato(nombre: str, repeticiones: int, batch: int, preentrenado: bool, dev) -> dict:
    modelo = utils.construir_modelo(nombre, len(config.CLASES), preentrenado=preentrenado)
    utils.congelar_backbone(modelo, nombre)
    utils.descongelar_ultimo_bloque(modelo, nombre)

    total, entrenables = utils.contar_parametros(modelo)
    fila = {
        "modelo": nombre,
        "params_totales_M": round(total / 1e6, 2),
        "params_entrenables_M": round(entrenables / 1e6, 3),
        "pct_entrenable": round(100 * entrenables / total, 1),
        "tamano_checkpoint_MB": round(utils.tamano_mb(modelo), 1),
    }
    fila.update(metadatos_oficiales(nombre))
    fila.update(medir_latencia(modelo, repeticiones, batch, dev))

    # Relación calidad/costo: cuánta accuracy de ImageNet compras por cada
    # milisegundo de inferencia. Sirve para ordenar candidatos, no es una métrica
    # estándar de la literatura.
    fila["top1_por_ms"] = round(fila["top1_imagenet"] / fila["latencia_ms_mediana"], 2)
    return fila


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelos", nargs="+", default=CANDIDATOS)
    parser.add_argument("--repeticiones", type=int, default=30)
    parser.add_argument("--batch", type=int, default=config.BATCH)
    parser.add_argument("--sin-pesos", action="store_true",
                        help="no descarga pesos ImageNet; útil sin internet")
    args = parser.parse_args()

    utils.fijar_semilla()
    dev = utils.dispositivo()

    entorno = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "dispositivo": str(dev),
        "cpu": platform.processor() or platform.machine(),
        "hilos_torch": torch.get_num_threads(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "pesos_cargados": not args.sin_pesos,
    }
    print("Entorno de medición:")
    for k, v in entorno.items():
        print(f"  {k}: {v}")
    print()

    filas = []
    for nombre in args.modelos:
        print(f"Midiendo {nombre} ...", flush=True)
        filas.append(evaluar_candidato(nombre, args.repeticiones, args.batch,
                                       not args.sin_pesos, dev))

    filas.sort(key=lambda f: f["latencia_ms_mediana"])

    columnas = ["modelo", "params_totales_M", "params_originales_M", "params_entrenables_M",
                "pct_entrenable", "gflops", "tamano_checkpoint_MB", "peso_oficial_MB",
                "top1_imagenet", "top5_imagenet",
                "latencia_ms_mediana", "latencia_ms_p95", "throughput_img_s", "top1_por_ms"]

    config.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ruta_csv = config.DIR_RESULTADOS / "benchmark_modelos.csv"
    with ruta_csv.open("w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)

    ruta_md = config.DIR_RESULTADOS / "benchmark_modelos.md"
    encabezado = ["# Comparativa de modelos preentrenados", "",
                  "Medido en: " + ", ".join(f"{k}={v}" for k, v in entorno.items()), "",
                  "Latencia, throughput y tamaño: medidos en esta máquina.",
                  "Accuracy ImageNet y GFLOPs: metadatos oficiales de torchvision.", ""]
    ruta_md.write_text("\n".join(encabezado) + utils.tabla_markdown(filas, columnas) + "\n",
                       encoding="utf-8")
    utils.guardar_json({"entorno": entorno, "resultados": filas},
                       config.DIR_RESULTADOS / "benchmark_modelos.json")

    print()
    print(utils.tabla_markdown(filas, columnas))
    print(f"\nGuardado en {ruta_csv}, {ruta_md}")


if __name__ == "__main__":
    main()
