"""
Prueba de humo del pipeline completo.

Genera un dataset sintético del mismo tamaño que el que va a tener el equipo
(unas 200 imágenes, 4 clases, luz variable y fondo ruidoso simulados), lo pasa
por preparar_datos -> entrenar -> evaluar y escribe las métricas en resultados/.

Para qué sirve: comprobar que el código corre de punta a punta, que el split
estratificado funciona, que las métricas por clase se calculan bien y que la
lógica de umbral produce la tabla de cobertura.

Para qué NO sirve: los números que salen de aquí no dicen nada sobre qué tan
bien se clasifican residuos reales. Las imágenes son manchas de color con
textura, no fotos de basura. Cuando el equipo tenga sus 80-200 fotos, se corre
el mismo comando cambiando --origen y esos sí son los números del informe.

Uso:
    python prueba_pipeline.py
    python prueba_pipeline.py --n-por-clase 60 --modelo mobilenet_v3_small
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import config
import utils

# Cada clase sintética tiene una firma: color base, forma dominante y textura.
# Se solapan a propósito (papel y no reciclable comparten tonos apagados) para
# que el problema no sea trivial, igual que en el caso real.
FIRMAS = {
    "plastico":      {"base": (60, 130, 210), "forma": "elipse",    "textura": 0.35},
    "papel_carton":  {"base": (185, 155, 105), "forma": "rectangulo", "textura": 0.15},
    "organico":      {"base": (95, 140, 65),  "forma": "irregular", "textura": 0.50},
    "no_reciclable": {"base": (140, 135, 130), "forma": "irregular", "textura": 0.30},
}


def generar_imagen(firma: dict, rng: np.random.Generator, lado: int = 320) -> Image.Image:
    """Fondo ruidoso + objeto con la firma de la clase + variación de luz.

    Las tres cosas imitan condiciones del campus: mesas y pisos con textura,
    el residuo descentrado, y luz que va de sombra de pasillo a sol directo.
    """
    fondo = rng.integers(70, 200, size=3)
    ruido = rng.normal(0, 22, size=(lado, lado, 3)) + fondo
    lienzo = Image.fromarray(np.clip(ruido, 0, 255).astype(np.uint8))
    lienzo = lienzo.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 2.0)))

    dibujo = ImageDraw.Draw(lienzo)
    base = np.array(firma["base"]) + rng.normal(0, 18, size=3)
    color = tuple(int(c) for c in np.clip(base, 0, 255))

    cx, cy = rng.integers(90, lado - 90, size=2)
    r = rng.integers(55, 105)

    if firma["forma"] == "elipse":
        dibujo.ellipse([cx - r, cy - int(r * 0.7), cx + r, cy + int(r * 0.7)], fill=color)
    elif firma["forma"] == "rectangulo":
        dibujo.rectangle([cx - r, cy - int(r * 0.75), cx + r, cy + int(r * 0.75)], fill=color)
    else:
        puntos = []
        for k in range(7):
            ang = 2 * np.pi * k / 7
            radio = r * rng.uniform(0.55, 1.15)
            puntos.append((cx + radio * np.cos(ang), cy + radio * np.sin(ang)))
        dibujo.polygon(puntos, fill=color)

    # Textura sobre el objeto: manchas del mismo tono, más o menos según la clase.
    for _ in range(int(firma["textura"] * 45)):
        px, py = rng.integers(cx - r, cx + r), rng.integers(cy - r, cy + r)
        rad = rng.integers(3, 11)
        tono = tuple(int(c) for c in np.clip(np.array(color) + rng.normal(0, 45, 3), 0, 255))
        dibujo.ellipse([px - rad, py - rad, px + rad, py + rad], fill=tono)

    # Luz variable: factor multiplicativo global entre penumbra y sobreexposición.
    factor = rng.uniform(0.55, 1.45)
    arr = np.clip(np.asarray(lienzo, dtype=np.float32) * factor, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def generar_dataset(destino: Path, n_por_clase: dict, semilla: int) -> None:
    if destino.exists():
        shutil.rmtree(destino)
    rng = np.random.default_rng(semilla)
    for clase, firma in FIRMAS.items():
        dir_clase = destino / clase
        dir_clase.mkdir(parents=True, exist_ok=True)
        for i in range(n_por_clase[clase]):
            generar_imagen(firma, rng).save(dir_clase / f"{clase}_{i:03d}.jpg", quality=88)
    total = sum(n_por_clase.values())
    print(f"Dataset sintético: {total} imágenes en {destino}")
    for clase, n in n_por_clase.items():
        print(f"  {clase:<16} {n}")


def correr(comando: list[str]) -> None:
    print("\n$ " + " ".join(comando))
    resultado = subprocess.run(comando, cwd=Path(__file__).parent)
    if resultado.returncode != 0:
        raise SystemExit(f"Falló: {' '.join(comando)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-por-clase", type=int, default=50)
    parser.add_argument("--modelo", default="mobilenet_v3_small")
    parser.add_argument("--epocas-cabeza", type=int, default=6)
    parser.add_argument("--epocas-finetune", type=int, default=10)
    parser.add_argument("--sin-pesos", action="store_true",
                        help="no descarga pesos ImageNet (máquinas sin internet)")
    args = parser.parse_args()

    utils.fijar_semilla()
    raw = config.DIR_DATOS / "sintetico_raw"
    procesado = config.DIR_DATOS / "sintetico_procesado"

    # Desbalance a propósito: en la práctica siempre sobran fotos de plástico
    # y faltan de orgánico, y el pipeline tiene que aguantarlo.
    n_por_clase = {
        "plastico": args.n_por_clase + 12,
        "papel_carton": args.n_por_clase,
        "organico": max(args.n_por_clase - 18, 20),
        "no_reciclable": args.n_por_clase - 6,
    }
    generar_dataset(raw, n_por_clase, config.SEMILLA)

    py = sys.executable
    correr([py, "preparar_datos.py", "--origen", str(raw), "--destino", str(procesado)])

    entrenar = [py, "entrenar.py", "--modelo", args.modelo, "--datos", str(procesado),
                "--epocas-cabeza", str(args.epocas_cabeza),
                "--epocas-finetune", str(args.epocas_finetune), "--workers", "0"]
    if args.sin_pesos:
        entrenar.append("--sin-pesos")
    correr(entrenar)

    checkpoint = config.DIR_MODELOS / f"{args.modelo}_residuos.pt"
    correr([py, "evaluar.py", "--checkpoint", str(checkpoint), "--datos", str(procesado)])

    print("\nRecordatorio: estas métricas son del dataset sintético. Sirven para "
          "validar el pipeline, no para reportar desempeño en residuos reales.")


if __name__ == "__main__":
    main()
