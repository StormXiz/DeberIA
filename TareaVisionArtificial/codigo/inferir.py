"""
Inferencia sobre una foto: devuelve categoría, confianza y el mensaje que se le
muestra al usuario, incluida la salida cuando el modelo no está seguro.

La lógica de decisión es la parte que más importa en el campus. Un clasificador
que siempre responde algo genera desconfianza en cuanto se equivoca dos veces
seguidas delante de la gente, así que hay tres caminos:

  confianza >= UMBRAL_CONFIANZA        -> se afirma la categoría
  UMBRAL_DUDA_ALTA <= conf < UMBRAL    -> se muestran las dos opciones más probables
  confianza < UMBRAL_DUDA_ALTA         -> se pide otra foto y se registra el caso

Uso:
    python inferir.py --checkpoint ../modelos/mobilenet_v3_large_residuos.pt foto.jpg
    python inferir.py --checkpoint ... carpeta/ --json
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

import config
import utils

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def cargar(checkpoint: Path):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    modelo = utils.construir_modelo(ckpt["modelo"], len(ckpt["clases"]), preentrenado=False)
    modelo.load_state_dict(ckpt["state_dict"])
    modelo.eval()
    return modelo, ckpt["clases"]


def clasificar(modelo, clases, ruta: Path, dev) -> dict:
    imagen = Image.open(ruta).convert("RGB")
    tensor = utils.transforms_evaluacion()(imagen).unsqueeze(0).to(dev)

    with torch.no_grad():
        probs = torch.softmax(modelo(tensor), dim=1)[0].cpu()

    orden = probs.argsort(descending=True)
    top1, top2 = orden[0].item(), orden[1].item()
    conf = probs[top1].item()
    clase = clases[top1]

    if conf >= config.UMBRAL_CONFIANZA:
        decision = "aceptado"
        mensaje = config.MENSAJES.get(clase, "Consulta la señalética del punto de acopio.")
    elif conf >= config.UMBRAL_DUDA_ALTA:
        decision = "duda"
        mensaje = (f"No estoy seguro. Puede ser {clases[top1].replace('_', '/')} "
                   f"({probs[top1]:.0%}) o {clases[top2].replace('_', '/')} "
                   f"({probs[top2]:.0%}). Si dudas, déjalo en el contenedor gris.")
    else:
        decision = "rechazado"
        mensaje = ("No logro identificarlo. Toma la foto más cerca, con el residuo "
                   "solo y sobre un fondo liso.")

    return {
        "archivo": ruta.name,
        "clase_predicha": clase,
        "confianza": round(conf, 4),
        "decision": decision,
        "mensaje": mensaje,
        "top2": [{"clase": clases[i.item()], "prob": round(probs[i].item(), 4)}
                 for i in orden[:2]],
        # Los casos con duda se guardan para reetiquetar y reentrenar. Es la vía
        # más barata de mejorar el modelo una vez desplegado.
        "guardar_para_reetiquetar": decision != "aceptado",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrada", type=Path, help="foto o carpeta de fotos")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--json", action="store_true", help="salida en JSON")
    args = parser.parse_args()

    dev = utils.dispositivo()
    modelo, clases = cargar(args.checkpoint)
    modelo.to(dev)

    if args.entrada.is_dir():
        rutas = sorted(p for p in args.entrada.iterdir() if p.suffix.lower() in EXTENSIONES)
    else:
        rutas = [args.entrada]

    resultados = [clasificar(modelo, clases, r, dev) for r in rutas]

    if args.json:
        print(json.dumps(resultados, indent=2, ensure_ascii=False))
        return

    for r in resultados:
        print(f"{r['archivo']}")
        print(f"  {r['clase_predicha']}  ({r['confianza']:.1%})  [{r['decision']}]")
        print(f"  {r['mensaje']}\n")


if __name__ == "__main__":
    main()
