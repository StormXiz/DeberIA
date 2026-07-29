"""
Evalúa un checkpoint sobre el set de test y saca las métricas que pide la tarea:
accuracy global, precisión / recall / F1 por clase, matriz de confusión y la
curva de cobertura contra umbral de confianza.

Todo está implementado a mano con torch para no arrastrar scikit-learn: son
cuatro fórmulas y así se ve exactamente qué se está calculando.

Uso:
    python evaluar.py --checkpoint ../modelos/mobilenet_v3_large_residuos.pt
    python evaluar.py --checkpoint ... --calibrar-umbral
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import config
import utils


def predecir(modelo, loader, dev):
    modelo.eval().to(dev)
    todas_probs, todas_y = [], []
    with torch.no_grad():
        for x, y in loader:
            probs = torch.softmax(modelo(x.to(dev)), dim=1).cpu()
            todas_probs.append(probs)
            todas_y.append(y)
    return torch.cat(todas_probs), torch.cat(todas_y)


def matriz_confusion(y_real, y_pred, n_clases):
    """Filas = clase real, columnas = clase predicha."""
    m = torch.zeros(n_clases, n_clases, dtype=torch.long)
    for real, pred in zip(y_real.tolist(), y_pred.tolist()):
        m[real][pred] += 1
    return m


def metricas_por_clase(matriz, clases):
    """Precisión, recall y F1 por clase a partir de la matriz de confusión.

    Con clases pequeñas el F1 macro es más informativo que la accuracy: si
    'organico' tiene 8 fotos en test y el modelo falla todas, la accuracy global
    apenas se mueve pero el F1 macro se cae.
    """
    filas = []
    for i, clase in enumerate(clases):
        vp = matriz[i, i].item()
        fp = matriz[:, i].sum().item() - vp
        fn = matriz[i, :].sum().item() - vp
        precision = vp / (vp + fp) if vp + fp else 0.0
        recall = vp / (vp + fn) if vp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        filas.append({"clase": clase, "soporte": matriz[i, :].sum().item(),
                      "precision": round(precision, 4), "recall": round(recall, 4),
                      "f1": round(f1, 4)})
    return filas


def curva_umbral(probs, y_real, umbrales):
    """Para cada umbral: qué porcentaje de fotos responde el sistema (cobertura)
    y qué accuracy tiene sobre esas respuestas.

    Es la tabla que justifica el valor de UMBRAL_CONFIANZA: se busca el punto
    donde la accuracy de lo aceptado es alta sin mandar a revisión manual la
    mitad de las fotos.
    """
    conf, pred = probs.max(dim=1)
    filas = []
    for u in umbrales:
        acepta = conf >= u
        n = acepta.sum().item()
        cobertura = n / len(y_real)
        acc = ((pred[acepta] == y_real[acepta]).sum().item() / n) if n else float("nan")
        filas.append({"umbral": round(u, 2), "cobertura": round(cobertura, 4),
                      "acc_en_aceptadas": round(acc, 4) if n else "-",
                      "enviadas_a_revision": len(y_real) - n})
    return filas


def imprimir_matriz(matriz, clases):
    ancho = max(len(c) for c in clases) + 2
    print(" " * ancho + "".join(f"{c[:8]:>10}" for c in clases) + "   <- predicho")
    for i, clase in enumerate(clases):
        fila = "".join(f"{matriz[i][j].item():>10}" for j in range(len(clases)))
        print(f"{clase:<{ancho}}{fila}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--datos", type=Path, default=config.DIR_PROCESADO)
    parser.add_argument("--particion", default="test")
    parser.add_argument("--batch", type=int, default=config.BATCH)
    parser.add_argument("--calibrar-umbral", action="store_true",
                        help="usa la partición val para elegir el umbral")
    args = parser.parse_args()

    utils.fijar_semilla()
    dev = utils.dispositivo()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    clases = ckpt["clases"]
    modelo = utils.construir_modelo(ckpt["modelo"], len(clases), preentrenado=False)
    modelo.load_state_dict(ckpt["state_dict"])

    particion = "val" if args.calibrar_umbral else args.particion
    ds = ImageFolder(args.datos / particion, transform=utils.transforms_evaluacion())
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False)

    probs, y_real = predecir(modelo, loader, dev)
    y_pred = probs.argmax(dim=1)

    accuracy = (y_pred == y_real).float().mean().item()
    matriz = matriz_confusion(y_real, y_pred, len(clases))
    por_clase = metricas_por_clase(matriz, clases)
    f1_macro = sum(f["f1"] for f in por_clase) / len(por_clase)
    f1_pond = sum(f["f1"] * f["soporte"] for f in por_clase) / max(sum(f["soporte"] for f in por_clase), 1)

    print(f"Checkpoint: {args.checkpoint.name}  |  partición: {particion}  |  {len(ds)} imágenes")
    print(f"Accuracy global : {accuracy:.4f}")
    print(f"F1 macro        : {f1_macro:.4f}")
    print(f"F1 ponderado    : {f1_pond:.4f}\n")

    columnas = ["clase", "soporte", "precision", "recall", "f1"]
    print(utils.tabla_markdown(por_clase, columnas))
    print("\nMatriz de confusión")
    imprimir_matriz(matriz, clases)

    umbrales = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90]
    curva = curva_umbral(probs, y_real, umbrales)
    print("\nCobertura por umbral de confianza")
    print(utils.tabla_markdown(curva, ["umbral", "cobertura", "acc_en_aceptadas",
                                       "enviadas_a_revision"]))

    resultado = {
        "checkpoint": str(args.checkpoint), "particion": particion,
        "n_imagenes": len(ds), "accuracy": round(accuracy, 4),
        "f1_macro": round(f1_macro, 4), "f1_ponderado": round(f1_pond, 4),
        "por_clase": por_clase, "clases": clases,
        "matriz_confusion": matriz.tolist(), "curva_umbral": curva,
    }
    # Se usa el nombre del checkpoint, no el de la arquitectura: si no, dos
    # experimentos sobre el mismo modelo se pisan el archivo entre ellos.
    salida = config.DIR_RESULTADOS / f"evaluacion_{args.checkpoint.stem}_{particion}.json"
    utils.guardar_json(resultado, salida)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
