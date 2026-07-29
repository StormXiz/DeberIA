"""
Entrenamiento en dos fases sobre un modelo preentrenado.

Fase 1 (backbone congelado): solo aprende la cabeza nueva. Es rápida y evita que
los gradientes iniciales, que son enormes porque la cabeza está aleatoria,
destrocen los filtros preentrenados.

Fase 2 (fine-tuning): se descongela el último bloque convolucional con learning
rate diez veces menor. Con 80-200 fotos, descongelar la red entera sobreajusta
en pocas épocas.

Uso:
    python entrenar.py
    python entrenar.py --modelo efficientnet_b0 --epocas-cabeza 10
    python entrenar.py --sin-pesos     # arranca de cero, solo para probar el código
"""

import argparse
import copy
import time
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

import config
import utils


def cargar_datos(dir_datos, batch, workers=2):
    ds_train = ImageFolder(dir_datos / "train", transform=utils.transforms_entrenamiento())
    ds_val = ImageFolder(dir_datos / "val", transform=utils.transforms_evaluacion())

    # Muestreo balanceado: si "organico" tiene la mitad de fotos que "plastico",
    # sin esto el modelo aprende a decir "plastico" y ya acierta bastante.
    conteo = Counter(y for _, y in ds_train.samples)
    peso_clase = {c: len(ds_train) / (len(conteo) * n) for c, n in conteo.items()}
    pesos = [peso_clase[y] for _, y in ds_train.samples]
    sampler = WeightedRandomSampler(pesos, num_samples=len(pesos), replacement=True)

    dl_train = DataLoader(ds_train, batch_size=batch, sampler=sampler,
                          num_workers=workers, pin_memory=False)
    dl_val = DataLoader(ds_val, batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=False)
    return ds_train, dl_train, dl_val


def una_epoca(modelo, loader, criterio, optimizador, dev, entrenando: bool):
    modelo.train() if entrenando else modelo.eval()
    perdida_total, aciertos, vistos = 0.0, 0, 0

    with torch.set_grad_enabled(entrenando):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            salida = modelo(x)
            perdida = criterio(salida, y)

            if entrenando:
                optimizador.zero_grad()
                perdida.backward()
                optimizador.step()

            perdida_total += perdida.item() * y.size(0)
            aciertos += (salida.argmax(1) == y).sum().item()
            vistos += y.size(0)

    return perdida_total / max(vistos, 1), aciertos / max(vistos, 1)


def entrenar(modelo, nombre, dl_train, dl_val, dev, epocas, lr, etiqueta, historial,
             suavizado=0.1, paciencia=5):
    """Devuelve el mejor estado por accuracy de validación.

    label_smoothing ayuda cuando las etiquetas tienen ruido, que es exactamente
    el caso: "servilleta usada" la etiqueta un compañero como papel y otro como
    orgánico, y ambos tienen algo de razón.
    """
    criterio = nn.CrossEntropyLoss(label_smoothing=suavizado)
    parametros = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = torch.optim.AdamW(parametros, lr=lr, weight_decay=1e-4)
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=epocas)

    mejor_acc, mejor_estado, sin_mejorar = 0.0, copy.deepcopy(modelo.state_dict()), 0

    for epoca in range(1, epocas + 1):
        t0 = time.perf_counter()
        p_train, a_train = una_epoca(modelo, dl_train, criterio, optimizador, dev, True)
        p_val, a_val = una_epoca(modelo, dl_val, criterio, optimizador, dev, False)
        planificador.step()

        historial.append({"fase": etiqueta, "epoca": epoca,
                          "perdida_train": round(p_train, 4), "acc_train": round(a_train, 4),
                          "perdida_val": round(p_val, 4), "acc_val": round(a_val, 4),
                          "segundos": round(time.perf_counter() - t0, 1)})
        print(f"  [{etiqueta}] época {epoca:>2}/{epocas}  "
              f"train {p_train:.3f}/{a_train:.3f}  val {p_val:.3f}/{a_val:.3f}  "
              f"({time.perf_counter() - t0:.1f}s)")

        if a_val > mejor_acc:
            mejor_acc, mejor_estado, sin_mejorar = a_val, copy.deepcopy(modelo.state_dict()), 0
        else:
            sin_mejorar += 1
            if sin_mejorar >= paciencia:
                print(f"  [{etiqueta}] sin mejora en {paciencia} épocas, se corta aquí")
                break

    return mejor_acc, mejor_estado


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelo", default=config.MODELO_POR_DEFECTO)
    parser.add_argument("--datos", type=Path, default=config.DIR_PROCESADO)
    parser.add_argument("--epocas-cabeza", type=int, default=config.EPOCAS_CABEZA)
    parser.add_argument("--epocas-finetune", type=int, default=config.EPOCAS_FINETUNE)
    parser.add_argument("--batch", type=int, default=config.BATCH)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--sin-pesos", action="store_true")
    parser.add_argument("--todo-entrenable", action="store_true",
                        help="entrena la red completa; es lo justo cuando se parte "
                             "de pesos aleatorios (línea base 'desde cero')")
    parser.add_argument("--paciencia", type=int, default=5)
    parser.add_argument("--salida", default=None)
    args = parser.parse_args()

    if not (args.datos / "train").exists():
        raise SystemExit(f"No encuentro {args.datos/'train'}. Corre antes preparar_datos.py")

    utils.fijar_semilla()
    dev = utils.dispositivo()
    ds_train, dl_train, dl_val = cargar_datos(args.datos, args.batch, args.workers)
    clases = ds_train.classes
    print(f"Modelo: {args.modelo} | dispositivo: {dev} | clases: {clases}")
    print(f"Fotos de entrenamiento: {len(ds_train)}\n")

    modelo = utils.construir_modelo(args.modelo, len(clases),
                                    preentrenado=not args.sin_pesos).to(dev)
    historial = []

    if args.todo_entrenable:
        # Línea base sin transfer learning: una sola fase, red completa, lr alto.
        total, entrenables = utils.contar_parametros(modelo)
        print(f"Entrenamiento completo desde cero: {entrenables:,} parámetros")
        mejor_acc, estado = entrenar(modelo, args.modelo, dl_train, dl_val, dev,
                                     args.epocas_cabeza + args.epocas_finetune,
                                     config.LR_CABEZA, "desde_cero", historial,
                                     paciencia=args.paciencia)
        modelo.load_state_dict(estado)
    else:
        print("Fase 1: solo la cabeza clasificadora")
        utils.congelar_backbone(modelo, args.modelo)
        _, estado = entrenar(modelo, args.modelo, dl_train, dl_val, dev,
                             args.epocas_cabeza, config.LR_CABEZA, "cabeza", historial,
                             paciencia=args.paciencia)
        modelo.load_state_dict(estado)

        print("\nFase 2: fine-tuning del último bloque")
        utils.descongelar_ultimo_bloque(modelo, args.modelo)
        total, entrenables = utils.contar_parametros(modelo)
        print(f"  parámetros entrenables: {entrenables:,} de {total:,} "
              f"({100*entrenables/total:.1f}%)")
        mejor_acc, estado = entrenar(modelo, args.modelo, dl_train, dl_val, dev,
                                     args.epocas_finetune, config.LR_FINETUNE,
                                     "finetune", historial, paciencia=args.paciencia)
        modelo.load_state_dict(estado)

    config.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    ruta = Path(args.salida) if args.salida else (config.DIR_MODELOS / f"{args.modelo}_residuos.pt")
    torch.save({"modelo": args.modelo, "clases": clases,
                "state_dict": modelo.state_dict(),
                "acc_val": mejor_acc, "tam_imagen": config.TAM_IMAGEN}, ruta)

    utils.guardar_json({"modelo": args.modelo, "clases": clases,
                        "mejor_acc_val": round(mejor_acc, 4),
                        "pesos_preentrenados": not args.sin_pesos,
                        "todo_entrenable": args.todo_entrenable,
                        "historial": historial},
                       config.DIR_RESULTADOS / f"entrenamiento_{ruta.stem}.json")

    print(f"\nMejor accuracy en validación: {mejor_acc:.4f}")
    print(f"Checkpoint guardado en {ruta}")


if __name__ == "__main__":
    main()
