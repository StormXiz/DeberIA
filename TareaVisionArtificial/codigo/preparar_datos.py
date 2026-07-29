"""
Organiza las fotos del equipo en train/val/test y revisa los problemas típicos
de un dataset armado a mano.

Espera esta estructura de entrada (una carpeta por clase):

    datos/raw/
        plastico/       IMG_0012.jpg ...
        papel_carton/
        organico/
        no_reciclable/

Y produce datos/procesado/{train,val,test}/<clase>/...

El split es estratificado: si tienes 40 fotos de plástico y 20 de orgánico, cada
partición mantiene esa proporción. Con datasets de 80-200 fotos, un split al azar
sin estratificar puede dejar una clase con dos ejemplos en test y arruinar el F1.

Uso:
    python preparar_datos.py                 # copia y separa
    python preparar_datos.py --revisar       # solo diagnostica, no toca nada
    python preparar_datos.py --mover         # mueve en vez de copiar
"""

import argparse
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

import config
import utils

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"}
MIN_LADO = 224          # por debajo de esto la foto ya no tiene detalle útil
MIN_POR_CLASE = 20      # menos que esto y la métrica de esa clase no dice nada


def listar_fotos(dir_clase: Path) -> list[Path]:
    return sorted(p for p in dir_clase.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONES)


def hash_archivo(ruta: Path) -> str:
    return hashlib.md5(ruta.read_bytes()).hexdigest()


def revisar(inventario: dict[str, list[Path]]) -> list[str]:
    """Devuelve la lista de avisos. Ninguno detiene el proceso, pero todos
    deberían resolverse antes de entrenar en serio."""
    avisos = []
    conteo = {c: len(v) for c, v in inventario.items()}
    total = sum(conteo.values())

    print("Fotos por clase:")
    for clase, n in sorted(conteo.items(), key=lambda x: -x[1]):
        print(f"  {clase:<16} {n:>4}")
    print(f"  {'TOTAL':<16} {total:>4}\n")

    for clase, n in conteo.items():
        if n < MIN_POR_CLASE:
            avisos.append(f"'{clase}' tiene {n} fotos (mínimo recomendado {MIN_POR_CLASE}). "
                          f"El F1 de esa clase va a ser inestable.")

    if conteo:
        mayor, menor = max(conteo.values()), min(conteo.values())
        if menor and mayor / menor > 3:
            avisos.append(f"Desbalance {mayor}:{menor} entre la clase más y menos "
                          f"representada. Usa pesos por clase al entrenar (ya está "
                          f"implementado en entrenar.py) o toma más fotos.")

    # Duplicados exactos: pasa mucho cuando varias personas suben el mismo lote
    # al drive compartido. Un duplicado repartido entre train y test infla la
    # accuracy sin que nadie se dé cuenta.
    hashes = defaultdict(list)
    for clase, rutas in inventario.items():
        for ruta in rutas:
            hashes[hash_archivo(ruta)].append(f"{clase}/{ruta.name}")
    duplicados = {h: v for h, v in hashes.items() if len(v) > 1}
    if duplicados:
        avisos.append(f"{len(duplicados)} grupos de fotos duplicadas (byte a byte). "
                      f"Ejemplo: {list(duplicados.values())[0]}")

    # Fotos demasiado pequeñas o corruptas
    pequenas, rotas = [], []
    for clase, rutas in inventario.items():
        for ruta in rutas:
            try:
                with Image.open(ruta) as img:
                    if min(img.size) < MIN_LADO:
                        pequenas.append(f"{clase}/{ruta.name} ({img.size[0]}x{img.size[1]})")
            except Exception as err:
                rotas.append(f"{clase}/{ruta.name}: {err}")
    if pequenas:
        avisos.append(f"{len(pequenas)} fotos por debajo de {MIN_LADO}px de lado corto. "
                      f"Ejemplo: {pequenas[0]}")
    if rotas:
        avisos.append(f"{len(rotas)} archivos ilegibles. Ejemplo: {rotas[0]}")

    avisos.append("Revisión ética pendiente de hacer a mano: ninguna foto debe mostrar "
                  "rostros identificables. Si aparecen, recorta o difumina antes de "
                  "entrenar, y deja constancia en el registro de consentimiento.")
    return avisos


def dividir(rutas: list[Path], proporciones: dict, semilla: int) -> dict[str, list[Path]]:
    rutas = list(rutas)
    random.Random(semilla).shuffle(rutas)
    n = len(rutas)
    n_train = int(n * proporciones["train"])
    n_val = int(n * proporciones["val"])
    # El resto va a test para no perder fotos por redondeo.
    return {
        "train": rutas[:n_train],
        "val": rutas[n_train:n_train + n_val],
        "test": rutas[n_train + n_val:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origen", type=Path, default=config.DIR_RAW)
    parser.add_argument("--destino", type=Path, default=config.DIR_PROCESADO)
    parser.add_argument("--revisar", action="store_true", help="solo diagnóstico")
    parser.add_argument("--mover", action="store_true", help="mover en vez de copiar")
    parser.add_argument("--semilla", type=int, default=config.SEMILLA)
    args = parser.parse_args()

    if not args.origen.exists():
        raise SystemExit(f"No existe {args.origen}. Crea una carpeta por clase dentro.")

    inventario = {}
    for clase in config.CLASES:
        dir_clase = args.origen / clase
        if not dir_clase.exists():
            print(f"Aviso: falta la carpeta '{clase}' en {args.origen}")
            inventario[clase] = []
            continue
        inventario[clase] = listar_fotos(dir_clase)

    avisos = revisar(inventario)
    if avisos:
        print("Avisos:")
        for a in avisos:
            print(f"  - {a}")
        print()

    if args.revisar:
        return

    if args.destino.exists():
        shutil.rmtree(args.destino)

    resumen = Counter()
    for clase, rutas in inventario.items():
        for particion, seleccion in dividir(rutas, config.SPLIT, args.semilla).items():
            destino = args.destino / particion / clase
            destino.mkdir(parents=True, exist_ok=True)
            for ruta in seleccion:
                if args.mover:
                    shutil.move(str(ruta), destino / ruta.name)
                else:
                    shutil.copy2(ruta, destino / ruta.name)
            resumen[particion] += len(seleccion)

    print("Split generado en", args.destino)
    for particion in ("train", "val", "test"):
        print(f"  {particion:<6} {resumen[particion]:>4} fotos")

    utils.guardar_json(
        {"conteo_por_clase": {c: len(v) for c, v in inventario.items()},
         "split": dict(resumen), "semilla": args.semilla, "avisos": avisos},
        config.DIR_RESULTADOS / "inventario_datos.json")


if __name__ == "__main__":
    main()
