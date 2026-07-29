"""Funciones que se repiten en varios scripts: semillas, transforms, carga de modelos."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

import config


def fijar_semilla(semilla: int = config.SEMILLA) -> None:
    """Sin esto, dos corridas del mismo experimento dan números distintos y la
    tabla comparativa deja de significar algo."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Normalización de ImageNet. Es obligatoria: los pesos preentrenados esperan
# exactamente esta escala de entrada.
MEDIA_IMAGENET = [0.485, 0.456, 0.406]
DESV_IMAGENET = [0.229, 0.224, 0.225]


def transforms_entrenamiento(tam: int = config.TAM_IMAGEN):
    """Aumentos pensados para el problema real: fotos de celular, luz que cambia
    de la cafetería al patio, y el residuo casi nunca centrado."""
    return transforms.Compose([
        transforms.RandomResizedCrop(tam, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(MEDIA_IMAGENET, DESV_IMAGENET),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])


def transforms_evaluacion(tam: int = config.TAM_IMAGEN):
    """En validación y test no se aumenta nada: se mide lo que hay."""
    return transforms.Compose([
        transforms.Resize(int(tam * 1.14)),
        transforms.CenterCrop(tam),
        transforms.ToTensor(),
        transforms.Normalize(MEDIA_IMAGENET, DESV_IMAGENET),
    ])


# Catálogo de arquitecturas candidatas. La clave es el nombre que se pasa por
# línea de comandos; el valor dice cómo construirla y dónde está su clasificador.
CATALOGO = {
    "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights),
    "resnet50": (models.resnet50, models.ResNet50_Weights),
    "resnet18": (models.resnet18, models.ResNet18_Weights),
    "shufflenet_v2_x1_0": (models.shufflenet_v2_x1_0, models.ShuffleNet_V2_X1_0_Weights),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights),
}


def construir_modelo(nombre: str, n_clases: int, preentrenado: bool = True) -> nn.Module:
    """Devuelve la red con la última capa reemplazada por una de n_clases.

    preentrenado=False sirve para medir arquitectura (parámetros, latencia) sin
    descargar pesos, útil en máquinas sin internet.
    """
    if nombre not in CATALOGO:
        raise ValueError(f"Modelo '{nombre}' no está en el catálogo: {list(CATALOGO)}")

    constructor, pesos = CATALOGO[nombre]
    modelo = constructor(weights=pesos.DEFAULT if preentrenado else None)
    _reemplazar_clasificador(modelo, nombre, n_clases)
    return modelo


def _reemplazar_clasificador(modelo: nn.Module, nombre: str, n_clases: int) -> None:
    """Cada familia guarda su cabeza en un atributo distinto. Se busca la última
    capa Linear y se cambia por una con las clases del campus."""
    if nombre.startswith(("mobilenet", "efficientnet", "convnext")):
        cabeza = modelo.classifier
        idx = max(i for i, capa in enumerate(cabeza) if isinstance(capa, nn.Linear))
        entradas = cabeza[idx].in_features
        cabeza[idx] = nn.Linear(entradas, n_clases)
    elif nombre.startswith(("resnet", "shufflenet")):
        modelo.fc = nn.Linear(modelo.fc.in_features, n_clases)
    else:
        raise ValueError(f"No sé dónde está el clasificador de '{nombre}'")


def congelar_backbone(modelo: nn.Module, nombre: str) -> None:
    """Fase 1 del transfer learning: solo entrena la cabeza nueva."""
    for p in modelo.parameters():
        p.requires_grad = False
    for p in _cabeza(modelo, nombre).parameters():
        p.requires_grad = True


def descongelar_ultimo_bloque(modelo: nn.Module, nombre: str) -> None:
    """Fase 2: se abre el último bloque convolucional. Con 80-200 fotos abrir
    toda la red es la forma más rápida de sobreajustar."""
    if nombre.startswith(("mobilenet", "efficientnet", "convnext")):
        bloques = list(modelo.features.children())
        for p in bloques[-1].parameters():
            p.requires_grad = True
    elif nombre.startswith("resnet"):
        for p in modelo.layer4.parameters():
            p.requires_grad = True
    elif nombre.startswith("shufflenet"):
        for p in modelo.stage4.parameters():
            p.requires_grad = True


def _cabeza(modelo: nn.Module, nombre: str) -> nn.Module:
    if nombre.startswith(("mobilenet", "efficientnet", "convnext")):
        return modelo.classifier
    return modelo.fc


def contar_parametros(modelo: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables


def tamano_mb(modelo: nn.Module) -> float:
    """Peso en disco aproximado del checkpoint en float32."""
    bytes_totales = sum(p.numel() * p.element_size() for p in modelo.parameters())
    bytes_totales += sum(b.numel() * b.element_size() for b in modelo.buffers())
    return bytes_totales / (1024 ** 2)


def guardar_json(datos, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")


def tabla_markdown(filas: list[dict], columnas: list[str]) -> str:
    """Convierte una lista de diccionarios en tabla Markdown, sin dependencias."""
    lineas = ["| " + " | ".join(columnas) + " |",
              "| " + " | ".join("---" for _ in columnas) + " |"]
    for fila in filas:
        lineas.append("| " + " | ".join(str(fila.get(c, "")) for c in columnas) + " |")
    return "\n".join(lineas)
