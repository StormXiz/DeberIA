# Comparativa de modelos preentrenados

Medido en: fecha=2026-07-29T04:04:41, dispositivo=cpu, cpu=x86_64, hilos_torch=4, torch=2.13.0+cu130, python=3.11.15, pesos_cargados=False

Latencia, throughput y tamaño: medidos en esta máquina.
Accuracy ImageNet y GFLOPs: metadatos oficiales de torchvision.
| modelo | params_totales_M | params_originales_M | params_entrenables_M | pct_entrenable | gflops | tamano_checkpoint_MB | peso_oficial_MB | top1_imagenet | top5_imagenet | latencia_ms_mediana | latencia_ms_p95 | throughput_img_s | top1_por_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mobilenet_v3_small | 1.52 | 2.54 | 0.651 | 42.8 | 0.057 | 5.9 | 9.8 | 67.67 | 87.4 | 6.29 | 8.38 | 263.7 | 10.76 |
| shufflenet_v2_x1_0 | 1.26 | 2.28 | 0.505 | 40.2 | 0.145 | 4.9 | 8.8 | 69.36 | 88.32 | 10.88 | 12.61 | 281.4 | 6.37 |
| mobilenet_v3_large | 4.21 | 5.48 | 1.391 | 33.1 | 0.217 | 16.1 | 21.1 | 75.27 | 92.57 | 12.07 | 13.75 | 113.0 | 6.24 |
| efficientnet_b0 | 4.01 | 5.29 | 0.417 | 10.4 | 0.386 | 15.5 | 20.5 | 77.69 | 93.53 | 14.81 | 15.83 | 78.6 | 5.25 |
| resnet18 | 11.18 | 11.69 | 8.396 | 75.1 | 1.814 | 42.7 | 44.7 | 69.76 | 89.08 | 15.32 | 19.44 | 84.2 | 4.55 |
| convnext_tiny | 27.82 | 28.59 | 14.294 | 51.4 | 4.456 | 106.1 | 109.1 | 82.52 | 96.15 | 33.64 | 38.0 | 31.5 | 2.45 |
| resnet50 | 23.52 | 25.56 | 14.973 | 63.7 | 4.089 | 89.9 | 97.8 | 80.86 | 95.43 | 34.52 | 38.68 | 29.0 | 2.34 |
