# CP-6BM1-Equipo06 — Cómputo Paralelo · 6BM1 · 27/1

Repositorio del equipo 06 para las Prácticas 1–6 y el proyecto integrador.

> **Unidad de Aprendizaje:** Cómputo Paralelo (Grupo 6BM1)  
> **Institución:** Escuela Superior de Cómputo (ESCOM) - Instituto Politécnico Nacional  
> **Semestre:** 2027/1  

---

## 👥 Integrantes del Equipo

| Integrante | Boleta | Usuario GitHub | Rol / Contribución Principal |
| :--- | :---: | :---: | :--- |
| **Arguello Ruelas Israel** | 2024630921 | [kic0o](https://github.com/kic0o) | Benchmarks en Python, scripts de automatización y procesamiento de resultados/gráficas. |
| **Guerra Salinas Edgar Rafael** | 2025630505 | [Rafsa07](https://github.com/Rafsa07) | Entorno GPU (Colab/Kaggle), arquitectura del repositorio e integración del reporte final |
| **Sanchez Rolon Pedro** | 2024630719 | [PedroSanchezRolon](https://github.com/PedroSanchezRolon) | Entorno nativo/WSL2, desarrollo del benchmark en C e inspección del compilador |

---

## 💻 Fichas Técnicas del Hardware

### Máquina 1: Laptop de Trabajo Principal (Sanchez Rolon Pedro)
*Utilizada para todas las mediciones locales de la Práctica 1 (C, Python puro y NumPy).*

| Campo | Especificación |
| :--- | :--- |
| **Modelo de CPU** | 12th Gen Intel(R) Core(TM) i5-12500H |
| **Núcleos físicos / lógicos** | 12 núcleos / 16 hilos de procesamiento |
| **Caché L1d / L2 / L3** | 448 KiB (12 instancias) / 9 MiB (6 instancias) / 18 MiB (1 instancia) |
| **Memoria RAM** | 15 GB total |
| **Extensiones vectoriales** | avx, avx2, fma, sse4_2 |
| **Sistema operativo y kernel** | CachyOS Linux, kernel 7.2.9-1-cachyos |
| **Compilador** | gcc (GCC) 16.2.1 20260810 |
| **Python / NumPy / BLAS** | Python 3.14.7 / NumPy 2.5.3 / OpenBLAS 0.3.34.106.0 |
| **GPU Local / Acelerador** | NVIDIA GeForce RTX 3050 de 4096 MiB (4 GB) |
| **Condiciones de medición** | Laptop conectada a corriente con Firefox y Visual Studio abiertos |

### Máquina 2: Estación de Trabajo (Arguello Ruelas Israel)

| Campo | Especificación |
| :--- | :--- |
| **Modelo de CPU** | 12th Gen Intel(R) Core(TM) i7-12700H |
| **Núcleos físicos / lógicos** | 14 núcleos (6 P-cores + 8 E-cores) / 20 hilos |
| **Frecuencia base / turbo** | 2.30 GHz (Base) / 4.70 GHz (Max Turbo) |
| **Caché L1d / L2 / L3** | 48 KB por P-core, 32 KB por E-core / 1.25 MB por P-core, 2 MB por módulo E-core / 24 MB compartida |
| **Memoria RAM** | 16 GB DDR5 / DDR4 Dual-Channel |
| **Extensiones vectoriales** | AVX, AVX2, FMA, SSE4.2 |
| **Sistema operativo y kernel** | Arch Linux / Ubuntu 24.04 en WSL2, Kernel Linux 6.6+ |
| **Compilador** | GCC 16.2.1 / GCC 13.3.0 (`-std=c11`, `-fopenmp`) |
| **Python / NumPy / BLAS** | Python 3.12.3 / NumPy 2.1.0 / OpenBLAS 0.3.27 |
| **GPU Local / Acelerador** | NVIDIA GeForce RTX 3050/3060 Mobile / Google Colab Tesla T4 (16 GB) |
| **Condiciones de medición** | Conectada a corriente eléctrica, perfil "Alto Rendimiento", sin procesos pesados concurrentes |

### Máquina 3: Entorno GPU en la Nube (Google Colab / Kaggle)
*Utilizada para las pruebas de aceleración y sincronización asíncrona de GPU.*

| Campo | Especificación |
| :--- | :--- |
| **Acelerador GPU** | NVIDIA Tesla T4 (Arquitectura Turing TU104) |
| **Memoria VRAM** | 15,360 MiB (~15.36 GB) GDDR6 |
| **Driver / CUDA Version** | NVIDIA Driver 580.82.07 / CUDA Version 13.0 |
| **Frameworks GPU** | CuPy 14.0.1 / PyTorch / CUDA Runtime |
| **Host CPU** | Intel Xeon @ 2.20GHz (2 vCPUs) |
| **Host RAM** | 12.7 GB RAM |

---

## 📌 Proyecto Integrador: Entrenamiento de un MLP con Paralelismo de Datos

Este proyecto (Tema 2) aborda la aceleración del entrenamiento de un Perceptrón Multicapa (MLP) para clasificación de imágenes sobre **Fashion-MNIST** ($60{,}000$ muestras de entrenamiento y $10{,}000$ de prueba de $28 \times 28$ píxeles en 10 clases), ubicado en la carpeta [`Proyecto/`](Proyecto/).

Se implementaron, verificaron y compararon incrementalmente tres versiones con equivalencia numérica comprobada ($|\Delta\text{Loss}| \le 4.99 \times 10^{-5}$, `Test Acc` $= 75.25\% / 75.24\%$):
1. **V1 (Secuencial — H1):** ejecución estrictamente monohilo en CPU (`Proyecto/src/v1_sequential.py`), perfilada por fases (`cProfile` / `torch.profiler`) y optimizada con precarga contigua en RAM ($6.88\times$ sobre `DataLoader` PIL).
2. **V2 (Memoria Compartida — H2):** paralelismo de datos síncrono BSP en CPU con `torch.multiprocessing`, `share_memory_()` y *Reduce-Scatter* con doble barrera (`Proyecto/src/v2_multiprocessing.py`).
3. **V3 (Distribuida / GPU — Entrega Final):** PyTorch `DistributedDataParallel` (`gloo`/`nccl`) y aceleración GPU CUDA (`Proyecto/src/v3_ddp.py`), junto con notebook listo para Google Colab / Kaggle (`Proyecto/notebooks/colab_h1_h2_v3_gpu.ipynb`).

### 📊 Resumen de Resultados (i7-12700H + RTX 3050, `large`, $B=512$, 5 épocas, $R=5$)

| Versión | Tiempo [s] ($\mu \pm \sigma$) | Speedup vs. V1 | GFLOP/s |
| :--- | :---: | :---: | :---: |
| **V1 Secuencial (1 hilo CPU)** | $20.88 \pm 0.12$ | $1.00\times$ | 102.9 |
| **V2 Multiprocessing ($P=4$ CPU)** | $11.05 \pm 0.14$ | $1.89\times$ ($2.00\times$ en `small`/`medium`) | 194.5 |
| **V3-DDP `gloo` ($W=4$ CPU)** | $17.51 \pm 0.54$ | $1.19\times$ ($1.34\times$ en `medium`) | 122.8 |
| **V3-GPU CUDA (RTX 3050, $B=512$)** | **$0.854 \pm 0.002$** | **$24.44\times$** | **2,514.5** |
| **V3-GPU CUDA (RTX 3050, $B=2048$)** | **$0.704 \pm 0.001$** | **$29.24\times$** | **3,052.1** |

### 📂 Documentación y Reportes del Proyecto
- **Instrucciones de reproducibilidad:** [`Proyecto/README.md`](Proyecto/README.md)
- **Guía de scripts y defensa oral:** [`Proyecto/GUIA_PROYECTO.md`](Proyecto/GUIA_PROYECTO.md)
- **Reporte Hito 1 (Diseño Foster + Perfilado V1):** [`Proyecto/docs/H1_reporte.pdf`](Proyecto/docs/H1_reporte.pdf) ([`.tex`](Proyecto/docs/H1_reporte.tex))
- **Reporte Hito 2 (V2 Multiprocessing + Leyes):** [`Proyecto/docs/H2_reporte.pdf`](Proyecto/docs/H2_reporte.pdf) ([`.tex`](Proyecto/docs/H2_reporte.tex))
- **Reporte Final (V1–V3 + Roofline CPU/GPU):** [`Proyecto/docs/Reporte_Final.pdf`](Proyecto/docs/Reporte_Final.pdf) ([`.tex`](Proyecto/docs/Reporte_Final.tex))
- **Notebook Colab / Kaggle GPU:** [`Proyecto/notebooks/colab_h1_h2_v3_gpu.ipynb`](Proyecto/notebooks/colab_h1_h2_v3_gpu.ipynb)

---

## 📋 Convenciones y Flujo Git

- Rama `main` siempre funcional; trabajo en ramas de características/prácticas con Pull Request.
- Mensajes de commit descriptivos con contribución equitativa de todos los integrantes.
- Cada práctica se etiqueta al completarse mediante tags semánticos (ej. `git tag -a practica1 -m "Entrega Práctica 1"`).
