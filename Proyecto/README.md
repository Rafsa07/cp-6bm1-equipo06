# Proyecto Integrador — Entrenamiento de un MLP con Paralelismo de Datos

> **Tema 2:** Entrenamiento de una red neuronal simple (MLP) con paralelismo de datos (`V1 Secuencial` $\to$ `V2 Multiprocessing` $\to$ `V3 PyTorch DDP / GPU CUDA`)  
> **Materia:** Cómputo Paralelo · Grupo 6BM1 · Semestre 27/1 · ESCOM-IPN  
> **Equipo 06:** Arguello Ruelas Israel · Guerra Salinas Edgar Rafael · Sánchez Rolón Pedro

---

## Estructura de `Proyecto/`

```text
Proyecto/
├── README.md                           # Instrucciones exactas de reproducibilidad (V1, V2, V3)
├── GUIA_PROYECTO.md                    # Resumen detallado de cada archivo, script y guión de defensa
├── requirements.txt                    # Dependencias del proyecto
├── data/FashionMNIST/                  # Conjunto de datos Fashion-MNIST (60k train / 10k test)
├── src/
│   ├── common.py                       # Arquitectura MLP (small/medium/large), carga de datos, FLOPs y Roofline
│   ├── v1_sequential.py                # V1: Secuencial puro (1 hilo CPU) + perfilado por fases, cProfile y torch.profiler
│   ├── v2_multiprocessing.py           # V2: Memoria compartida CPU (torch.multiprocessing + Reduce-Scatter BSP)
│   └── v3_ddp.py                       # V3: GPU CUDA (RTX 3050 / Colab T4) + PyTorch DDP (Gloo / NCCL)
├── scripts/
│   ├── verify_equivalence.py           # Demo en vivo: verifica equivalencia numérica V1 vs V2 vs V3-DDP vs V3-GPU
│   ├── run_h1_profiling.py             # Benchmark H1 (R=5 + warm-up) y perfilado profundo
│   ├── run_h2_benchmark.py             # Benchmark H2 (verificación + escalamiento fuerte y débil, R=5)
│   ├── run_v3_benchmark.py             # Benchmark V3 (verificación V1-V3 + DDP Gloo + GPU CUDA por batch size, R=5)
│   ├── analyze_and_plot.py             # Análisis y gráficas H1 y H2 (Amdahl, Gustafson, Karp-Flatt, Roofline CPU)
│   ├── analyze_final.py                # Análisis unificado V1-V2-V3 y Roofline CPU+GPU para Reporte Final
│   ├── colab_run_v3_ddp.py             # Benchmark automático V1 vs V3 (GPU / DDP) para Google Colab y Kaggle
│   ├── run_all_local.ps1               # Pipeline completo automatizado (Windows PowerShell)
│   └── run_all_local.sh                # Pipeline completo automatizado (Linux / WSL2)
├── notebooks/
│   └── colab_h1_h2_v3_gpu.ipynb        # Notebook listo para subir a Google Colab (T4) o Kaggle (2x T4)
├── results/
│   ├── h1/                             # CSVs, JSON de perfilado y figuras de H1
│   ├── h2/                             # CSVs, JSON de leyes y figuras de H2
│   ├── v3/                             # CSVs y metadatos de V3-DDP y V3-GPU (RTX 3050)
│   └── final/                          # Tablas maestras y figuras unificadas V1-V2-V3 (Reporte Final)
└── docs/
    ├── H1_reporte.tex / H1_reporte.pdf         # Reporte Hito 1 (10 págs.)
    ├── H2_reporte.tex / H2_reporte.pdf         # Reporte Hito 2 (11 págs.)
    └── Reporte_Final.tex / Reporte_Final.pdf   # Reporte Final completo V1-V3 (8-12 cuartillas)
```

---

## Requisitos e Instalación Local

Probado en **Intel Core i7-12700H** (14 núcleos / 20 hilos, 16 GB RAM) + **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB GDDR6, Driver 616.64, CUDA 12.6/13.4) con **Python 3.11.9**, **PyTorch 2.14.1+cu126**, **Torchvision 0.29.1+cu126**, **NumPy 2.4.6**, **Pandas 3.1.1**, **Matplotlib 3.11.2** y **SciPy 1.17.1**.

### Windows (PowerShell) — Con GPU NVIDIA (CUDA 12.6)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip.exe install numpy pandas matplotlib scipy
```
*(Si solo tienes CPU, reemplaza `cu126` por `cpu` en la URL de PyTorch).*

### Linux / WSL2
```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install numpy pandas matplotlib scipy
```

---

## Ejecución Reproducible

Desde la raíz del repositorio (`cp-6bm1-equipo06/`):

### 1. Verificación en vivo de las 3 versiones (V1, V2, V3-DDP, V3-GPU)
```powershell
.\.venv\Scripts\python.exe Proyecto\scripts\verify_equivalence.py --arch small --epochs 3 --workers 4
```

### 2. Hito 1 — Línea base secuencial y perfilado ($R = 5$)
```powershell
.\.venv\Scripts\python.exe Proyecto\scripts\run_h1_profiling.py --reps 5 --epochs 5 --batch-size 256
```

### 3. Hito 2 — Escalamiento fuerte y débil V1 vs V2 ($R = 5$)
```powershell
.\.venv\Scripts\python.exe Proyecto\scripts\run_h2_benchmark.py --reps 5 --epochs 5 --batch-size 512 --workers 1 2 4 6 8
```

### 4. Entrega Final — Benchmark V3 (PyTorch DDP + GPU CUDA, $R = 5$)
```powershell
.\.venv\Scripts\python.exe Proyecto\scripts\run_v3_benchmark.py --reps 5 --epochs 5 --batch-size 512 --workers 1 2 4 6 8
```

### 5. Análisis estadístico y generación de gráficas (H1, H2 y Final)
```powershell
.\.venv\Scripts\python.exe Proyecto\scripts\analyze_and_plot.py
.\.venv\Scripts\python.exe Proyecto\scripts\analyze_final.py
```

### 6. Ejecución en Google Colab / Kaggle (GPU Tesla T4 / 2× T4 NCCL)
Sube [colab_h1_h2_v3_gpu.ipynb](notebooks/colab_h1_h2_v3_gpu.ipynb) a Google Colab (**GPU T4**) o Kaggle (**GPU T4 x2**) y ejecuta todas las celdas, o corre por terminal:
```bash
python Proyecto/scripts/colab_run_v3_ddp.py --reps 5 --epochs 5 --batch-size 512 --archs small medium large
```

---

## Resumen de Resultados Finales (i7-12700H + RTX 3050, $B=512$, 5 épocas, $R = 5$)

| Arquitectura | Versión | Tiempo [s] ($\mu \pm \sigma$) | Speedup vs. V1 | GFLOP/s | Muestras/s |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`small`** (235k) | V1 Secuencial (1 hilo CPU) | $3.480 \pm 0.031$ | $1.00\times$ | 86.9 | 86,220 |
| **`small`** (235k) | V2 Multiprocessing ($P=4$) | $1.739 \pm 0.046$ | $2.00\times$ | 173.9 | 172,623 |
| **`small`** (235k) | V3-DDP `gloo` ($W=4$) | $5.751 \pm 0.063$ | $0.61\times$ | 52.6 | 52,168 |
| **`small`** (235k) | **V3-GPU CUDA (RTX 3050)** | **$0.483 \pm 0.013$** | **$7.21\times$** | **626.3** | **621,681** |
| **`medium`** (536k) | V1 Secuencial (1 hilo CPU) | $7.499 \pm 0.059$ | $1.00\times$ | 96.3 | 40,005 |
| **`medium`** (536k) | V2 Multiprocessing ($P=4$) | $3.758 \pm 0.124$ | $2.00\times$ | 192.4 | 79,902 |
| **`medium`** (536k) | V3-DDP `gloo` ($W=6$) | $5.598 \pm 0.319$ | $1.34\times$ | 129.4 | 53,721 |
| **`medium`** (536k) | **V3-GPU CUDA (RTX 3050)** | **$0.514 \pm 0.028$** | **$14.58\times$** | **1,407.4** | **584,405** |
| **`large`** (1.46M) | V1 Secuencial (1 hilo CPU) | $20.878 \pm 0.117$ | $1.00\times$ | 102.9 | 14,370 |
| **`large`** (1.46M) | V2 Multiprocessing ($P=4$) | $11.046 \pm 0.136$ | $1.89\times$ | 194.5 | 27,162 |
| **`large`** (1.46M) | V3-DDP `gloo` ($W=4$) | $17.511 \pm 0.538$ | $1.19\times$ | 122.8 | 17,145 |
| **`large`** (1.46M) | **V3-GPU CUDA (RTX 3050)** | **$0.854 \pm 0.002$** | **$24.44\times$** | **2,514.5** | **351,163** |
| **`large`** ($B=2048$) | **V3-GPU CUDA (RTX 3050)** | **$0.704 \pm 0.001$** | **$29.24\times$** | **3,052.1** | **426,236** |

---

## Compilación de Reportes LaTeX

Desde `Proyecto/docs/`:
```bash
pdflatex H1_reporte.tex && pdflatex H1_reporte.tex
pdflatex H2_reporte.tex && pdflatex H2_reporte.tex
pdflatex Reporte_Final.tex && pdflatex Reporte_Final.tex
```
