# Guía Completa del Proyecto Integrador (H1, H2 y Entrega Final)

Este documento resume **qué hace cada archivo**, **qué scripts ejecutar** en local y en Google Colab/Kaggle, **cómo compilar los tres reportes en LaTeX** y **cómo ejecutar y explicar la demostración en vivo (defensa oral)**.

---

## 1. Visión General de las Tres Versiones

| Versión | Hito | Archivo principal | Paradigma / Tecnología | Mejor Speedup medido |
| :--- | :---: | :--- | :--- | :---: |
| **V1** | H1 | `Proyecto/src/v1_sequential.py` | Secuencial puro (CPU 1 hilo estricto) | $1.00\times$ (y $6.88\times$ vs `DataLoader` PIL) |
| **V2** | H2 | `Proyecto/src/v2_multiprocessing.py` | Memoria compartida CPU (`torch.multiprocessing` + `share_memory_()`) | **$2.00\times$** ($P=4$, `194.5 GFLOP/s`) |
| **V3-DDP** | Final | `Proyecto/src/v3_ddp.py` (`--mode ddp`) | Distribuido PyTorch `DistributedDataParallel` (`gloo` / `nccl`) | **$1.34\times$** en CPU `gloo` (escalable a 2×T4 `nccl`) |
| **V3-GPU** | Final | `Proyecto/src/v3_ddp.py` (`--mode single_gpu`) | Aceleración GPU NVIDIA CUDA (RTX 3050 / Colab T4) | **$24.4\times$** ($B=512$) hasta **$29.2\times$** ($B=2048$, `3.05 TFLOP/s`) |

---

## 2. Mapa Detallado de Archivos (Qué Hace Cada Cosa)

### A. Código fuente (`Proyecto/src/`)
1. **`common.py`**: arquitecturas MLP (`small`, `medium`, `large`), carga de Fashion-MNIST (`dataloader` y `preloaded`), semillas y permutaciones deterministas, evaluación en prueba, cálculo analítico de FLOPs e intensidad aritmética para Roofline.
2. **`v1_sequential.py`**: línea base monohilo (`OMP/MKL/OPENBLAS/torch threads = 1`, verificación `CPU/Wall ≈ 0.99`), cronometraje por fases (`Datos`, `Forward`, `Backward`, `SGD`) y banderas `--cprofile` y `--torch-profiler`.
3. **`v2_multiprocessing.py`**: paralelismo de datos síncrono BSP en CPU con `share_memory_()`, búfer plano `shared_grads[P, N_params]` + `shared_reduced[N_params]` y reducción paralela *Reduce-Scatter* con 2 barreras (sin *locks*) que reproduce exactamente el gradiente de V1.
4. **`v3_ddp.py`**:
   - `--mode single_gpu`: entrenamiento en GPU CUDA con transferencia H2D separada, acumulación de pérdida en GPU, `torch.cuda.synchronize()` explícito y bandera `--measure-unsynced` para demostrar el error de medición asíncrona.
   - `--mode ddp`: entrenamiento distribuido real con `torch.distributed` + `DistributedDataParallel` (`gloo` en CPU/Windows o `nccl` en multi-GPU Kaggle 2×T4) con escalado exacto de pérdida ($W/B_{\text{global}}$) para equivalencia exacta con V1.

### B. Scripts de automatización y análisis (`Proyecto/scripts/`)
1. **`verify_equivalence.py`** *(Script estrella para la defensa en vivo)*: corre **V1, V2, V3-DDP y V3-GPU** en ~15 segundos y valida con `assert` la equivalencia numérica (`Train Loss`, `Test Accuracy` y speedup).
2. **`run_h1_profiling.py`**: benchmark H1 ($R=5$ + warm-up) + `cProfile` + `torch.profiler` → `results/h1/`.
3. **`run_h2_benchmark.py`**: verificación numérica + escalamiento fuerte ($P \in \{1,2,4,6,8\}$) + escalamiento débil ($N_P = 7500\cdot P$) → `results/h2/`.
4. **`run_v3_benchmark.py`**: verificación unificada de las 3 versiones + escalamiento fuerte V3-DDP (`gloo`) + barrido V3-GPU (RTX 3050) para $B \in \{256, 512, 1024, 2048\}$ con H2D y trampa sin `synchronize()` → `results/v3/`.
5. **`analyze_and_plot.py`**: genera las métricas y figuras de H1 y H2 (`results/h1/` y `results/h2/`).
6. **`analyze_final.py`**: unifica H1, H2 y V3 en tablas maestras y 4 figuras finales (`results/final/`):
   - `fig_final_v1_v2_v3_comparison.png`
   - `fig_final_v2_vs_v3ddp.png`
   - `fig_final_gpu_batch_scaling.png`
   - `fig_final_roofline_cpu_gpu.png` (Roofline unificado CPU + GPU)
7. **`colab_run_v3_ddp.py`**: benchmark listo para Google Colab (1×T4) o Kaggle (2×T4 NCCL).
8. **`run_all_local.ps1` / `run_all_local.sh`**: automatizan el flujo local de pruebas.

### C. Notebook para Google Colab / Kaggle (`Proyecto/notebooks/`)
- **`colab_h1_h2_v3_gpu.ipynb`**: 6 celdas listas para verificar `nvidia-smi`, probar V1/V2 y correr el benchmark V3 GPU/DDP en Colab o Kaggle.

### D. Reportes en LaTeX y PDF (`Proyecto/docs/`)
- **`H1_reporte.tex` / `H1_reporte.pdf`**: Avance 1 (diseño Foster + perfilado V1).
- **`H2_reporte.tex` / `H2_reporte.pdf`**: Avance 2 (V2 memoria compartida + Amdahl, Gustafson, Karp-Flatt y Roofline CPU).
- **`Reporte_Final.tex` / `Reporte_Final.pdf`**: **Entrega Final completa (V1, V2 y V3)** cumpliendo estrictamente las **8–12 cuartillas** y todas las secciones obligatorias de la rúbrica.

---

## 3. Comandos Rápidos para la Defensa Oral (Demo en Vivo)

Ejecuta desde la raíz del repositorio (`cp-6bm1-equipo06/`):

1. **Demostración en vivo de las 3 versiones + equivalencia numérica (~15 s):**
   ```powershell
   .\.venv\Scripts\python.exe Proyecto\scripts\verify_equivalence.py --arch small --epochs 3 --workers 4
   ```
2. **Demostración de aceleración masiva en GPU (`large`, $B=2048$, con trampa sin sync):**
   ```powershell
   .\.venv\Scripts\python.exe Proyecto\src\v3_ddp.py --mode single_gpu --arch large --epochs 5 --batch-size 2048 --measure-unsynced
   ```
3. **Demostración del cuello de botella de `DataLoader` (H1):**
   ```powershell
   .\.venv\Scripts\python.exe Proyecto\src\v1_sequential.py --arch small --epochs 2 --batch-size 256 --data-mode dataloader
   .\.venv\Scripts\python.exe Proyecto\src\v1_sequential.py --arch small --epochs 2 --batch-size 256 --data-mode preloaded
   ```

---

## 4. Puntos Clave para Preguntas Individuales en la Defensa

1. **¿Cómo comprobaron que V1, V2 y V3 dan los mismos resultados?**  
   Misma semilla (`seed=42`), misma permutación determinista por época y escalado exacto de pérdida (`sum / B_global` en V2; `sum * W / B_global` en V3-DDP). Resultado: `Test Acc` de `75.25%` (V1, V2, V3-DDP) y `75.24%` (V3-GPU) con $|\Delta\text{Loss}| \le 4.99 \times 10^{-5}$ (atribuible únicamente a no asociatividad de `float32`).
2. **¿Por qué V2 (memoria compartida) fue más rápido que V3-DDP (`gloo`) en el mismo CPU?**  
   V2 transfiere gradientes directamente en RAM compartida (`share_memory_()`) sin pasar por red, mientras que `gloo` en Windows usa sockets TCP *loopback* (sufriendo latencia de serialización e interacción Nagle/delayed-ACK en $W=2$). `DDP` brilla en multi-nodo o multi-GPU con **NCCL**.
3. **¿Por qué el speedup de V2 baja de $2.00\times$ ($P=4$) a $1.30\times$ ($P=8$)?**  
   La métrica de **Karp-Flatt $e(P)$** salta de $0.37$ a $0.74$ por: (i) latencia de 236 barreras IPC/época (`Comm/Sync` hasta `44.6%`), (ii) saturación de la caché L3 compartida de 24 MB y (iii) efecto *straggler* en los E-cores de la arquitectura híbrida Intel 12th Gen (6 P-cores + 8 E-cores).
4. **¿Qué demuestra el Modelo Roofline unificado CPU vs GPU?**  
   Con $B \ge 512$, el MLP `large` es altamente *compute-bound* ($I = 81.2$ a $152.9$ FLOP/B). V1 ya explotaba el 80.4% de 1 P-core (`102.9 GFLOP/s`), V2 rompe ese techo llegando a `194.5 GFLOP/s`, y V3-GPU (RTX 3050) salta a **`3,052 GFLOP/s`** (`55.5%` del techo sostenido FP32 de la GPU, **$29.2\times$** sobre V1) con apenas `17-19 ms` de transferencia H2D.
