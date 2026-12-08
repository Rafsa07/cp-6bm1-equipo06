#!/usr/bin/env bash
# Ejecución automatizada completa (Linux / WSL2) desde la carpeta Proyecto/
# Uso: bash scripts/run_all_local.sh

set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PYTHON="../.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    PYTHON="python3"
fi

echo "=== [1/4] Verificación rápida de equivalencia V1 vs V2 ==="
"$PYTHON" scripts/verify_equivalence.py --arch small --epochs 3 --workers 4

echo ""
echo "=== [2/4] Benchmark y perfilado H1 (V1 secuencial, R=5) ==="
"$PYTHON" scripts/run_h1_profiling.py --reps 5 --epochs 5 --batch-size 256

echo ""
echo "=== [3/4] Benchmark H2 (V1 vs V2 multiprocessing, R=5) ==="
"$PYTHON" scripts/run_h2_benchmark.py --reps 5 --epochs 5 --batch-size 512 --workers 1 2 4 6 8

echo ""
echo "=== [4/6] Benchmark V3 (PyTorch DDP + GPU CUDA, R=5) ==="
"$PYTHON" scripts/run_v3_benchmark.py --reps 5 --epochs 5 --batch-size 512 --workers 1 2 4 6 8

echo ""
echo "=== [5/6] Análisis de leyes H1/H2 (Amdahl, Gustafson, Karp-Flatt, Roofline) y gráficas ==="
"$PYTHON" scripts/analyze_and_plot.py

echo ""
echo "=== [6/6] Análisis unificado V1-V2-V3 y gráficas de Reporte Final ==="
"$PYTHON" scripts/analyze_final.py

echo ""
echo "[OK] Pipeline completo finalizado. Resultados en results/h1, results/h2, results/v3 y results/final."
