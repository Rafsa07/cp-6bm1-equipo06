# Ejecución automatizada completa (Windows PowerShell) desde la carpeta Proyecto/
# Uso: .\scripts\run_all_local.ps1

$ErrorActionPreference = "Stop"

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

$Python = "..\.venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

Write-Host "=== [1/4] Verificación rápida de equivalencia V1 vs V2 ===" -ForegroundColor Cyan
& $Python scripts\verify_equivalence.py --arch small --epochs 3 --workers 4

Write-Host "`n=== [2/4] Benchmark y perfilado H1 (V1 secuencial, R=5) ===" -ForegroundColor Cyan
& $Python scripts\run_h1_profiling.py --reps 5 --epochs 5 --batch-size 256

Write-Host "`n=== [3/4] Benchmark H2 (V1 vs V2 multiprocessing, R=5) ===" -ForegroundColor Cyan
& $Python scripts\run_h2_benchmark.py --reps 5 --epochs 5 --batch-size 512 --workers 1 2 4 6 8

Write-Host "`n=== [4/6] Benchmark V3 (PyTorch DDP + GPU CUDA, R=5) ===" -ForegroundColor Cyan
& $Python scripts\run_v3_benchmark.py --reps 5 --epochs 5 --batch-size 512 --workers 1 2 4 6 8

Write-Host "`n=== [5/6] Análisis de leyes H1/H2 (Amdahl, Gustafson, Karp-Flatt, Roofline) y gráficas ===" -ForegroundColor Cyan
& $Python scripts\analyze_and_plot.py

Write-Host "`n=== [6/6] Análisis unificado V1-V2-V3 y gráficas de Reporte Final ===" -ForegroundColor Cyan
& $Python scripts\analyze_final.py

Write-Host "`n[OK] Pipeline completo finalizado. Resultados en results/h1, results/h2, results/v3 y results/final." -ForegroundColor Green
