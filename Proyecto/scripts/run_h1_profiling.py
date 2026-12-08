"""Script de benchmark y perfilado automatizado para el Hito 1 (H1).

Ejecuta el protocolo experimental del curso:
- 1 corrida de calentamiento (warm-up, r=0) descartada.
- R >= 5 repeticiones válidas por configuración reportando promedio y desviación estándar.
- Perfilado de línea base V1 en dos modos de datos:
  1) `dataloader` (PIL/ToTensor bajo demanda — revela el cuello de botella de E/S y Python).
  2) `preloaded` (tensores normalizados en RAM — aísla el cómputo matricial puro).
- Barrido de tamaño del problema (arquitecturas small, medium, large) y batch sizes.
- Perfilado detallado de operadores con cProfile y torch.profiler.

Uso:
    python scripts/run_h1_profiling.py --reps 5 --epochs 5
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import get_hardware_info  # noqa: E402
from v1_sequential import run_v1_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark y perfilado H1 (V1 secuencial)")
    parser.add_argument("--reps", type=int, default=5, help="Número de repeticiones válidas (R >= 5)")
    parser.add_argument("--epochs", type=int, default=5, help="Épocas por corrida")
    parser.add_argument("--batch-size", type=int, default=256, help="Tamaño de mini-lote global")
    parser.add_argument("--lr", type=float, default=0.01, help="Tasa de aprendizaje SGD")
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "h1"),
        help="Directorio de salida para CSV/JSON",
    )
    parser.add_argument(
        "--only-profiler",
        action="store_true",
        help="Ejecuta solo cProfile y torch.profiler (conservando h1_raw.csv/h1_summary.csv)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Configuraciones a perfilar en H1:
    # 1) Comparativa DataLoader vs Preloaded sobre la arquitectura base (small)
    # 2) Escalamiento del tamaño del problema (small, medium, large) en modo preloaded
    configs = [
        {"arch": "small", "data_mode": "dataloader", "batch_size": args.batch_size},
        {"arch": "small", "data_mode": "preloaded", "batch_size": args.batch_size},
        {"arch": "medium", "data_mode": "preloaded", "batch_size": args.batch_size},
        {"arch": "large", "data_mode": "preloaded", "batch_size": args.batch_size},
    ]

    raw_rows: List[Dict[str, Any]] = []

    print("================================================================")
    print("  HITO 1 (H1) — BENCHMARK Y PERFILADO DE LÍNEA BASE (V1 CPU)    ")
    print("================================================================")
    hw = get_hardware_info()
    print(f"CPU: {hw['cpu_model']} ({hw['logical_cores']} hilos lógicos)")
    print(f"PyTorch {hw['torch_version']} | Python {hw['python_version']} | R={args.reps} (+1 warm-up)")

    if not args.only_profiler:
        for cfg in configs:
            arch = cfg["arch"]
            mode = cfg["data_mode"]
            bs = cfg["batch_size"]
            print(f"\n>>> Configuración: arch={arch}, data_mode={mode}, B={bs}, epochs={args.epochs}", flush=True)

            # Corrida r=0: calentamiento (warm-up) descartada
            print("  [r=0 warm-up] ejecutando...", flush=True)
            _ = run_v1_training(
                arch=arch,
                epochs=1,
                batch_size=bs,
                lr=args.lr,
                seed=args.seed,
                data_mode=mode,
                verbose=False,
            )

            # R repeticiones válidas
            for r in range(1, args.reps + 1):
                res = run_v1_training(
                    arch=arch,
                    epochs=args.epochs,
                    batch_size=bs,
                    lr=args.lr,
                    seed=args.seed,
                    data_mode=mode,
                    verbose=False,
                )
                row = {
                    "arch": arch,
                    "data_mode": mode,
                    "n_params": res["n_params"],
                    "num_samples": res["num_samples"],
                    "batch_size": bs,
                    "epochs": args.epochs,
                    "rep": r,
                    "total_wall_time_s": res["total_wall_time_s"],
                    "mean_epoch_time_s": res["mean_epoch_time_s"],
                    "total_cpu_time_s": res["total_cpu_time_s"],
                    "cpu_over_wall": res["cpu_over_wall"],
                    "throughput_samples_s": res["throughput_samples_s"],
                    "gflops_s": res["gflops_s"],
                    "data_time_s": res["phase_totals_s"]["data"],
                    "forward_time_s": res["phase_totals_s"]["forward"],
                    "backward_time_s": res["phase_totals_s"]["backward"],
                    "optimizer_time_s": res["phase_totals_s"]["optimizer"],
                    "other_time_s": res["phase_totals_s"]["other"],
                    "data_pct": res["phase_pct"]["data"],
                    "forward_pct": res["phase_pct"]["forward"],
                    "backward_pct": res["phase_pct"]["backward"],
                    "optimizer_pct": res["phase_pct"]["optimizer"],
                    "final_train_loss": res["final_train_loss"],
                    "test_loss": res["test_loss"],
                    "test_accuracy": res["test_accuracy"],
                    "weight_checksum": res["weight_checksum"],
                }
                raw_rows.append(row)
                print(
                    f"  [r={r}/{args.reps}] wall={row['total_wall_time_s']:.4f}s "
                    f"(ep={row['mean_epoch_time_s']:.4f}s) | CPU/Wall={row['cpu_over_wall']:.2f} | "
                    f"GFLOP/s={row['gflops_s']:.2f} | Datos={row['data_pct']:.1f}% | "
                    f"Fwd={row['forward_pct']:.1f}% | Bwd={row['backward_pct']:.1f}% | "
                    f"Opt={row['optimizer_pct']:.1f}% | Acc={row['test_accuracy']:.2f}%",
                    flush=True,
                )

        df_raw = pd.DataFrame(raw_rows)
        df_raw.to_csv(out_dir / "h1_raw.csv", index=False)

        # Resumen estadístico (media y desviación estándar muestral)
        summary = (
            df_raw.groupby(["arch", "data_mode", "n_params", "batch_size", "epochs"], sort=False)
            .agg(
                wall_mean_s=("total_wall_time_s", "mean"),
                wall_std_s=("total_wall_time_s", "std"),
                epoch_mean_s=("mean_epoch_time_s", "mean"),
                epoch_std_s=("mean_epoch_time_s", "std"),
                cpu_over_wall_mean=("cpu_over_wall", "mean"),
                gflops_mean=("gflops_s", "mean"),
                gflops_std=("gflops_s", "std"),
                throughput_mean=("throughput_samples_s", "mean"),
                data_pct_mean=("data_pct", "mean"),
                forward_pct_mean=("forward_pct", "mean"),
                backward_pct_mean=("backward_pct", "mean"),
                optimizer_pct_mean=("optimizer_pct", "mean"),
                train_loss=("final_train_loss", "mean"),
                test_loss=("test_loss", "mean"),
                test_acc=("test_accuracy", "mean"),
            )
            .reset_index()
        )
        summary["cv_pct"] = 100.0 * summary["wall_std_s"] / summary["wall_mean_s"]
        summary.to_csv(out_dir / "h1_summary.csv", index=False)

        print("\n--- Resumen Estadístico H1 (Media ± Desv. Est.) ---", flush=True)
        print(summary.to_string(index=False), flush=True)

    # Perfilado profundo (cProfile + torch.profiler) para small/dataloader y large/preloaded
    print("\n>>> Ejecutando perfilado profundo (cProfile + torch.profiler)...", flush=True)
    profiler_reports: Dict[str, Any] = {"hardware": hw}

    for tag, arch, mode in [
        ("small_dataloader", "small", "dataloader"),
        ("small_preloaded", "small", "preloaded"),
        ("large_preloaded", "large", "preloaded"),
    ]:
        pr = cProfile.Profile()
        pr.enable()
        prof_res = run_v1_training(
            arch=arch,
            epochs=1,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            data_mode=mode,
            enable_torch_profiler=True,
            verbose=False,
        )
        pr.disable()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("cumtime").print_stats(15)
        profiler_reports[tag] = {
            "arch": arch,
            "data_mode": mode,
            "phase_pct": prof_res["phase_pct"],
            "torch_profiler_table": prof_res["torch_profiler_table"],
            "cprofile_top15": s.getvalue(),
        }

    with open(out_dir / "h1_profiler_details.json", "w", encoding="utf-8") as f:
        json.dump(profiler_reports, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Resultados H1 guardados en: {out_dir}")


if __name__ == "__main__":
    main()
