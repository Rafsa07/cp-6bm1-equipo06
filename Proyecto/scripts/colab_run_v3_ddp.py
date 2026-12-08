"""Script autocontenido para ejecutar pruebas de V1, V2 y V3 (GPU / PyTorch DDP) en Google Colab o Kaggle.

Cómo usarlo en Google Colab / Kaggle:
    1. Sube la carpeta `Proyecto/` (o clona el repositorio del equipo).
    2. Activa aceleración por GPU (Entorno de ejecución -> Cambiar tipo de entorno -> GPU T4).
    3. Ejecuta:
        !python Proyecto/scripts/colab_run_v3_ddp.py --reps 5 --epochs 5 --batch-size 512

Detecta automáticamente cuántas GPUs CUDA hay:
- 1 GPU (Google Colab T4): compara V1 CPU vs V3 Single-GPU (CUDA) vs V3 DDP (Gloo 2 procesos CPU).
- >=2 GPUs (Kaggle 2x T4): compara V1 CPU vs V3 Single-GPU vs V3 DDP Multi-GPU (NCCL).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import get_hardware_info  # noqa: E402
from v1_sequential import run_v1_training  # noqa: E402
from v3_ddp import run_single_gpu, run_v3_ddp  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark en Google Colab / Kaggle (V1 vs V3 GPU/DDP)")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--archs", type=str, nargs="+", default=["small", "medium", "large"])
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results" / "v3_colab"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hw = get_hardware_info()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print("===============================================================")
    print("  BENCHMARK GOOGLE COLAB / KAGGLE — V1 (CPU) vs V3 (GPU / DDP) ")
    print("===============================================================")
    print(json.dumps(hw, indent=2, ensure_ascii=False))

    rows: List[Dict[str, Any]] = []

    for arch in args.archs:
        print(f"\n>>> Arquitectura: {arch} | B={args.batch_size} | epochs={args.epochs}")

        # 1. V1 CPU secuencial (referencia en la misma máquina)
        _ = run_v1_training(arch=arch, epochs=1, batch_size=args.batch_size, verbose=False)
        for r in range(1, args.reps + 1):
            res = run_v1_training(arch=arch, epochs=args.epochs, batch_size=args.batch_size, verbose=False)
            rows.append(
                {
                    "arch": arch,
                    "variant": "V1_CPU_1hilo",
                    "world_size": 1,
                    "rep": r,
                    "train_time_s": res["total_wall_time_s"],
                    "gflops_s": res["gflops_s"],
                    "test_accuracy": res["test_accuracy"],
                    "final_train_loss": res["final_train_loss"],
                }
            )

        # 2. V3 Single-GPU (CUDA) si hay GPU disponible
        if n_gpus >= 1:
            _ = run_single_gpu(arch=arch, epochs=1, batch_size=args.batch_size, verbose=False)
            for r in range(1, args.reps + 1):
                res = run_single_gpu(arch=arch, epochs=args.epochs, batch_size=args.batch_size, verbose=False)
                rows.append(
                    {
                        "arch": arch,
                        "variant": "V3_SingleGPU_CUDA",
                        "world_size": 1,
                        "rep": r,
                        "train_time_s": res["train_wall_time_s"],
                        "gflops_s": res["gflops_s"],
                        "test_accuracy": res["test_accuracy"],
                        "final_train_loss": res["final_train_loss"],
                    }
                )

        # 3. V3 PyTorch DDP Multi-GPU (NCCL en Kaggle 2x T4) o DDP-1GPU (Colab)
        if n_gpus >= 2:
            _ = run_v3_ddp(
                arch=arch, epochs=1, batch_size=args.batch_size, world_size=n_gpus, backend="nccl", verbose=False
            )
            for r in range(1, args.reps + 1):
                res = run_v3_ddp(
                    arch=arch, epochs=args.epochs, batch_size=args.batch_size, world_size=n_gpus, backend="nccl", verbose=False
                )
                rows.append(
                    {
                        "arch": arch,
                        "variant": f"V3_DDP_NCCL_{n_gpus}GPU",
                        "world_size": n_gpus,
                        "rep": r,
                        "train_time_s": res["train_wall_time_s"],
                        "gflops_s": res["gflops_s"],
                        "test_accuracy": res["test_accuracy"],
                        "final_train_loss": res["final_train_loss"],
                    }
                )
        elif n_gpus == 1:
            # Validación funcional de DDP con backend NCCL en 1 GPU (Colab)
            _ = run_v3_ddp(
                arch=arch, epochs=1, batch_size=args.batch_size, world_size=1, backend="nccl", verbose=False
            )
            for r in range(1, args.reps + 1):
                res = run_v3_ddp(
                    arch=arch, epochs=args.epochs, batch_size=args.batch_size, world_size=1, backend="nccl", verbose=False
                )
                rows.append(
                    {
                        "arch": arch,
                        "variant": "V3_DDP_NCCL_1GPU",
                        "world_size": 1,
                        "rep": r,
                        "train_time_s": res["train_wall_time_s"],
                        "gflops_s": res["gflops_s"],
                        "test_accuracy": res["test_accuracy"],
                        "final_train_loss": res["final_train_loss"],
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "v3_colab_raw.csv", index=False)

    summary = (
        df.groupby(["arch", "variant", "world_size"], sort=False)
        .agg(
            mean_s=("train_time_s", "mean"),
            std_s=("train_time_s", "std"),
            gflops_mean=("gflops_s", "mean"),
            acc_mean=("test_accuracy", "mean"),
            loss_mean=("final_train_loss", "mean"),
        )
        .reset_index()
    )
    v1_map = summary[summary["variant"] == "V1_CPU_1hilo"].set_index("arch")["mean_s"].to_dict()
    summary["speedup_vs_v1"] = [
        v1_map[a] / t for a, t in zip(summary["arch"], summary["mean_s"])
    ]
    summary.to_csv(out_dir / "v3_colab_summary.csv", index=False)

    print("\n--- Resumen V1 vs V3 (Colab / Kaggle) ---")
    print(summary.to_string(index=False))
    print(f"\n[OK] Resultados guardados en: {out_dir}")


if __name__ == "__main__":
    main()
