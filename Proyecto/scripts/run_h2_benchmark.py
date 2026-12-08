"""Script de benchmark automatizado para el Hito 2 (H2).

Evalúa V1 (secuencial 1 hilo) vs V2 (torch.multiprocessing con memoria compartida):
1. Verificación estricta de equivalencia numérica (loss, accuracy y checksum de pesos).
2. Escalamiento fuerte: variando número de procesos P en {1, 2, 4, 6, 8} sobre
   múltiples tamaños de problema (arquitecturas small, medium, large).
3. Escalamiento débil (Gustafson-Barsis): incrementando proporcionalmente el número de
   muestras N con el número de procesos P (N_p = 7500 * P para P en {1, 2, 4, 8}).
4. Protocolo experimental: 1 warm-up + R >= 5 repeticiones por punto.

Uso:
    python scripts/run_h2_benchmark.py --reps 5 --epochs 5 --workers 1 2 4 6 8
"""

from __future__ import annotations

import argparse
import json
import os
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
from v2_multiprocessing import run_v2_benchmark_reps, run_v2_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark H2 (V1 vs V2 multiprocessing)")
    parser.add_argument("--reps", type=int, default=5, help="Número de repeticiones válidas (R >= 5)")
    parser.add_argument("--epochs", type=int, default=5, help="Épocas por corrida")
    parser.add_argument("--batch-size", type=int, default=512, help="Mini-lote global B")
    parser.add_argument("--lr", type=float, default=0.01, help="Tasa de aprendizaje SGD")
    parser.add_argument("--seed", type=int, default=42, help="Semilla determinista")
    parser.add_argument(
        "--workers",
        type=int,
        nargs="+",
        default=[1, 2, 4, 6, 8],
        help="Lista de números de procesos P a evaluar",
    )
    parser.add_argument(
        "--archs",
        type=str,
        nargs="+",
        default=["small", "medium", "large"],
        help="Arquitecturas (tamaños de problema) a evaluar",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "h2"),
        help="Directorio de salida",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = get_hardware_info()

    print("===================================================================")
    print("  HITO 2 (H2) — BENCHMARK V1 (SECUENCIAL) vs V2 (MULTIPROCESSING)  ")
    print("===================================================================")
    print(f"CPU: {hw['cpu_model']} ({hw['logical_cores']} hilos lógicos)")
    print(f"Arquitecturas: {args.archs} | Procesos P: {args.workers} | B={args.batch_size} | R={args.reps}")

    # ------------------------------------------------------------------
    # 1. VERIFICACIÓN DE CORRECCIÓN (EQUIVALENCIA NUMÉRICA V1 vs V2)
    # ------------------------------------------------------------------
    print("\n>>> [1/3] Verificación de equivalencia numérica V1 vs V2 (small, B=256, 3 épocas)...")
    v1_check = run_v1_training(
        arch="small", epochs=3, batch_size=256, lr=args.lr, seed=args.seed, data_mode="preloaded", verbose=False
    )
    verification_records: List[Dict[str, Any]] = [
        {
            "version": "V1_sequential",
            "workers": 1,
            "final_train_loss": v1_check["final_train_loss"],
            "test_loss": v1_check["test_loss"],
            "test_accuracy": v1_check["test_accuracy"],
            "weight_checksum": v1_check["weight_checksum"],
            "abs_diff_loss": 0.0,
            "abs_diff_acc": 0.0,
            "abs_diff_checksum": 0.0,
        }
    ]
    for p in [2, 4, 8]:
        v2_check = run_v2_training(
            arch="small", epochs=3, batch_size=256, lr=args.lr, seed=args.seed, num_workers=p, verbose=False
        )
        rec = {
            "version": f"V2_mp_P{p}",
            "workers": p,
            "final_train_loss": v2_check["final_train_loss"],
            "test_loss": v2_check["test_loss"],
            "test_accuracy": v2_check["test_accuracy"],
            "weight_checksum": v2_check["weight_checksum"],
            "abs_diff_loss": abs(v2_check["final_train_loss"] - v1_check["final_train_loss"]),
            "abs_diff_acc": abs(v2_check["test_accuracy"] - v1_check["test_accuracy"]),
            "abs_diff_checksum": abs(v2_check["weight_checksum"] - v1_check["weight_checksum"]),
        }
        verification_records.append(rec)
        print(
            f"  V2 (P={p}): train_loss={rec['final_train_loss']:.6f} (|Δ|={rec['abs_diff_loss']:.2e}) | "
            f"test_acc={rec['test_accuracy']:.2f}% (|Δ|={rec['abs_diff_acc']:.2f}%) | "
            f"|Δchecksum|={rec['abs_diff_checksum']:.2e}"
        )

    pd.DataFrame(verification_records).to_csv(out_dir / "h2_verification.csv", index=False)

    # ------------------------------------------------------------------
    # 2. ESCALAMIENTO FUERTE (N=60,000 FIJO, VARIANDO P Y ARQUITECTURA)
    # ------------------------------------------------------------------
    print("\n>>> [2/3] Escalamiento fuerte (N=60,000 fijo, variando P y arquitectura)...")
    strong_rows: List[Dict[str, Any]] = []

    for arch in args.archs:
        print(f"\n--- Arquitectura: {arch} (B={args.batch_size}, epochs={args.epochs}) ---")
        # Línea base V1 (secuencial puro 1 hilo)
        _ = run_v1_training(
            arch=arch, epochs=1, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
            data_mode="preloaded", verbose=False
        )
        for r in range(1, args.reps + 1):
            res = run_v1_training(
                arch=arch, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                seed=args.seed, data_mode="preloaded", verbose=False
            )
            strong_rows.append(
                {
                    "arch": arch,
                    "version": "V1_sequential",
                    "workers": 1,
                    "n_params": res["n_params"],
                    "num_samples": res["num_samples"],
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "rep": r,
                    "train_time_s": res["total_wall_time_s"],
                    "spawn_overhead_s": 0.0,
                    "total_wall_time_s": res["total_wall_time_s"],
                    "mean_epoch_time_s": res["mean_epoch_time_s"],
                    "throughput_samples_s": res["throughput_samples_s"],
                    "gflops_s": res["gflops_s"],
                    "comm_sync_pct": 0.0,
                    "final_train_loss": res["final_train_loss"],
                    "test_accuracy": res["test_accuracy"],
                }
            )
        v1_mean = sum(
            row["train_time_s"]
            for row in strong_rows
            if row["arch"] == arch and row["version"] == "V1_sequential"
        ) / args.reps
        print(f"  [V1 secuencial] train_mean={v1_mean:.4f} s")

        # Versiones V2 variando P (pool persistente para calentamiento + R repeticiones)
        for p in args.workers:
            rep_results = run_v2_benchmark_reps(
                arch=arch,
                epochs=args.epochs,
                reps=args.reps,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                num_workers=p,
            )
            for res in rep_results:
                strong_rows.append(
                    {
                        "arch": arch,
                        "version": "V2_multiprocessing",
                        "workers": p,
                        "n_params": res["n_params"],
                        "num_samples": res["num_samples"],
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "rep": res["rep"],
                        "train_time_s": res["train_wall_time_s"],
                        "spawn_overhead_s": res["spawn_overhead_s"],
                        "total_wall_time_s": res["total_wall_time_s"],
                        "mean_epoch_time_s": res["mean_epoch_time_s"],
                        "throughput_samples_s": res["throughput_samples_s"],
                        "gflops_s": res["gflops_s"],
                        "comm_sync_pct": res["comm_sync_pct"],
                        "final_train_loss": res["final_train_loss"],
                        "test_accuracy": res["test_accuracy"],
                    }
                )
            v2_mean = sum(x["train_wall_time_s"] for x in rep_results) / args.reps
            comm_mean = sum(x["comm_sync_pct"] for x in rep_results) / args.reps
            sp = v1_mean / v2_mean
            eff = sp / p
            print(
                f"  [V2 P={p}] train_mean={v2_mean:.4f} s | Speedup={sp:.2f}x | "
                f"Eficiencia={eff*100:.1f}% | Comm/Sync={comm_mean:.1f}%"
            )

    df_strong = pd.DataFrame(strong_rows)
    df_strong.to_csv(out_dir / "h2_strong_raw.csv", index=False)

    # ------------------------------------------------------------------
    # 3. ESCALAMIENTO DÉBIL (GUSTAFSON-BARSIS: N PROPORCIONAL A P)
    # ------------------------------------------------------------------
    print("\n>>> [3/3] Escalamiento débil (Gustafson-Barsis: N_p = 7500 * P, arch=large)...")
    weak_rows: List[Dict[str, Any]] = []
    weak_ps = [p for p in [1, 2, 4, 8] if p <= max(args.workers)]
    base_n = 7500

    for p in weak_ps:
        n_p = base_n * p
        if p == 1:
            _ = run_v1_training(
                arch="large", epochs=1, batch_size=args.batch_size, lr=args.lr,
                seed=args.seed, data_mode="preloaded", num_samples=n_p, verbose=False
            )
            for r in range(1, args.reps + 1):
                res = run_v1_training(
                    arch="large", epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                    seed=args.seed, data_mode="preloaded", num_samples=n_p, verbose=False
                )
                weak_rows.append(
                    {
                        "arch": "large",
                        "version": "V1_sequential",
                        "workers": 1,
                        "num_samples": n_p,
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "rep": r,
                        "train_time_s": res["total_wall_time_s"],
                        "throughput_samples_s": (n_p * args.epochs) / res["total_wall_time_s"],
                        "gflops_s": res["gflops_s"],
                        "comm_sync_pct": 0.0,
                    }
                )
        else:
            rep_results = run_v2_benchmark_reps(
                arch="large",
                epochs=args.epochs,
                reps=args.reps,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                num_workers=p,
                num_samples=n_p,
            )
            for res in rep_results:
                weak_rows.append(
                    {
                        "arch": "large",
                        "version": "V2_multiprocessing",
                        "workers": p,
                        "num_samples": n_p,
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "rep": res["rep"],
                        "train_time_s": res["train_wall_time_s"],
                        "throughput_samples_s": res["throughput_samples_s"],
                        "gflops_s": res["gflops_s"],
                        "comm_sync_pct": res["comm_sync_pct"],
                    }
                )
        w_p = [x["train_time_s"] for x in weak_rows if x["workers"] == p]
        print(f"  [Weak P={p}, N={n_p}] train_mean={sum(w_p)/len(w_p):.4f} s")

    df_weak = pd.DataFrame(weak_rows)
    df_weak.to_csv(out_dir / "h2_weak_raw.csv", index=False)

    meta = {
        "hardware": hw,
        "config": vars(args),
    }
    with open(out_dir / "h2_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Resultados H2 guardados en: {out_dir}")


if __name__ == "__main__":
    main()
