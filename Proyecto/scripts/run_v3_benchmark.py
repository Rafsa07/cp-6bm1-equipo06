"""Benchmark completo de la versión V3 (PyTorch DDP + GPU CUDA) para Entrega Final.

Ejecuta el protocolo experimental riguroso (warm-up + R=5 repeticiones):
1. Verificación de equivalencia numérica de las 3 versiones:
   V1 (CPU 1 hilo) vs V2 (Multiprocessing P=4) vs V3-DDP (Gloo W=4) vs V3-GPU (CUDA).
2. Escalamiento fuerte de V3-DDP (PyTorch DistributedDataParallel, backend Gloo)
   para W en {1, 2, 4, 6, 8} sobre small, medium y large (B=512, 5 épocas, R=5).
3. Benchmark V3-GPU (CUDA sobre GPU NVIDIA local o Colab/Kaggle) variando arquitectura
   (small, medium, large) y tamaño de mini-lote B en {256, 512, 1024, 2048},
   midiendo tiempo de entrenamiento sincronizado, transferencia H2D y trampa sin sync.

Uso:
    python scripts/run_v3_benchmark.py --reps 5 --epochs 5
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
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import get_hardware_info  # noqa: E402
from v1_sequential import run_v1_training  # noqa: E402
from v2_multiprocessing import run_v2_training  # noqa: E402
from v3_ddp import run_single_gpu, run_v3_ddp, run_v3_ddp_benchmark_reps  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark V3 (PyTorch DDP + GPU CUDA) — Entrega Final")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    parser.add_argument("--archs", type=str, nargs="+", default=["small", "medium", "large"])
    parser.add_argument("--gpu-batches", type=int, nargs="+", default=[256, 512, 1024, 2048])
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results" / "v3"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = get_hardware_info()

    print("===================================================================")
    print("  ENTREGA FINAL — BENCHMARK V3 (PyTorch DDP + GPU CUDA)            ")
    print("===================================================================", flush=True)
    print(f"CPU: {hw['cpu_model']} ({hw['logical_cores']} hilos)")
    print(f"GPU: {hw['cuda_device_name']} (CUDA disponible={hw['cuda_available']})")
    print(f"PyTorch {hw['torch_version']} | R={args.reps} (+warm-up)", flush=True)

    # ------------------------------------------------------------------
    # 1. VERIFICACIÓN DE EQUIVALENCIA NUMÉRICA (V1 vs V2 vs V3-DDP vs V3-GPU)
    # ------------------------------------------------------------------
    print("\n>>> [1/3] Verificación de equivalencia numérica de las 3 versiones (small, B=256, 3 épocas)...", flush=True)
    r_v1 = run_v1_training(
        arch="small", epochs=3, batch_size=256, lr=args.lr, seed=args.seed, data_mode="preloaded", verbose=False
    )
    r_v2 = run_v2_training(
        arch="small", epochs=3, batch_size=256, lr=args.lr, seed=args.seed, num_workers=4, verbose=False
    )
    r_ddp = run_v3_ddp(
        arch="small", epochs=3, batch_size=256, lr=args.lr, seed=args.seed, world_size=4, backend="gloo",
        master_port="29521", verbose=False
    )

    verif_rows: List[Dict[str, Any]] = []
    candidates = [
        ("V1_sequential", 1, r_v1),
        ("V2_multiprocessing_P4", 4, r_v2),
        ("V3_DDP_gloo_W4", 4, r_ddp),
    ]
    if torch.cuda.is_available():
        r_gpu = run_single_gpu(
            arch="small", epochs=3, batch_size=256, lr=args.lr, seed=args.seed, verbose=False
        )
        candidates.append(("V3_GPU_CUDA", 1, r_gpu))

    for label, w, res in candidates:
        row = {
            "version": label,
            "workers": w,
            "final_train_loss": res["final_train_loss"],
            "test_loss": res["test_loss"],
            "test_accuracy": res["test_accuracy"],
            "weight_checksum": res["weight_checksum"],
            "abs_diff_loss": abs(res["final_train_loss"] - r_v1["final_train_loss"]),
            "abs_diff_acc": abs(res["test_accuracy"] - r_v1["test_accuracy"]),
            "abs_diff_checksum": abs(res["weight_checksum"] - r_v1["weight_checksum"]),
        }
        verif_rows.append(row)
        print(
            f"  {label:22s}: loss={row['final_train_loss']:.6f} (|Δ|={row['abs_diff_loss']:.2e}) | "
            f"test_acc={row['test_accuracy']:.2f}% (|Δ|={row['abs_diff_acc']:.2f}%) | "
            f"chk={row['weight_checksum']:.4f}",
            flush=True,
        )

    pd.DataFrame(verif_rows).to_csv(out_dir / "v3_verification_all.csv", index=False)

    # ------------------------------------------------------------------
    # 2. ESCALAMIENTO FUERTE DE V3-DDP (gloo) PARA COMPARAR CONTRA V2
    # ------------------------------------------------------------------
    print("\n>>> [2/3] Escalamiento fuerte V3-DDP (PyTorch DistributedDataParallel, backend=gloo, B=512)...", flush=True)
    ddp_rows: List[Dict[str, Any]] = []
    port_num = 29530

    # Cargar referencia V1 de H2 si existe, o medirla si no
    h2_strong_path = PROJECT_ROOT / "results" / "h2" / "h2_strong_summary.csv"
    v1_ref_map: Dict[str, float] = {}
    if h2_strong_path.exists():
        df_h2 = pd.read_csv(h2_strong_path)
        v1_ref_map = (
            df_h2[df_h2["version"] == "V1_sequential"]
            .set_index("arch")["train_mean_s"]
            .to_dict()
        )

    for arch in args.archs:
        print(f"\n--- V3-DDP Arquitectura: {arch} (B={args.batch_size}, epochs={args.epochs}) ---", flush=True)
        if arch not in v1_ref_map:
            _ = run_v1_training(arch=arch, epochs=1, batch_size=args.batch_size, verbose=False)
            ts = [
                run_v1_training(arch=arch, epochs=args.epochs, batch_size=args.batch_size, verbose=False)["total_wall_time_s"]
                for _ in range(args.reps)
            ]
            v1_ref_map[arch] = sum(ts) / len(ts)

        for w in args.workers:
            port_num += 1
            rep_results = run_v3_ddp_benchmark_reps(
                arch=arch,
                epochs=args.epochs,
                reps=args.reps,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                world_size=w,
                backend="gloo",
                master_port=str(port_num),
                verbose=False,
            )
            for res in rep_results:
                ddp_rows.append(
                    {
                        "arch": arch,
                        "version": "V3_DDP_gloo",
                        "workers": w,
                        "n_params": res["n_params"],
                        "num_samples": res["num_samples"],
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "rep": res["rep"],
                        "train_time_s": res["train_wall_time_s"],
                        "init_overhead_s": res["init_overhead_s"],
                        "total_wall_time_s": res["total_wall_time_s"],
                        "throughput_samples_s": res["throughput_samples_s"],
                        "gflops_s": res["gflops_s"],
                        "final_train_loss": res["final_train_loss"],
                        "test_accuracy": res["test_accuracy"],
                    }
                )
            mean_t = sum(x["train_wall_time_s"] for x in rep_results) / args.reps
            sp = v1_ref_map[arch] / mean_t
            eff = sp / w
            print(
                f"  [V3-DDP W={w}] train_mean={mean_t:.4f} s | Speedup vs V1={sp:.2f}x | Eficiencia={eff*100:.1f}%",
                flush=True,
            )

    pd.DataFrame(ddp_rows).to_csv(out_dir / "v3_ddp_strong_raw.csv", index=False)

    # ------------------------------------------------------------------
    # 3. BENCHMARK V3-GPU (CUDA) VARIANDO ARQUITECTURA Y BATCH SIZE
    # ------------------------------------------------------------------
    gpu_rows: List[Dict[str, Any]] = []
    if torch.cuda.is_available():
        print(f"\n>>> [3/3] Benchmark V3-GPU CUDA ({torch.cuda.get_device_name(0)}) variando arquitectura y B...", flush=True)
        for arch in args.archs:
            for bs in args.gpu_batches:
                # Warm-up CUDA completo (1 época)
                _ = run_single_gpu(
                    arch=arch, epochs=1, batch_size=bs, lr=args.lr, seed=args.seed, verbose=False
                )
                for r in range(1, args.reps + 1):
                    res = run_single_gpu(
                        arch=arch,
                        epochs=args.epochs,
                        batch_size=bs,
                        lr=args.lr,
                        seed=args.seed,
                        measure_unsynced=(r == 1),
                        verbose=False,
                    )
                    gpu_rows.append(
                        {
                            "arch": arch,
                            "version": "V3_GPU_CUDA",
                            "device_name": res["device_name"],
                            "n_params": res["n_params"],
                            "num_samples": res["num_samples"],
                            "batch_size": bs,
                            "epochs": args.epochs,
                            "rep": r,
                            "train_time_s": res["train_wall_time_s"],
                            "h2d_time_s": res["h2d_time_s"],
                            "unsynced_fake_time_s": res["unsynced_fake_time_s"],
                            "mean_epoch_time_s": res["mean_epoch_time_s"],
                            "throughput_samples_s": res["throughput_samples_s"],
                            "gflops_s": res["gflops_s"],
                            "final_train_loss": res["final_train_loss"],
                            "test_accuracy": res["test_accuracy"],
                        }
                    )
                sub_g = [x for x in gpu_rows if x["arch"] == arch and x["batch_size"] == bs]
                mean_g = sum(x["train_time_s"] for x in sub_g) / len(sub_g)
                mean_gf = sum(x["gflops_s"] for x in sub_g) / len(sub_g)
                h2d_m = sum(x["h2d_time_s"] for x in sub_g) / len(sub_g)
                fake_t = sub_g[0]["unsynced_fake_time_s"]
                sp_v1 = v1_ref_map[arch] / mean_g if bs == args.batch_size else float("nan")
                sp_str = f" | Speedup vs V1(B=512)={sp_v1:.1f}x" if bs == args.batch_size else ""
                print(
                    f"  [V3-GPU {arch:6s} B={bs:4d}] train={mean_g:.4f}s (H2D={h2d_m:.4f}s, sin_sync={fake_t:.4f}s) | "
                    f"GFLOP/s={mean_gf:.1f}{sp_str}",
                    flush=True,
                )

        # Referencia V1 CPU para B en {256, 1024, 2048} en 'large' para comparación exacta por batch size
        print("\n>>> Midiendo referencia V1 CPU por batch size en 'large'...", flush=True)
        for bs in args.gpu_batches:
            _ = run_v1_training(arch="large", epochs=1, batch_size=bs, verbose=False)
            for r in range(1, args.reps + 1):
                res = run_v1_training(arch="large", epochs=args.epochs, batch_size=bs, verbose=False)
                gpu_rows.append(
                    {
                        "arch": "large",
                        "version": "V1_CPU_ref",
                        "device_name": str(hw["cpu_model"]),
                        "n_params": res["n_params"],
                        "num_samples": res["num_samples"],
                        "batch_size": bs,
                        "epochs": args.epochs,
                        "rep": r,
                        "train_time_s": res["total_wall_time_s"],
                        "h2d_time_s": 0.0,
                        "unsynced_fake_time_s": None,
                        "mean_epoch_time_s": res["mean_epoch_time_s"],
                        "throughput_samples_s": res["throughput_samples_s"],
                        "gflops_s": res["gflops_s"],
                        "final_train_loss": res["final_train_loss"],
                        "test_accuracy": res["test_accuracy"],
                    }
                )
            sub_c = [x for x in gpu_rows if x["version"] == "V1_CPU_ref" and x["batch_size"] == bs]
            sub_g = [x for x in gpu_rows if x["version"] == "V3_GPU_CUDA" and x["arch"] == "large" and x["batch_size"] == bs]
            mc = sum(x["train_time_s"] for x in sub_c) / len(sub_c)
            mg = sum(x["train_time_s"] for x in sub_g) / len(sub_g)
            print(f"  [large B={bs:4d}] V1_CPU={mc:.4f}s vs V3_GPU={mg:.4f}s -> Speedup={mc/mg:.1f}x", flush=True)

        pd.DataFrame(gpu_rows).to_csv(out_dir / "v3_gpu_raw.csv", index=False)
    else:
        print("\n[AVISO] CUDA no disponible; omitiendo benchmark V3-GPU local.", flush=True)

    with open(out_dir / "v3_metadata.json", "w", encoding="utf-8") as f:
        json.dump({"hardware": hw, "config": vars(args)}, f, indent=2, ensure_ascii=False)

    print(f"\n[OK] Resultados V3 guardados en: {out_dir}", flush=True)


if __name__ == "__main__":
    main()

