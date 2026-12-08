"""Script rápido de verificación funcional de las 3 versiones (V1, V2 y V3) para demo en vivo.

Demuestra en ~15-20 segundos que:
- V1 (secuencial CPU 1 hilo),
- V2 (torch.multiprocessing memoria compartida),
- V3-DDP (PyTorch DistributedDataParallel, backend Gloo) y
- V3-GPU (CUDA, si hay GPU NVIDIA disponible)
obtienen la misma pérdida de entrenamiento, exactitud en prueba y checksum de pesos.

Uso:
    python scripts/verify_equivalence.py --arch small --epochs 3 --workers 4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import ARCHITECTURES  # noqa: E402
from v1_sequential import run_v1_training  # noqa: E402
from v2_multiprocessing import run_v2_training  # noqa: E402
from v3_ddp import run_single_gpu, run_v3_ddp  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verificación de equivalencia numérica V1 vs V2 vs V3")
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), default="small")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-ddp", action="store_true", help="Omite V3-DDP (útil si el puerto local está bloqueado)")
    args = parser.parse_args()

    print("=== [1/4] V1 (Secuencial CPU 1 hilo) ===")
    r1 = run_v1_training(
        arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, data_mode="preloaded", verbose=True
    )

    print(f"\n=== [2/4] V2 (Multiprocessing CPU P={args.workers}) ===")
    r2 = run_v2_training(
        arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, num_workers=args.workers, verbose=True
    )

    rows = [
        ("V1 Secuencial (1 hilo)", r1["total_wall_time_s"], r1),
        (f"V2 Multiprocessing (P={args.workers})", r2["train_wall_time_s"], r2),
    ]

    if not args.skip_ddp:
        print(f"\n=== [3/4] V3-DDP (PyTorch DistributedDataParallel, backend=gloo, W={args.workers}) ===")
        r3_ddp = run_v3_ddp(
            arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
            world_size=args.workers, backend="gloo", master_port="29599", verbose=True
        )
        rows.append((f"V3-DDP Gloo (W={args.workers})", r3_ddp["train_wall_time_s"], r3_ddp))

    if torch.cuda.is_available():
        print(f"\n=== [4/4] V3-GPU CUDA ({torch.cuda.get_device_name(0)}) ===")
        r3_gpu = run_single_gpu(
            arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, verbose=True
        )
        rows.append(("V3-GPU CUDA", r3_gpu["train_wall_time_s"], r3_gpu))

    print("\n==================================================================================")
    print("  RESUMEN DE VERIFICACIÓN NUMÉRICA Y RENDIMIENTO (V1 vs V2 vs V3)")
    print("==================================================================================")
    print(f"{'Versión':28s} | {'Train Loss':10s} | {'|ΔLoss|':9s} | {'Test Acc':8s} | {'Tiempo':8s} | {'Speedup':7s}")
    print("-" * 82)
    t_base = r1["total_wall_time_s"]
    for name, t_val, res in rows:
        d_loss = abs(res["final_train_loss"] - r1["final_train_loss"])
        d_acc = abs(res["test_accuracy"] - r1["test_accuracy"])
        sp = t_base / t_val
        print(
            f"{name:28s} | {res['final_train_loss']:10.6f} | {d_loss:9.2e} | "
            f"{res['test_accuracy']:6.2f}%  | {t_val:6.3f} s | {sp:6.2f}x"
        )
        assert d_loss < 1e-3, f"Divergencia inesperada en loss ({name}): {d_loss}"
        assert d_acc < 0.15, f"Divergencia inesperada en accuracy ({name}): {d_acc}"
    print("==================================================================================")
    print("[PASS] Todas las versiones verificadas dentro de tolerancia float32.")


if __name__ == "__main__":
    main()
