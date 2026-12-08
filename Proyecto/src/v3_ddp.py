"""V3 — Entrenamiento Acelerado en GPU (CUDA) y Distribuido con PyTorch DDP.

Implementa dos modalidades complementarias bajo el patrón de Paralelismo de Datos:
1. V3-GPU (CUDA): entrenamiento masivamente paralelo en acelerador gráfico NVIDIA
   (RTX 3050 local / Tesla T4 en Colab) con sincronización explícita `torch.cuda.synchronize()`
   para garantizar mediciones exactas y comparación contra medición asíncrona errónea.
2. V3-DDP (`torch.nn.parallel.DistributedDataParallel`): paralelismo de datos distribuido
   con All-Reduce colectivo gestionado por PyTorch (`nccl` en multi-GPU Kaggle 2xT4 o `gloo`
   en CPU/Windows), solapando comunicación de gradientes con retropropagación (bucket overlap).

Ambas modalidades preservan equivalencia matemática exacta frente a V1 y V2 mediante
semillas deterministas, permutación por época idéntica y escalado exacto de pérdida.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    ARCHITECTURES,
    build_model,
    compute_mlp_flops_per_sample,
    count_parameters,
    enforce_single_thread,
    evaluate_model,
    get_epoch_permutation,
    get_hardware_info,
    load_fashion_mnist_tensors,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_single_gpu(
    arch: str = "small",
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 0.01,
    seed: int = 42,
    num_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
    measure_unsynced: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Ejecuta entrenamiento V3 en GPU CUDA con sincronización explícita y equivalencia exacta con V1."""
    if not torch.cuda.is_available():
        raise RuntimeError("No se detectó GPU CUDA disponible para modo single_gpu.")

    device = torch.device("cuda:0")
    x_train, y_train, x_test, y_test = load_fashion_mnist_tensors(
        data_dir=data_dir, num_samples=num_samples
    )
    n_train = int(x_train.shape[0])

    # Transferencia Host -> Device (H2D) cronometrada explícitamente fuera del bucle de entrenamiento
    _sync_device(device)
    t_h2d_start = time.perf_counter()
    x_train_gpu = x_train.to(device, non_blocking=False)
    y_train_gpu = y_train.to(device, non_blocking=False)
    _sync_device(device)
    h2d_time = time.perf_counter() - t_h2d_start

    # Permutaciones idénticas a V1/V2 pre-generadas en CPU y transferidas a VRAM
    perms_gpu = [
        get_epoch_permutation(n_train, seed=seed, epoch=e).to(device)
        for e in range(epochs)
    ]
    _sync_device(device)

    model = build_model(arch=arch, seed=seed).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr)

    # Calentamiento breve de kernels cuBLAS / cuDNN antes de cronometrar
    with torch.no_grad():
        _ = model(x_train_gpu[: min(batch_size, n_train)])
    _sync_device(device)

    epoch_records: List[Dict[str, float]] = []
    _sync_device(device)
    wall_start = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        _sync_device(device)
        ep_start = time.perf_counter()
        perm = perms_gpu[epoch]

        running_loss = torch.zeros(1, device=device)
        n_batches = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train_gpu[idx]
            yb = y_train_gpu[idx]

            optimizer.zero_grad(set_to_none=True)
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            # Acumulación en GPU (evita sincronización implícita D2H de .item() en cada lote)
            running_loss += loss.detach()
            n_batches += 1

        _sync_device(device)
        ep_time = time.perf_counter() - ep_start
        ep_loss = float(running_loss.item()) / max(n_batches, 1)
        epoch_records.append(
            {
                "epoch": epoch + 1,
                "loss": ep_loss,
                "epoch_time_s": ep_time,
            }
        )
        if verbose:
            print(
                f"[V3 GPU] Época [{epoch + 1}/{epochs}] - "
                f"Loss: {ep_loss:.6f} - Tiempo: {ep_time:.4f} s"
            )

    _sync_device(device)
    train_wall_time = time.perf_counter() - wall_start

    # Opcional: demostrar la trampa de medición asíncrona SIN torch.cuda.synchronize()
    unsynced_time_s = None
    if measure_unsynced:
        m_tmp = build_model(arch=arch, seed=seed).to(device)
        opt_tmp = optim.SGD(m_tmp.parameters(), lr=lr)
        _sync_device(device)
        t_u0 = time.perf_counter()
        for epoch in range(epochs):
            perm = perms_gpu[epoch]
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                opt_tmp.zero_grad(set_to_none=True)
                loss_u = criterion(m_tmp(x_train_gpu[idx]), y_train_gpu[idx])
                loss_u.backward()
                opt_tmp.step()
        # ¡SIN synchronize(): solo mide el encolamiento de kernels en CPU!
        unsynced_time_s = time.perf_counter() - t_u0
        _sync_device(device)

    test_loss, test_acc = evaluate_model(model, x_test, y_test, device=device)
    weight_checksum = sum(p.detach().cpu().double().sum().item() for p in model.parameters())

    flops_info = compute_mlp_flops_per_sample(arch)
    total_flops = flops_info["total_flops_per_sample"] * n_train * epochs
    gflops_s = total_flops / (train_wall_time * 1e9) if train_wall_time > 0 else 0.0

    if verbose:
        print(
            f"=== V3 GPU ({torch.cuda.get_device_name(0)}): Train={train_wall_time:.4f} s "
            f"(H2D={h2d_time:.4f} s) | GFLOP/s={gflops_s:.2f} | Test Loss={test_loss:.4f} | "
            f"Test Acc={test_acc:.2f}% ==="
        )

    return {
        "version": "V3_gpu_cuda",
        "backend": "cuda",
        "device_name": torch.cuda.get_device_name(0),
        "world_size": 1,
        "arch": arch,
        "n_params": count_parameters(model),
        "num_samples": n_train,
        "batch_size": batch_size,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "h2d_time_s": h2d_time,
        "train_wall_time_s": train_wall_time,
        "unsynced_fake_time_s": unsynced_time_s,
        "mean_epoch_time_s": train_wall_time / epochs,
        "throughput_samples_s": (n_train * epochs) / train_wall_time,
        "gflops_s": gflops_s,
        "final_train_loss": epoch_records[-1]["loss"],
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "weight_checksum": weight_checksum,
        "epoch_records": epoch_records,
    }


def _ddp_worker_reps(
    rank: int,
    world_size: int,
    backend: str,
    arch: str,
    epochs: int,
    reps: int,
    batch_size: int,
    lr: float,
    seed: int,
    num_samples: Optional[int],
    data_dir: Optional[str],
    master_port: str,
    result_queue: Any,
    verbose: bool,
) -> None:
    """Worker PyTorch DDP que ejecuta 1 calentamiento + R repeticiones con equivalencia exacta."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    os.environ["GLOO_SOCKET_IFNAME"] = os.environ.get("GLOO_SOCKET_IFNAME", "")

    if backend == "gloo":
        enforce_single_thread()

    # En Windows, usar init_method explícito tcp://127.0.0.1:<port> garantiza estabilidad
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )

    try:
        use_cuda = backend == "nccl" and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(rank)
            device = torch.device(f"cuda:{rank}")
        else:
            device = torch.device("cpu")

        x_train, y_train, x_test, y_test = load_fashion_mnist_tensors(
            data_dir=data_dir, num_samples=num_samples
        )
        n_train = int(x_train.shape[0])
        if use_cuda:
            x_train = x_train.to(device)
            y_train = y_train.to(device)

        perms = [get_epoch_permutation(n_train, seed=seed, epoch=e) for e in range(epochs)]
        if use_cuda:
            perms = [p.to(device) for p in perms]

        dist.barrier()
        rep_outputs: List[Dict[str, Any]] = []

        # r=0: calentamiento (1 época descartada); r=1..reps: mediciones válidas
        for rep_idx in range(0, reps + 1):
            n_ep = 1 if rep_idx == 0 else epochs
            base_model = build_model(arch=arch, seed=seed).to(device)
            if use_cuda:
                ddp_model = DDP(base_model, device_ids=[rank], output_device=rank)
            else:
                ddp_model = DDP(base_model)

            criterion_sum = nn.CrossEntropyLoss(reduction="sum")
            optimizer = optim.SGD(ddp_model.parameters(), lr=lr)

            dist.barrier()
            _sync_device(device)
            wall_start = time.perf_counter()

            epoch_records: List[Dict[str, float]] = []
            for epoch in range(n_ep):
                ddp_model.train()
                dist.barrier()
                _sync_device(device)
                ep_start = time.perf_counter()

                perm = perms[epoch]
                running_loss = 0.0
                n_batches = 0

                for start in range(0, n_train, batch_size):
                    end = min(start + batch_size, n_train)
                    global_b = end - start
                    batch_idx = perm[start:end]

                    base = global_b // world_size
                    rem = global_b % world_size
                    local_start = rank * base + min(rank, rem)
                    local_end = local_start + base + (1 if rank < rem else 0)
                    local_n = local_end - local_start

                    optimizer.zero_grad(set_to_none=True)
                    if local_n > 0:
                        sub_idx = batch_idx[local_start:local_end]
                        xb = x_train[sub_idx]
                        yb = y_train[sub_idx]
                        outputs = ddp_model(xb)
                        # DDP promedia (divide por world_size) los gradientes en el All-Reduce:
                        # multiplicar por world_size/global_b hace que el gradiente global sea
                        # exactamente (1/global_b) * sum_{i in B_global} grad(l_i), idéntico a V1.
                        loss_sum = criterion_sum(outputs, yb)
                        loss_for_ddp = loss_sum * (float(world_size) / float(global_b))
                        local_loss_val = float(loss_sum.item()) / float(global_b)
                    else:
                        # Caso extremo: si global_b < world_size, mantener grafo válido para All-Reduce
                        dummy = sum(p.sum() * 0.0 for p in ddp_model.parameters())
                        loss_for_ddp = dummy
                        local_loss_val = 0.0

                    loss_for_ddp.backward()  # All-Reduce colectivo gestionado por PyTorch DDP
                    optimizer.step()

                    running_loss += local_loss_val
                    n_batches += 1

                _sync_device(device)
                dist.barrier()
                ep_time = time.perf_counter() - ep_start

                loss_t = torch.tensor([running_loss / max(n_batches, 1)], device=device)
                dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)

                if rank == 0:
                    ep_loss = float(loss_t.item())
                    epoch_records.append(
                        {
                            "epoch": epoch + 1,
                            "loss": ep_loss,
                            "epoch_time_s": ep_time,
                        }
                    )
                    if verbose and rep_idx == reps:
                        print(
                            f"[V3 DDP-{backend} W={world_size}] Época [{epoch + 1}/{n_ep}] - "
                            f"Loss: {ep_loss:.6f} - Tiempo: {ep_time:.4f} s"
                        )

            _sync_device(device)
            dist.barrier()
            train_wall_time = time.perf_counter() - wall_start

            if rank == 0 and rep_idx >= 1:
                rec: Dict[str, Any] = {
                    "rep": rep_idx,
                    "train_wall_time_s": train_wall_time,
                    "epoch_records": epoch_records,
                }
                if rep_idx == reps:
                    test_loss, test_acc = evaluate_model(
                        ddp_model.module, x_test, y_test, device=device
                    )
                    w_chk = sum(
                        p.detach().cpu().double().sum().item()
                        for p in ddp_model.module.parameters()
                    )
                    rec["test_loss"] = test_loss
                    rec["test_accuracy"] = test_acc
                    rec["weight_checksum"] = w_chk
                rep_outputs.append(rec)

        if rank == 0:
            result_queue.put(
                {
                    "n_params": count_parameters(ddp_model.module),
                    "num_samples": n_train,
                    "rep_outputs": rep_outputs,
                }
            )
    finally:
        dist.destroy_process_group()


def run_v3_ddp_benchmark_reps(
    arch: str = "small",
    epochs: int = 5,
    reps: int = 5,
    batch_size: int = 512,
    lr: float = 0.01,
    seed: int = 42,
    world_size: Optional[int] = None,
    backend: str = "auto",
    num_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
    master_port: str = "29511",
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """Ejecuta warm-up + R repeticiones con PyTorch DDP reutilizando el grupo de procesos."""
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if backend == "auto":
        backend = "nccl" if (n_gpus >= 2 and os.name != "nt") else "gloo"
    if world_size is None:
        world_size = max(1, n_gpus) if backend == "nccl" else 2
    if backend == "nccl" and world_size > n_gpus:
        raise ValueError(f"Se pidieron {world_size} GPUs NCCL pero solo hay {n_gpus} disponibles.")

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    t_all_start = time.perf_counter()
    procs = []
    for rank in range(world_size):
        p = ctx.Process(
            target=_ddp_worker_reps,
            args=(
                rank,
                world_size,
                backend,
                arch,
                epochs,
                reps,
                batch_size,
                lr,
                seed,
                num_samples,
                data_dir,
                master_port,
                result_queue,
                verbose,
            ),
        )
        p.start()
        procs.append(p)

    payload = result_queue.get()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Proceso DDP terminó con código {p.exitcode}")

    total_pool_time = time.perf_counter() - t_all_start
    rep_outputs = payload["rep_outputs"]
    sum_reps = sum(r["train_wall_time_s"] for r in rep_outputs)
    est_init_overhead = max(0.0, total_pool_time - sum_reps)

    n_train = int(payload["num_samples"])
    n_params = int(payload["n_params"])
    final_eval = rep_outputs[-1]
    flops_info = compute_mlp_flops_per_sample(arch)
    total_flops = flops_info["total_flops_per_sample"] * n_train * epochs

    results: List[Dict[str, Any]] = []
    for r in rep_outputs:
        t_train = float(r["train_wall_time_s"])
        results.append(
            {
                "version": f"V3_ddp_{backend}",
                "backend": backend,
                "world_size": world_size,
                "arch": arch,
                "n_params": n_params,
                "num_samples": n_train,
                "batch_size": batch_size,
                "epochs": epochs,
                "lr": lr,
                "seed": seed,
                "rep": int(r["rep"]),
                "train_wall_time_s": t_train,
                "init_overhead_s": est_init_overhead,
                "total_wall_time_s": t_train + est_init_overhead,
                "mean_epoch_time_s": t_train / epochs,
                "throughput_samples_s": (n_train * epochs) / t_train,
                "gflops_s": total_flops / (t_train * 1e9),
                "final_train_loss": r["epoch_records"][-1]["loss"],
                "test_loss": final_eval["test_loss"],
                "test_accuracy": final_eval["test_accuracy"],
                "weight_checksum": final_eval["weight_checksum"],
                "epoch_records": r["epoch_records"],
            }
        )
    return results


def run_v3_ddp(
    arch: str = "small",
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 0.01,
    seed: int = 42,
    world_size: Optional[int] = None,
    backend: str = "auto",
    num_samples: Optional[int] = None,
    data_dir: Optional[str] = None,
    master_port: str = "29511",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Ejecuta una corrida completa de V3 DDP (con 1 época de warm-up interna)."""
    res_list = run_v3_ddp_benchmark_reps(
        arch=arch,
        epochs=epochs,
        reps=1,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        world_size=world_size,
        backend=backend,
        num_samples=num_samples,
        data_dir=data_dir,
        master_port=master_port,
        verbose=verbose,
    )
    res = res_list[0]
    res["hardware"] = get_hardware_info()
    return res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V3 — Entrenamiento MLP en GPU CUDA / PyTorch DDP")
    parser.add_argument("--mode", choices=["ddp", "single_gpu"], default="single_gpu")
    parser.add_argument("--backend", choices=["auto", "nccl", "gloo"], default="auto")
    parser.add_argument("--world-size", type=int, default=None)
    parser.add_argument("--arch", choices=list(ARCHITECTURES.keys()), default="small")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--port", type=str, default="29511")
    parser.add_argument("--measure-unsynced", action="store_true")
    parser.add_argument("--save-json", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "single_gpu":
        result = run_single_gpu(
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            num_samples=args.num_samples,
            data_dir=args.data_dir,
            measure_unsynced=args.measure_unsynced,
            verbose=True,
        )
        result["hardware"] = get_hardware_info()
    else:
        result = run_v3_ddp(
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            world_size=args.world_size,
            backend=args.backend,
            num_samples=args.num_samples,
            data_dir=args.data_dir,
            master_port=args.port,
            verbose=True,
        )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Resultados guardados en: {out_path}")


if __name__ == "__main__":
    main()
