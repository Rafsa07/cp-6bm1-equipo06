"""Análisis unificado de las 3 versiones (V1, V2, V3-DDP, V3-GPU) y generación de gráficas finales.

Lee resultados de:
- Proyecto/results/h1/
- Proyecto/results/h2/
- Proyecto/results/v3/

Genera en Proyecto/results/final/:
- final_v1_v2_v3_summary.csv (tabla maestra V1 vs V2 vs V3-DDP vs V3-GPU)
- final_v3_ddp_summary.csv (speedup, eficiencia y Karp-Flatt de V3-DDP)
- final_v3_gpu_summary.csv (tiempos, GFLOP/s, H2D, speedup por arquitectura y batch size)
- final_laws_summary.json (Amdahl, Karp-Flatt y Roofline unificado CPU + GPU)
- fig_final_v1_v2_v3_comparison.png/.pdf
- fig_final_v2_vs_v3ddp.png/.pdf
- fig_final_gpu_batch_scaling.png/.pdf
- fig_final_roofline_cpu_gpu.png/.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import compute_arithmetic_intensity  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.8,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    }
)

COLORS = {
    "V1": "#546e7a",
    "V2": "#1f77b4",
    "V3_DDP": "#ff7f0e",
    "V3_GPU": "#2ca02c",
    "small": "#1f77b4",
    "medium": "#ff7f0e",
    "large": "#2ca02c",
}


def amdahl_speedup(p: np.ndarray, f_s: float) -> np.ndarray:
    return 1.0 / (f_s + (1.0 - f_s) / p)


def karp_flatt(sp: float, p: int) -> float:
    if p <= 1 or sp <= 0:
        return np.nan
    return (1.0 / sp - 1.0 / p) / (1.0 - 1.0 / p)


def main() -> None:
    h2_dir = PROJECT_ROOT / "results" / "h2"
    v3_dir = PROJECT_ROOT / "results" / "v3"
    out_dir = PROJECT_ROOT / "results" / "final"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_h2 = pd.read_csv(h2_dir / "h2_strong_summary.csv")
    df_ddp_raw = pd.read_csv(v3_dir / "v3_ddp_strong_raw.csv")
    gpu_raw_path = v3_dir / "v3_gpu_raw.csv"
    df_gpu_raw = pd.read_csv(gpu_raw_path) if gpu_raw_path.exists() else None

    v1_ref = (
        df_h2[df_h2["version"] == "V1_sequential"]
        .set_index("arch")["train_mean_s"]
        .to_dict()
    )

    # ------------------------------------------------------------------
    # 1. Resumen V3-DDP (Speedup, Eficiencia, Karp-Flatt, Amdahl)
    # ------------------------------------------------------------------
    ddp_sum = (
        df_ddp_raw.groupby(["arch", "version", "workers", "n_params", "batch_size"], sort=False)
        .agg(
            train_mean_s=("train_time_s", "mean"),
            train_std_s=("train_time_s", "std"),
            init_mean_s=("init_overhead_s", "mean"),
            gflops_mean=("gflops_s", "mean"),
            throughput_mean=("throughput_samples_s", "mean"),
            test_acc=("test_accuracy", "mean"),
        )
        .reset_index()
    )
    ddp_sum["cv_pct"] = 100.0 * ddp_sum["train_std_s"] / ddp_sum["train_mean_s"]
    ddp_sum["speedup"] = [v1_ref[a] / t for a, t in zip(ddp_sum["arch"], ddp_sum["train_mean_s"])]
    ddp_sum["efficiency"] = ddp_sum["speedup"] / ddp_sum["workers"]
    ddp_sum["karp_flatt_e"] = [
        karp_flatt(sp, int(w)) for sp, w in zip(ddp_sum["speedup"], ddp_sum["workers"])
    ]
    ddp_sum.to_csv(out_dir / "final_v3_ddp_summary.csv", index=False)

    # Ajuste Amdahl para V3-DDP
    laws_final = {"v3_ddp": {}}
    archs = ["small", "medium", "large"]
    for arch in archs:
        sub = ddp_sum[ddp_sum["arch"] == arch].sort_values("workers")
        ps = sub["workers"].to_numpy(dtype=float)
        sps = sub["speedup"].to_numpy(dtype=float)
        best_p = float(ps[int(np.argmax(sps))])
        mask = ps <= best_p
        popt, _ = curve_fit(amdahl_speedup, ps[mask], sps[mask], p0=[0.2], bounds=(0.0, 1.0))
        f_s = float(popt[0])
        laws_final["v3_ddp"][arch] = {
            "amdahl_fs": f_s,
            "amdahl_smax": float(1.0 / f_s) if f_s > 1e-6 else np.inf,
            "best_workers": int(best_p),
            "max_speedup": float(sps.max()),
            "karp_flatt_by_p": {
                int(r["workers"]): float(r["karp_flatt_e"])
                for _, r in sub.dropna(subset=["karp_flatt_e"]).iterrows()
            },
        }

    # ------------------------------------------------------------------
    # 2. Resumen V3-GPU (CUDA)
    # ------------------------------------------------------------------
    gpu_sum = None
    if df_gpu_raw is not None:
        gpu_sum = (
            df_gpu_raw.groupby(["arch", "version", "batch_size", "n_params"], sort=False)
            .agg(
                train_mean_s=("train_time_s", "mean"),
                train_std_s=("train_time_s", "std"),
                h2d_mean_s=("h2d_time_s", "mean"),
                unsynced_fake_s=("unsynced_fake_time_s", "first"),
                gflops_mean=("gflops_s", "mean"),
                gflops_std=("gflops_s", "std"),
                throughput_mean=("throughput_samples_s", "mean"),
                test_acc=("test_accuracy", "mean"),
            )
            .reset_index()
        )
        gpu_sum["cv_pct"] = 100.0 * gpu_sum["train_std_s"] / gpu_sum["train_mean_s"]
        gpu_sum.to_csv(out_dir / "final_v3_gpu_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Tabla Maestra V1 vs V2(mejor P) vs V3-DDP(mejor W) vs V3-GPU (B=512)
    # ------------------------------------------------------------------
    master_rows = []
    for arch in archs:
        r_v1 = df_h2[(df_h2["arch"] == arch) & (df_h2["version"] == "V1_sequential")].iloc[0]
        r_v2 = (
            df_h2[(df_h2["arch"] == arch) & (df_h2["version"] == "V2_multiprocessing")]
            .sort_values("train_mean_s")
            .iloc[0]
        )
        r_ddp = ddp_sum[ddp_sum["arch"] == arch].sort_values("train_mean_s").iloc[0]

        t1 = float(r_v1["train_mean_s"])
        master_rows.append(
            {
                "arch": arch,
                "variant": "V1 Secuencial (1 hilo)",
                "workers": 1,
                "train_mean_s": t1,
                "train_std_s": float(r_v1["train_std_s"]),
                "speedup_vs_v1": 1.0,
                "gflops_s": float(r_v1["gflops_mean"]),
                "throughput_samples_s": float(r_v1["throughput_mean"]),
            }
        )
        master_rows.append(
            {
                "arch": arch,
                "variant": f"V2 Multiprocessing (P={int(r_v2['workers'])})",
                "workers": int(r_v2["workers"]),
                "train_mean_s": float(r_v2["train_mean_s"]),
                "train_std_s": float(r_v2["train_std_s"]),
                "speedup_vs_v1": t1 / float(r_v2["train_mean_s"]),
                "gflops_s": float(r_v2["gflops_mean"]),
                "throughput_samples_s": float(r_v2["throughput_mean"]),
            }
        )
        master_rows.append(
            {
                "arch": arch,
                "variant": f"V3-DDP Gloo (W={int(r_ddp['workers'])})",
                "workers": int(r_ddp["workers"]),
                "train_mean_s": float(r_ddp["train_mean_s"]),
                "train_std_s": float(r_ddp["train_std_s"]),
                "speedup_vs_v1": t1 / float(r_ddp["train_mean_s"]),
                "gflops_s": float(r_ddp["gflops_mean"]),
                "throughput_samples_s": float(r_ddp["throughput_mean"]),
            }
        )
        if gpu_sum is not None:
            r_gpu = gpu_sum[
                (gpu_sum["arch"] == arch)
                & (gpu_sum["version"] == "V3_GPU_CUDA")
                & (gpu_sum["batch_size"] == 512)
            ].iloc[0]
            master_rows.append(
                {
                    "arch": arch,
                    "variant": "V3-GPU CUDA (RTX 3050)",
                    "workers": 1,
                    "train_mean_s": float(r_gpu["train_mean_s"]),
                    "train_std_s": float(r_gpu["train_std_s"]),
                    "speedup_vs_v1": t1 / float(r_gpu["train_mean_s"]),
                    "gflops_s": float(r_gpu["gflops_mean"]),
                    "throughput_samples_s": float(r_gpu["throughput_mean"]),
                }
            )

    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(out_dir / "final_v1_v2_v3_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Figura Final 1: Comparativa Maestra V1 vs V2 vs V3-DDP vs V3-GPU (B=512)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    x = np.arange(len(archs))
    width = 0.20

    v1_t = [df_master[(df_master["arch"] == a) & (df_master["variant"].str.startswith("V1"))]["train_mean_s"].iloc[0] for a in archs]
    v2_t = [df_master[(df_master["arch"] == a) & (df_master["variant"].str.startswith("V2"))]["train_mean_s"].iloc[0] for a in archs]
    ddp_t = [df_master[(df_master["arch"] == a) & (df_master["variant"].str.startswith("V3-DDP"))]["train_mean_s"].iloc[0] for a in archs]
    gpu_t = [df_master[(df_master["arch"] == a) & (df_master["variant"].str.startswith("V3-GPU"))]["train_mean_s"].iloc[0] for a in archs]

    v2_sp = [v1_t[i] / v2_t[i] for i in range(3)]
    ddp_sp = [v1_t[i] / ddp_t[i] for i in range(3)]
    gpu_sp = [v1_t[i] / gpu_t[i] for i in range(3)]

    b1 = ax1.bar(x - 1.5 * width, v1_t, width, label="V1 Secuencial (1 hilo)", color=COLORS["V1"], edgecolor="black", lw=0.5)
    b2 = ax1.bar(x - 0.5 * width, v2_t, width, label="V2 Multiprocessing (óptimo)", color=COLORS["V2"], edgecolor="black", lw=0.5)
    b3 = ax1.bar(x + 0.5 * width, ddp_t, width, label="V3-DDP Gloo (óptimo)", color=COLORS["V3_DDP"], edgecolor="black", lw=0.5)
    b4 = ax1.bar(x + 1.5 * width, gpu_t, width, label="V3-GPU CUDA (RTX 3050)", color=COLORS["V3_GPU"], edgecolor="black", lw=0.5)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Small\n(235k params)", "Medium\n(536k params)", "Large\n(1.46M params)"])
    ax1.set_ylabel("Tiempo entrenamiento 5 épocas [s] (escala log)")
    ax1.set_ylim(0.08, 60)
    ax1.set_title("Tiempo de pared: V1 vs. V2 vs. V3 ($B=512$, $R=5$)")
    ax1.legend(loc="upper left", fontsize=8.3)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h * 1.12,
                f"{h:.2f}s",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=45,
            )

    w2 = 0.25
    s2 = ax2.bar(x - w2, v2_sp, w2, label="V2 Multiprocessing (CPU)", color=COLORS["V2"], edgecolor="black", lw=0.5)
    s3 = ax2.bar(x, ddp_sp, w2, label="V3-DDP Gloo (CPU)", color=COLORS["V3_DDP"], edgecolor="black", lw=0.5)
    s4 = ax2.bar(x + w2, gpu_sp, w2, label="V3-GPU CUDA (RTX 3050)", color=COLORS["V3_GPU"], edgecolor="black", lw=0.5)

    for bars in [s2, s3, s4]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(gpu_sp) * 0.02,
                f"{h:.1f}x" if h >= 5 else f"{h:.2f}x",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Small\n(235k params)", "Medium\n(536k params)", "Large\n(1.46M params)"])
    ax2.set_ylabel("Speedup respecto a V1 secuencial ($\\times$)")
    ax2.set_ylim(0, max(gpu_sp) * 1.18)
    ax2.set_title("Aceleración (Speedup) V2 y V3 frente a V1 ($B=512$)")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_final_v1_v2_v3_comparison.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "fig_final_v1_v2_v3_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figura Final 2: Cara a cara V2 (Shared Memory) vs V3-DDP (Gloo) en 'large'
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    v2_l = df_h2[(df_h2["arch"] == "large") & (df_h2["version"] == "V2_multiprocessing")].sort_values("workers")
    ddp_l = ddp_sum[ddp_sum["arch"] == "large"].sort_values("workers")
    p_vals = sorted(ddp_l["workers"].unique())

    ax1.plot(p_vals, p_vals, "--", color="#666666", lw=1.2, label="Ideal ($S=P$)")
    ax1.plot(v2_l["workers"], v2_l["speedup"], "o-", color=COLORS["V2"], lw=2.1, markersize=7, label="V2 Multiprocessing (memoria compartida)")
    ax1.plot(ddp_l["workers"], ddp_l["speedup"], "s-", color=COLORS["V3_DDP"], lw=2.1, markersize=7, label="V3-DDP (PyTorch DDP, backend Gloo)")

    for w, sp in zip(v2_l["workers"], v2_l["speedup"]):
        if w in (2, 4, 6, 8):
            ax1.annotate(f"{sp:.2f}x", (w, sp), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, color=COLORS["V2"], fontweight="bold")
    for w, sp in zip(ddp_l["workers"], ddp_l["speedup"]):
        if w in (2, 4, 6, 8):
            ax1.annotate(f"{sp:.2f}x", (w, sp), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color=COLORS["V3_DDP"], fontweight="bold")

    ax1.set_xticks(p_vals)
    ax1.set_ylim(0.5, 6.5)
    ax1.set_xlabel("Número de procesos ($P$ / $W$)")
    ax1.set_ylabel("Speedup vs. V1 ($S(P)$)")
    ax1.set_title("Escalamiento en CPU (large, $B=512$): V2 vs. V3-DDP")
    ax1.legend(loc="upper left")

    v2_kf = v2_l.dropna(subset=["karp_flatt_e"])
    ddp_kf = ddp_l.dropna(subset=["karp_flatt_e"])
    ax2.plot(v2_kf["workers"], v2_kf["karp_flatt_e"], "o-", color=COLORS["V2"], lw=2.1, markersize=7, label="V2 Multiprocessing")
    ax2.plot(ddp_kf["workers"], ddp_kf["karp_flatt_e"], "s-", color=COLORS["V3_DDP"], lw=2.1, markersize=7, label="V3-DDP (Gloo)")

    for w, e in zip(v2_kf["workers"], v2_kf["karp_flatt_e"]):
        ax2.annotate(f"{e:.3f}", (w, e), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0, color=COLORS["V2"])
    for w, e in zip(ddp_kf["workers"], ddp_kf["karp_flatt_e"]):
        ax2.annotate(f"{e:.3f}", (w, e), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.0, color=COLORS["V3_DDP"])

    ax2.set_xticks([p for p in p_vals if p >= 2])
    ax2.set_xlabel("Número de procesos ($P$ / $W$)")
    ax2.set_ylabel("Fracción serial experimental de Karp-Flatt $e(P)$")
    ax2.set_title("Métrica de Karp-Flatt (large): V2 vs. V3-DDP")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_final_v2_vs_v3ddp.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "fig_final_v2_vs_v3ddp.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figura Final 3: Escalamiento de V3-GPU por tamaño de mini-lote B
    # ------------------------------------------------------------------
    if gpu_sum is not None:
        g_only = gpu_sum[gpu_sum["version"] == "V3_GPU_CUDA"].copy()
        c_ref = gpu_sum[gpu_sum["version"] == "V1_CPU_ref"].set_index("batch_size")["train_mean_s"].to_dict()
        batches = sorted(g_only["batch_size"].unique())

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
        for arch in archs:
            sub = g_only[g_only["arch"] == arch].sort_values("batch_size")
            c = COLORS[arch]
            ax1.errorbar(
                sub["batch_size"],
                sub["gflops_mean"],
                yerr=sub["gflops_std"],
                marker="o",
                lw=2.1,
                capsize=4,
                color=c,
                label=f"V3-GPU {arch}",
            )
            for b, gf in zip(sub["batch_size"], sub["gflops_mean"]):
                if arch in ("small", "large"):
                    dy = 9 if arch == "large" else -14
                    ax1.annotate(f"{gf:.0f}", (b, gf), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8.0, color=c, fontweight="bold")

        ax1.set_xscale("log", base=2)
        ax1.set_xticks(batches)
        ax1.set_xticklabels([str(b) for b in batches])
        ax1.set_ylim(100, 3400)
        ax1.set_xlabel("Tamaño de mini-lote global $B$")
        ax1.set_ylabel("Rendimiento sostenido GPU [GFLOP/s]")
        ax1.set_title("V3-GPU (RTX 3050): Rendimiento vs. Tamaño de Lote $B$")
        ax1.legend(loc="upper left")

        # Subplot derecho: Speedup exacto V1_CPU(B) / V3_GPU(B) en 'large'
        sub_lg = g_only[g_only["arch"] == "large"].sort_values("batch_size")
        sp_by_b = [c_ref[int(b)] / float(t) for b, t in zip(sub_lg["batch_size"], sub_lg["train_mean_s"])]
        bars = ax2.bar(
            [str(b) for b in sub_lg["batch_size"]],
            sp_by_b,
            color="#2ca02c",
            edgecolor="black",
            lw=0.6,
            width=0.55,
        )
        for bar, sp, t_g in zip(bars, sp_by_b, sub_lg["train_mean_s"]):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                sp + max(sp_by_b) * 0.025,
                f"{sp:.1f}x\n({t_g:.2f}s)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax2.set_xlabel("Tamaño de mini-lote global $B$ (arquitectura large)")
        ax2.set_ylabel("Speedup V3-GPU frente a V1 CPU ($\\times$)")
        ax2.set_ylim(0, max(sp_by_b) * 1.24)
        ax2.set_title("Aceleración V3-GPU vs. V1 CPU al crecer $B$ (large)")

        fig.tight_layout()
        fig.savefig(out_dir / "fig_final_gpu_batch_scaling.png", dpi=200, bbox_inches="tight")
        fig.savefig(out_dir / "fig_final_gpu_batch_scaling.pdf", bbox_inches="tight")
        plt.close(fig)

        # ------------------------------------------------------------------
        # Figura Final 4: Modelo Roofline Unificado CPU + GPU (Puntos Extra)
        # ------------------------------------------------------------------
        # CPU i7-12700H (SP AVX2/FMA): BW=55 GB/s, 1 P-core=128 GF/s, 6 P-cores=768 GF/s
        # GPU RTX 3050 Laptop (Ampere GA107, 2048 cores, 35W TDP): BW=192 GB/s GDDR6, FP32 peak~5500 GF/s
        bw_cpu, peak_cpu_1, peak_cpu_mc = 55.0, 128.0, 768.0
        bw_gpu, peak_gpu = 192.0, 5500.0

        ai_grid = np.logspace(-1, 2.7, 400)
        roof_cpu_1 = np.minimum(bw_cpu * ai_grid, peak_cpu_1)
        roof_cpu_mc = np.minimum(bw_cpu * ai_grid, peak_cpu_mc)
        roof_gpu = np.minimum(bw_gpu * ai_grid, peak_gpu)

        fig, ax = plt.subplots(figsize=(8.8, 5.3))
        ax.loglog(ai_grid, roof_gpu, "-", color="#1b5e20", lw=2.4, label=f"Techo GPU RTX 3050 ({peak_gpu/1000:.1f} TFLOP/s FP32, BW={bw_gpu:.0f} GB/s)")
        ax.loglog(ai_grid, roof_cpu_mc, "-", color="#222222", lw=2.0, label=f"Techo CPU Multi-Core ({peak_cpu_mc:.0f} GFLOP/s, BW={bw_cpu:.0f} GB/s)")
        ax.loglog(ai_grid, roof_cpu_1, "--", color="#777777", lw=1.4, label=f"Techo CPU 1 P-Core ({peak_cpu_1:.0f} GFLOP/s)")

        roofline_points = []
        # Graficar 'large' en B=512 para V1, V2(P=4), V3-DDP(óptimo) y V3-GPU(B=512 y B=2048)
        ai_512 = compute_arithmetic_intensity("large", 512)["arithmetic_intensity"]
        ai_2048 = compute_arithmetic_intensity("large", 2048)["arithmetic_intensity"]

        v1_lg = df_master[(df_master["arch"] == "large") & (df_master["variant"].str.startswith("V1"))].iloc[0]
        v2_lg = df_master[(df_master["arch"] == "large") & (df_master["variant"].str.startswith("V2"))].iloc[0]
        ddp_lg = df_master[(df_master["arch"] == "large") & (df_master["variant"].str.startswith("V3-DDP"))].iloc[0]
        gpu_512 = g_only[(g_only["arch"] == "large") & (g_only["batch_size"] == 512)].iloc[0]
        gpu_2048 = g_only[(g_only["arch"] == "large") & (g_only["batch_size"] == 2048)].iloc[0]

        pts = [
            ("V1 CPU (1 hilo, B=512)", ai_512, float(v1_lg["gflops_s"]), "o", COLORS["V1"], (-100, -24)),
            (f"V2 MP (P={int(v2_lg['workers'])}, B=512)", ai_512, float(v2_lg["gflops_s"]), "s", COLORS["V2"], (-108, 8)),
            (f"V3-DDP (W={int(ddp_lg['workers'])}, B=512)", ai_512, float(ddp_lg["gflops_s"]), "D", COLORS["V3_DDP"], (14, -14)),
            ("V3-GPU (RTX 3050, B=512)", ai_512, float(gpu_512["gflops_mean"]), "*", "#1b5e20", (-138, -28)),
            ("V3-GPU (RTX 3050, B=2048)", ai_2048, float(gpu_2048["gflops_mean"]), "*", "#00a152", (-48, -38)),
        ]
        for lbl, ai_v, gf_v, mk, col, offset in pts:
            sz = 190 if mk == "*" else 95
            ax.scatter([ai_v], [gf_v], marker=mk, s=sz, color=col, edgecolor="black", zorder=6)
            ax.annotate(
                f"{lbl}\n{gf_v:.1f} GFLOP/s",
                (ai_v, gf_v),
                textcoords="offset points",
                xytext=offset,
                fontsize=8.0,
                fontweight="bold" if "GPU" in lbl else "normal",
                color=col,
                arrowprops=dict(arrowstyle="-", color=col, alpha=0.6, lw=0.9),
            )
            roofline_points.append({"label": lbl, "ai_flop_per_byte": ai_v, "gflops_s": gf_v})

        ax.axvline(peak_gpu / bw_gpu, color="#2e7d32", ls=":", lw=1.2, label=f"Ridge GPU ({peak_gpu/bw_gpu:.1f} FLOP/B)")
        ax.axvline(peak_cpu_mc / bw_cpu, color="#d62728", ls=":", lw=1.2, label=f"Ridge CPU ({peak_cpu_mc/bw_cpu:.1f} FLOP/B)")
        ax.set_xlabel("Intensidad Aritmética $I$ [FLOP / Byte] (arquitectura large, float32)")
        ax.set_ylabel("Rendimiento Alcanzado [GFLOP/s]")
        ax.set_title("Modelo Roofline Unificado: CPU i7-12700H vs. GPU RTX 3050")
        ax.set_xlim(0.2, 420)
        ax.set_ylim(5, 11000)
        ax.legend(loc="lower right", fontsize=7.9)

        fig.tight_layout()
        fig.savefig(out_dir / "fig_final_roofline_cpu_gpu.png", dpi=200, bbox_inches="tight")
        fig.savefig(out_dir / "fig_final_roofline_cpu_gpu.pdf", bbox_inches="tight")
        plt.close(fig)

        laws_final["roofline_cpu_gpu"] = roofline_points
        laws_final["gpu_large_speedup_by_batch"] = {
            int(b): {
                "v1_cpu_s": float(c_ref[int(b)]),
                "v3_gpu_s": float(t),
                "speedup": float(c_ref[int(b)] / t),
                "gflops_s": float(gf),
            }
            for b, t, gf in zip(sub_lg["batch_size"], sub_lg["train_mean_s"], sub_lg["gflops_mean"])
        }

    with open(out_dir / "final_laws_summary.json", "w", encoding="utf-8") as f:
        json.dump(laws_final, f, indent=2, ensure_ascii=False)

    print(f"[OK] Análisis final y gráficas generadas en: {out_dir}")
    print("\n--- Tabla Maestra Final (B=512, 5 épocas, R=5) ---")
    print(df_master.to_string(index=False))


if __name__ == "__main__":
    main()
