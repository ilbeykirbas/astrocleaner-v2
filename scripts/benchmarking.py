import warnings
warnings.filterwarnings(
    "ignore",
    message=".*resource_tracker.*",
    category=UserWarning,
)

import sys
import os
import gc
import time
import argparse
from pathlib import Path
import traceback
import queue as pyqueue
import numpy as np
import psutil
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import textwrap
import torch
import torch.nn as nn
import executorch.extension.pybindings.portable_lib
import executorch.kernels.quantized
import multiprocessing as mp
import threading
from executorch.runtime import Runtime


from src.utils import (
    ExecuTorchEvalWrapper,
    load_config,
    get_project_path,
    load_model_with_info,
    fetch_metrics,
    format_display_name,
    get_dataset_name,
    resolve_model_source,
    format_model_name,
    remove_duplicates
)

class PeakRSSSampler:
    def __init__(self, interval_s: float = 0.005):
        self._proc = psutil.Process()
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.baseline = self._proc.memory_info().rss
        self.peak = self.baseline

    def _sample(self):
        rss = self._proc.memory_info().rss
        if rss > self.peak:
            self.peak = rss

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self._interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._sample()  
        self._stop.set()
        self._thread.join(timeout=1)

    @property
    def delta_mb(self) -> float:
        return max(self.peak - self.baseline, 0) / (1024 * 1024)

    @property
    def abs_mb(self) -> float:
        return self.peak / (1024 * 1024)


def worker_benchmark(model_info: str, tracker_params: dict, input_shape: tuple, device_str: str, warmup_runs: int, test_runs: int, queue: mp.Queue, model_run_id: str | None = None):
    try:
        result = _run_benchmark(model_info, tracker_params, input_shape,
                                device_str, warmup_runs, test_runs, model_run_id)
        queue.put({"ok": True, "result": result})
    except BaseException as e:
        queue.put({"ok": False, "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()})

def _run_benchmark(model_info: str, tracker_params: dict, input_shape: tuple, device_str: str, warmup_runs: int, test_runs: int, model_run_id: str | None = None) -> dict:
        sampler = PeakRSSSampler()
        sampler.start()

        model_obj, display_name = load_model_with_info(model_info=model_info, model_run_id=model_run_id, tracker_params=tracker_params)
        
        device = torch.device(device_str)
        model_obj.eval()
        
        if isinstance(model_obj, ExecuTorchEvalWrapper):
            size_mb = Path(model_obj.pte_path).stat().st_size / (1024 * 1024) if hasattr(model_obj, "pte_path") else 0.0
            dummy_input = torch.randn(input_shape, dtype=torch.float32, device="cpu").contiguous()
        else:
            model_obj.to(device)
            param_size = sum(p.numel() * p.element_size() for p in model_obj.parameters())
            buffer_size = sum(b.numel() * b.element_size() for b in model_obj.buffers())
            size_mb = (param_size + buffer_size) / (1024 * 1024)
            dummy_input = torch.randn(input_shape, dtype=torch.float32, device=device)

        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model_obj(dummy_input)
                if device.type == "cuda" and not isinstance(model_obj, ExecuTorchEvalWrapper):
                    torch.cuda.synchronize()

            sampler.stop()

            latencies = []
            for _ in range(test_runs):
                if device.type == "cuda" and not isinstance(model_obj, ExecuTorchEvalWrapper):
                    torch.cuda.synchronize()

                t_start = time.perf_counter_ns()
                _ = model_obj(dummy_input)

                if device.type == "cuda" and not isinstance(model_obj, ExecuTorchEvalWrapper):
                    torch.cuda.synchronize()
                t_end = time.perf_counter_ns()

                latencies.append((t_end - t_start) / 1e6)

        peak_ram_mb = sampler.delta_mb       
        peak_ram_abs_mb = sampler.abs_mb     

        lat_arr = np.array(latencies)
        mean_lat = float(np.mean(lat_arr))
        
        result = {
            "name": display_name,
            "size_mb": size_mb,
            "peak_ram_mb": peak_ram_mb,
            "peak_ram_abs_mb": peak_ram_abs_mb,
            "mean_lat": mean_lat,
            "std_lat": float(np.std(lat_arr)),
            "p50_lat": float(np.percentile(lat_arr, 50)),
            "p95_lat": float(np.percentile(lat_arr, 95)),
            "p99_lat": float(np.percentile(lat_arr, 99)),
            "fps": 1000.0 / mean_lat if mean_lat > 0 else 0.0,
        }
        return result

def run_isolated(ctx, target, args, queue, timeout=600):
    proc = ctx.Process(target=target, args=args)
    proc.start()
    msg = None
    try:
        waited = 0
        while waited < timeout:
            try:
                msg = queue.get(timeout=1)
                break
            except pyqueue.Empty:
                waited += 1
                if not proc.is_alive():
                    try:
                        msg = queue.get(timeout=1)
                    except pyqueue.Empty:
                        msg = {"ok": False,
                               "error": f"The process is terminated unexpectedly (exit code {proc.exitcode})"}
                    break
        else:
            msg = {"ok": False, "error": f"Timeout ({timeout}s)"}
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
    return msg

def to_markdown_table(results: list[dict], metric_keys: list[str], output_file: str | Path | None = None) -> str:
    headers = [
        "Model",
        "Size (MB)",
    ]

    metric_headers = [m.replace("test_", "").upper() for m in metric_keys]
    headers.extend(metric_headers)

    headers.extend([
        "Mean Latency (ms)",
        "P50 (ms)",
        "P95 (ms)",
        "P99 (ms)",
        "Jitter (ms)",
        "FPS",
        "Peak RAM Delta (MB)",
    ])

    rows = []
    for r in results:
        mean_str = f"{r['mean_lat']:.2f} ± {r['std_lat']:.2f}"
        row = [
            format_display_name(r["name"]),
            f"{r['size_mb']:.2f}",
        ]

        for m in metric_keys:
            val = r.get(m)
            row.append(f"{val:.4f}" if val is not None else "-")

        row.extend([
            mean_str,
            f"{r['p50_lat']:.2f}",
            f"{r['p95_lat']:.2f}",
            f"{r['p99_lat']:.2f}",
            f"{r['std_lat']:.2f}",
            f"{r['fps']:.1f}",
            f"{r['peak_ram_mb']:.2f}",
        ])
        rows.append(row)

    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(val))

    def format_row(values: list[str]) -> str:
        padded = [v.ljust(col_widths[i]) for i, v in enumerate(values)]
        return "| " + " | ".join(padded) + " |"

    separator_row = "| " + " | ".join(["-" * w for w in col_widths]) + " |"

    md_lines = [format_row(headers), separator_row]
    for row in rows:
        md_lines.append(format_row(row))

    md_output = "\n".join(md_lines)

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(md_output + "\n")
        print(f"The results are saved: {output_file}")

    return md_output

def plot_benchmark_results(
    results: list[dict],
    metric_keys: list[str],
    output_plot_path: str | Path = "benchmark_comparison.png"
) -> None:
    model_names = [format_display_name(r["name"]) for r in results]
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    default_colors = [palette[i % len(palette)] for i in range(len(model_names))]
 
    num_metrics = len(metric_keys)
    has_metrics = num_metrics > 0
    num_rows = 2 if has_metrics else 1
 
    total_cols = max(num_metrics, 4)
 
    fig_width = max(18.0, total_cols * 4.2)
    fig = plt.figure(figsize=(fig_width, 10 if has_metrics else 5.5), layout="constrained")
    
    gs = fig.add_gridspec(num_rows, total_cols)
 
    def apply_bars(ax, values, is_higher_better: bool, title: str, unit: str = "", errors=None):
        clean_values = [v if v is not None else 0.0 for v in values]
        best_idx = int(np.argmax(clean_values)) if is_higher_better else int(np.argmin(clean_values))
 
        edge_colors = ["crimson" if i == best_idx else "black" for i in range(len(clean_values))]
        line_widths = [2.5 if i == best_idx else 0.8 for i in range(len(clean_values))]
 
        bars = ax.bar(
            model_names,
            clean_values,
            yerr=errors,
            capsize=5 if errors else 0,
            color=default_colors,
            edgecolor=edge_colors,
            linewidth=line_widths,
            alpha=0.85,
        )
 
        ax.set_title(title.replace(" (", "\n(", 1), fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
 
        is_fine_metric = any(m in title.lower() for m in ["ssim", "l1", "mse"])
        labels = [
            f"{v:.4f} {unit}".strip() if is_fine_metric else f"{v:.2f} {unit}".strip()
            for v in clean_values
        ]
 
        ax.margins(y=0.25)
        text_labels = ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
        text_labels[best_idx].set_fontweight("bold")
        text_labels[best_idx].set_color("darkred")
 
        ax.set_xticks(range(len(model_names)))
        if len(model_names) <= 3:
            wrapped = [textwrap.fill(n, width=22) for n in model_names]
            ax.set_xticklabels(wrapped, rotation=0, ha="center", fontsize=8.5)
        else:
            ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=8.5)
 
    col_splits = np.array_split(np.arange(total_cols), 4)
    top_axes = [
        fig.add_subplot(gs[0, split[0]:split[-1] + 1])
        for split in col_splits
    ]
 
    apply_bars(top_axes[0], [r["size_mb"] for r in results], False, "Model Size (Lower = Better)", "MB")
    apply_bars(top_axes[1], [r["mean_lat"] for r in results], False, "Mean Latency (Lower = Better)", "ms", [r["std_lat"] for r in results])
    apply_bars(top_axes[2], [r["fps"] for r in results], True, "Processing Speed (Higher = Better)", "FPS")
    apply_bars(top_axes[3], [r["peak_ram_mb"] for r in results], False, "Peak RAM Delta over baseline (Lower = Better)", "MB")
 
    if has_metrics:
        bottom_splits = np.array_split(np.arange(total_cols), num_metrics)
        
        for idx, m_key in enumerate(metric_keys):
            split = bottom_splits[idx]
            ax_bottom = fig.add_subplot(gs[1, split[0]:split[-1] + 1])
 
            clean_name = m_key.replace("test_", "").upper()
            is_higher = clean_name in ["PSNR", "SSIM"]
            rule_text = "Higher = Better" if is_higher else "Lower = Better"
            unit = "dB" if clean_name == "PSNR" else ""
 
            apply_bars(
                ax_bottom,
                [r.get(m_key) for r in results],
                is_higher_better=is_higher,
                title=f"{clean_name} ({rule_text})",
                unit=unit
            )
 
    fig.suptitle("SWaP-C and Model Quality Analysis Comparison", fontsize=15, fontweight="bold")
 
    out_path = Path(output_plot_path)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.3)
    plt.close()
    print(f"Plot is saved successfully: {out_path.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test_name",
        default="models_comparison",
        help="Defines the test name to be used in saving the results. Default is 'models_comparison'.",
    )

    parser.add_argument(
        "--model1",
        type=str,
        default="unet_depth_3-best-fp32",
        required=True,
        help=(
            "Model 1. Supported formats: \n"
            "- FP32: [model_name]-[model_version]-fp32 Example: unet_depth_3-latest-fp32 \n"
            "- INT8: [model_name]-int8 (Default target='deploy') Example: mobile_unet_depth_3-int8 \n"
            "- [model_name]-int8-[target] \n"
            "Example: mobile_unet_depth_3-int8-eval Example: mobile_unet_depth_3-int8-deploy \n"
            "NOTE: 'deploy' (.pte) models are static batch=1 and cannot be used with DataLoader that has a batch size bigger than 1. "
            "Make sure your input shape matches the deploy model's fixed input batch size."
        )
    )
    parser.add_argument(
        "--model2",
        type=str,
        default="mobile_unet_depth_3-int8-deploy",
        required=True,
        help=(
            "Model 2. Supported formats: \n"
            "- FP32: [model_name]-[model_version]-fp32 Example: unet_depth_3-latest-fp32 \n"
            "- INT8: [model_name]-int8 (Default target='deploy') Example: mobile_unet_depth_3-int8 \n"
            "- [model_name]-int8-[target] \n"
            "Example: mobile_unet_depth_3-int8-eval Example: mobile_unet_depth_3-int8-deploy \n"
            "NOTE: 'deploy' (.pte) models are static batch=1 and cannot be used with DataLoader that has a batch size bigger than 1. "
            "Make sure your input shape matches the deploy model's fixed input batch size."
        )
    )
    parser.add_argument(
        "--model3",
        type=str,
        default=None,
        help=(
            "Model 3. Supported formats: \n"
            "- FP32: [model_name]-[model_version]-fp32 Example: unet_depth_3-latest-fp32 \n"
            "- INT8: [model_name]-int8 (Default target='deploy') Example: mobile_unet_depth_3-int8 \n"
            "- [model_name]-int8-[target] \n"
            "Example: mobile_unet_depth_3-int8-eval Example: mobile_unet_depth_3-int8-deploy \n"
            "NOTE: 'deploy' (.pte) models are static batch=1 and cannot be used with DataLoader that has a batch size bigger than 1. "
            "Make sure your input shape matches the deploy model's fixed input batch size."
        )
    )
    parser.add_argument(
        "--model4",
        type=str,
        default=None,
        help=(
            "Model 4. Supported formats: \n"
            "- FP32: [model_name]-[model_version]-fp32 Example: unet_depth_3-latest-fp32 \n"
            "- INT8: [model_name]-int8 (Default target='deploy') Example: mobile_unet_depth_3-int8 \n"
            "- [model_name]-int8-[target] \n"
            "Example: mobile_unet_depth_3-int8-eval Example: mobile_unet_depth_3-int8-deploy \n"
            "NOTE: 'deploy' (.pte) models are static batch=1 and cannot be used with DataLoader that has a batch size bigger than 1. "
            "Make sure your input shape matches the deploy model's fixed input batch size."
        )
    )

    parser.add_argument(
        "--model_source",
        choices=["mlflow", "local"],
        default=None,
        help="Model source to load all the models from. Can be 'mlflow' or 'local'."
    )

    parser.add_argument(
        "--data_from_kaggle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to use benchmark denoising dataset from kaggle or from local cached splits.",
    )

    parser.add_argument(
        "--output_file",
        type=str,
        default="benchmark_report.md",
        help="Output markdown report file path.",
    )

    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate and save a visual comparison plot of benchmark results.",
    )

    parser.add_argument(
        "--plot_file",
        type=str,
        default="benchmark_comparison.png",
        help="Output file path for the benchmark comparison plot.",
    )

    parser.add_argument(
        "--show_traceback",
        action="store_true",
        help="Print the full traceback when a model's benchmark fails. By default only a short error message is shown.",
    )

    args = parser.parse_args()

    config = load_config()
    model_dir_path = config.get("models", {}).get("paths", {}).get("dir_name", "models")
    models_dir = get_project_path(model_dir_path)
    params = config.get("benchmark_params", {})

    if args.data_from_kaggle is not None:
        params["data_from_kaggle"] = args.data_from_kaggle
    data_from_kaggle = params.get("data_from_kaggle", True)

    if args.model_source is not None:
        params["model_source"] = args.model_source
    model_source = params.get("model_source", "local")

    current_dataset_name = get_dataset_name(data_from_kaggle=data_from_kaggle)

    tracker_type = params.get("tracker", "local")
    tracker_params = config.get("tracker_params", {}).get(tracker_type, {})

    target_inputs = remove_duplicates([args.model1, args.model2, args.model3, args.model4])
    results = []
    discovered_metrics = set()

    ctx = mp.get_context("spawn")

    for model_arg in target_inputs:
        if model_arg:
            print(f"Benchmarking (Isolated Process): {model_arg}...")
            model_info = model_arg.lower().strip()
            model_name = format_model_name(model_info.split("-")[0])
            _, _, model_run_id = resolve_model_source(config=config, model_name=model_name, model_source=model_source)

            queue = ctx.Queue()
            msg = run_isolated(
                ctx,
                worker_benchmark,
                (model_arg, tracker_params,
                tuple(params.get("input_shape", (1, 3, 64, 64))),
                params.get("device", "cpu"),
                params.get("warmup_runs", 50),
                params.get("test_runs", 300),
                queue, model_run_id),
                queue,
                timeout=params.get("timeout_s", 600),
            )

            if not msg["ok"]:
                print(f"[SKIP] {model_info} is skipped: {msg['error']}")
                if args.show_traceback and "traceback" in msg:
                    print(msg["traceback"])
                continue

            res = msg["result"]

            try:
                metrics = fetch_metrics(
                    model_info=model_info, 
                    tracker_type=tracker_type, 
                    tracker_params=tracker_params,
                    dataset_name=current_dataset_name,
                    model_run_id=model_run_id
                )
                res.update(metrics)
                discovered_metrics.update(metrics)
            except Exception as e:
                print(f"Failed to fetch metrics: {str(e)}")
                print(f"Skipping metrics for {model_info}") 
            
            results.append(res)
            print()

    if not results:
        print("None of the models were evaluated.")
        sys.exit(1)

    PRIORITY_ORDER = ("test_psnr", "test_ssim", "test_l1", "test_mse")
    sorted_metric_keys = [k for k in PRIORITY_ORDER if k in discovered_metrics]
    sorted_metric_keys.extend([k for k in discovered_metrics if k not in PRIORITY_ORDER])

    dir_name = Path("results")
    results_path = get_project_path(dir_name / args.test_name)
    results_path.mkdir(parents=True, exist_ok=True)

    md_table_path = results_path / args.output_file

    md_table = to_markdown_table(results, sorted_metric_keys, output_file=md_table_path)
    print("\n" + md_table + "\n")

    if args.plot:
        output_plot_path = results_path / args.plot_file
        plot_benchmark_results(results, sorted_metric_keys, output_plot_path=output_plot_path)