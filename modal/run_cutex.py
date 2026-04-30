"""
Modal entry script: Run CuTeX GEMM & FA4 benchmarks on Blackwell B200 GPU.

用法:
=====
  cd /shard_data/brooksli/workspace/0417/cutex/modal

  # 先构建 cutex wheel (首次或代码变更后)
  cd .. && python -m build --sdist --wheel && cd modal

  # 跑全部测试 (GEMM + FA4)
  modal run run_cutex.py

  # 只跑 GEMM
  modal run run_cutex.py --test gemm

  # 只跑 FA4
  modal run run_cutex.py --test fa4

  # 跑全部基线对比 (torch + NVIDIA 示例 + 自研)
  modal run run_cutex.py --test all
"""

import os
import pathlib
import modal

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = pathlib.Path(__file__).parent.parent        # cutex/
MODAL_DIR = pathlib.Path(__file__).parent               # cutex/modal/
DIST_DIR = ROOT_DIR / "dist"

# ---------------------------------------------------------------------------
# Modal App & Volume
# ---------------------------------------------------------------------------
app = modal.App(name="cutex-b200-benchmark")

VOLUME_NAME = "cutex-benchmark-results"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# ---------------------------------------------------------------------------
# Image: 统一 GEMM + FA4 环境, CUDA 13.0 (B200 实测兼容)
# ---------------------------------------------------------------------------

# Layer 1: OS + CUDA 13.0
base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget", "curl", "gnupg", "git")
    .run_commands(
        "wget -q https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb",
        "dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb",
        "apt-get update -qq",
    )
    .apt_install("cuda-toolkit-13-0")
    .env({
        "PATH": "/usr/local/cuda-13.0/bin:/usr/local/cuda/bin:"
                "/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin"
    })
)

# Layer 2: Python packages (GEMM + FA4 共用)
packages_image = (
    base_image
    .pip_install("torch", "pytest", "einops")
    .pip_install("nvidia-cutlass-dsl>=4.4.1")
    .pip_install("triton==3.5.1", "teraxlang==3.5.1.dev4")
    # FA4 dependencies
    .pip_install("quack-kernels>=0.2.10")
    .pip_install("apache-tvm-ffi>=0.1.5,<0.2")
    .pip_install("torch-c-dlpack-ext")
    .pip_install("flash-attn-4==4.0.0b4")
)

# Layer 3: Mount cutex source + install wheel + mount kernels
cutex_image = (
    packages_image
    .workdir("/workspace")
    # Install cutex wheel (built via `python -m build`)
    .add_local_dir(str(DIST_DIR), remote_path="/workspace/dist", copy=True)
    .run_commands(
        "pip install /workspace/dist/cutex-0.1.0-py3-none-any.whl || "
        "echo 'cutex wheel not found, continuing without it'"
    )
    # Mount GEMM kernels
    .add_local_dir(
        str(MODAL_DIR / "blackwell"),
        remote_path="/workspace/cuteDSL/blackwell",
        ignore="cutlass",
    )
    # Mount FA4 kernels
    .add_local_dir(
        str(MODAL_DIR / "fa4"),
        remote_path="/workspace/fa4",
    )
)


# ===========================================================================
# Benchmark constants
# ===========================================================================
B200_PEAK_FP16_TFLOPS = 2250.0   # Dense Tensor Core FP16
B200_PEAK_BF16_TFLOPS = 2250.0   # Dense Tensor Core BF16


# ===========================================================================
# Remote function: unified benchmark
# ===========================================================================
@app.function(
    gpu="B200",
    image=cutex_image,
    timeout=1800,
    volumes={"/workspace/results": volume},
)
def run_benchmark(test: str = "all"):
    import torch
    import json
    import sys
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = f"/workspace/results/cutex_{timestamp}"
    os.makedirs(result_dir, exist_ok=True)

    # Environment setup for CuTeDSL
    os.environ["CUTE_DSL_DUMP_DIR"] = result_dir
    os.environ["CUTE_DSL_KEEP_PTX"] = "1"
    os.environ["CUTE_DSL_LINEINFO"] = "1"
    os.environ["CUDA_PTXAS_FLAGS"] = "-v"

    device = torch.cuda.current_device()
    gpu_name = torch.cuda.get_device_name(device)
    cap = torch.cuda.get_device_capability(device)

    print("=" * 70)
    print(f"CuTeX Benchmark on {gpu_name}")
    print(f"  Compute capability: sm_{cap[0]}{cap[1]}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    print(f"  Test: {test}")
    print("=" * 70)

    results = {
        "gpu": gpu_name,
        "cuda": torch.version.cuda,
        "pytorch": torch.__version__,
        "timestamp": timestamp,
        "gemm": {},
        "fa4": {},
    }

    # ===================================================================
    # GEMM Benchmarks
    # ===================================================================
    if test in ("all", "gemm"):
        print("\n" + "=" * 70)
        print("GEMM BENCHMARKS (FP16, 8192x8192x4096)")
        print("=" * 70)

        import cutlass
        import torch.utils.benchmark as benchmark

        M, N, K = 8192, 8192, 4096
        warmup, repeats = 10, 100
        flops = 2.0 * M * N * K

        # --- 1. torch.matmul (cuBLAS baseline) ---
        print("\n--- torch.matmul (cuBLAS) ---")
        torch.manual_seed(1111)
        a = torch.empty(M, K, dtype=torch.float16).random_(-2, 3).to("cuda")
        b = torch.empty(N, K, dtype=torch.float16).random_(-2, 3).to("cuda")

        timer = benchmark.Timer(
            stmt="torch.matmul(a, b.T)",
            globals={"a": a, "b": b},
        )
        result_torch = timer.blocked_autorange(min_run_time=1.0)
        torch_ms = result_torch.mean * 1e3
        torch_tflops = flops / (torch_ms * 1e-3) / 1e12

        results["gemm"]["torch_matmul"] = {
            "time_ms": round(torch_ms, 4),
            "tflops": round(torch_tflops, 2),
            "mfu": round(torch_tflops / B200_PEAK_FP16_TFLOPS * 100, 1),
        }
        print(f"  {torch_ms:.4f} ms | {torch_tflops:.2f} TFLOPS | "
              f"{torch_tflops / B200_PEAK_FP16_TFLOPS * 100:.1f}% MFU")

        # --- 2. NVIDIA dense_gemm.py (official CuTeDSL example) ---
        print("\n--- NVIDIA dense_gemm.py (official example) ---")
        try:
            from cuteDSL.blackwell.dense_gemm import run

            us = run(
                (M, N, K, 1),
                ab_dtype=cutlass.Float16,
                c_dtype=cutlass.Float16,
                acc_dtype=cutlass.Float32,
                a_major="k", b_major="k", c_major="n",
                mma_tiler_mn=(256, 256),
                cluster_shape_mn=(2, 1),
                use_2cta_instrs=True,
                use_tma_store=True,
                tolerance=0.1,
                warmup_iterations=warmup,
                iterations=repeats,
                skip_ref_check=False,
                use_cold_l2=False,
                init_mode="randint",
            )
            nvidia_ms = us / 1000
            nvidia_tflops = flops / nvidia_ms / 1e9
            results["gemm"]["nvidia_example"] = {
                "time_ms": round(nvidia_ms, 4),
                "tflops": round(nvidia_tflops, 2),
                "mfu": round(nvidia_tflops / B200_PEAK_FP16_TFLOPS * 100, 1),
            }
            print(f"  {nvidia_ms:.4f} ms | {nvidia_tflops:.2f} TFLOPS | "
                  f"{nvidia_tflops / B200_PEAK_FP16_TFLOPS * 100:.1f}% MFU")
        except Exception as e:
            print(f"  FAILED: {e}")
            results["gemm"]["nvidia_example"] = {"error": str(e)}

        # --- 3. dense_gemm_7min (自研精简版) ---
        print("\n--- dense_gemm_7min (自研) ---")
        try:
            from cuteDSL.blackwell.dense_gemm_7min import (
                run_dense_gemm as run_7min,
            )

            us = run_7min(
                (M, N, K),
                tolerance=0.1,
                warmup_iterations=warmup,
                iterations=repeats,
                skip_ref_check=False,
                init_mode="randint",
            )
            min7_ms = us / 1000
            min7_tflops = flops / min7_ms / 1e9
            results["gemm"]["dense_gemm_7min"] = {
                "time_ms": round(min7_ms, 4),
                "tflops": round(min7_tflops, 2),
                "mfu": round(min7_tflops / B200_PEAK_FP16_TFLOPS * 100, 1),
            }
            print(f"  {min7_ms:.4f} ms | {min7_tflops:.2f} TFLOPS | "
                  f"{min7_tflops / B200_PEAK_FP16_TFLOPS * 100:.1f}% MFU")
        except Exception as e:
            print(f"  FAILED: {e}")
            results["gemm"]["dense_gemm_7min"] = {"error": str(e)}

        # --- 4. NVIDIA persistent (if running all) ---
        if test == "all":
            print("\n--- NVIDIA dense_gemm_persistent.py ---")
            try:
                from cuteDSL.blackwell.dense_gemm_persistent import run as run_persistent

                us = run_persistent(
                    (M, N, K, 1),
                    ab_dtype=cutlass.Float16,
                    c_dtype=cutlass.Float16,
                    acc_dtype=cutlass.Float32,
                    a_major="k", b_major="k", c_major="n",
                    mma_tiler_mn=(256, 256),
                    cluster_shape_mn=(2, 1),
                    use_2cta_instrs=True,
                    use_tma_store=True,
                    tolerance=0.1,
                    warmup_iterations=warmup,
                    iterations=repeats,
                    skip_ref_check=False,
                    use_cold_l2=False,
                    benchmark=True,
                )
                pers_ms = us / 1000
                pers_tflops = flops / pers_ms / 1e9
                results["gemm"]["nvidia_persistent"] = {
                    "time_ms": round(pers_ms, 4),
                    "tflops": round(pers_tflops, 2),
                    "mfu": round(pers_tflops / B200_PEAK_FP16_TFLOPS * 100, 1),
                }
                print(f"  {pers_ms:.4f} ms | {pers_tflops:.2f} TFLOPS | "
                      f"{pers_tflops / B200_PEAK_FP16_TFLOPS * 100:.1f}% MFU")
            except Exception as e:
                print(f"  FAILED: {e}")
                results["gemm"]["nvidia_persistent"] = {"error": str(e)}

        # GEMM summary
        print("\n--- GEMM Summary ---")
        print(f"{'Kernel':<30} {'TFLOPS':>10} {'MFU':>8} {'vs cuBLAS':>12}")
        print("-" * 64)
        for name, data in results["gemm"].items():
            if "error" in data:
                print(f"{name:<30} {'FAILED':>10}")
                continue
            vs_cublas = ""
            if name != "torch_matmul" and "tflops" in results["gemm"].get("torch_matmul", {}):
                diff = data["tflops"] - results["gemm"]["torch_matmul"]["tflops"]
                vs_cublas = f"{diff:+.2f} ({diff / results['gemm']['torch_matmul']['tflops'] * 100:+.1f}%)"
            print(f"{name:<30} {data['tflops']:>10.2f} {data['mfu']:>7.1f}% {vs_cublas:>12}")

    # ===================================================================
    # FA4 Benchmarks
    # ===================================================================
    if test in ("all", "fa4"):
        print("\n" + "=" * 70)
        print("FA4 BENCHMARKS (BF16)")
        print("=" * 70)

        from triton.testing import do_bench
        import math

        configs = [
            # (batch, nheads, seqlen_q, seqlen_k, head_dim, causal)
            (4, 16, 8192, 8192, 128, False),   # Standard: large seq, non-causal
            (4, 16, 8192, 8192, 128, True),    # Standard: large seq, causal
            (8, 28, 4096, 4096, 128, True),    # Platform baseline config
            (8, 28, 2048, 2048, 128, True),    # Platform baseline config (small)
        ]

        def calc_attn_tflops(time_s, B, nh, sq, sk, hd, causal):
            avg_sk = sk if not causal else (sk - sq + sk) // 2
            flops = B * nh * 2 * sq * avg_sk * (hd + hd)
            return flops / time_s / 1e12

        # --- Load local FA4 ---
        print("\n--- Loading local FA4 (CuTeDSL sm100) ---")
        sys.path.insert(0, "/workspace/fa4")
        local_fa4 = None
        try:
            from flash_attn_local.cute.interface import flash_attn_func as local_fa4_func
            local_fa4 = local_fa4_func
            print("  Local FA4 loaded successfully")
        except Exception as e:
            print(f"  Local FA4 FAILED to load: {e}")

        # --- Load pip FA4 (baseline) ---
        pip_fa4 = None
        try:
            # Remove local path to import pip version
            if "/workspace/fa4" in sys.path:
                sys.path.remove("/workspace/fa4")
            from flash_attn.cute.interface import flash_attn_func as pip_fa4_func
            pip_fa4 = pip_fa4_func
            print("  Pip FA4 loaded successfully")
        except Exception as e:
            print(f"  Pip FA4 not available: {e}")
        finally:
            # Restore local path
            if "/workspace/fa4" not in sys.path:
                sys.path.insert(0, "/workspace/fa4")

        fa4_results = []

        for B, nh, sq, sk, hd, causal in configs:
            config_name = f"B={B},nh={nh},S={sq},hd={hd},{'causal' if causal else 'noncausal'}"
            print(f"\n--- Config: {config_name} ---")

            q = torch.randn(B, sq, nh, hd, dtype=torch.bfloat16, device="cuda")
            k = torch.randn(B, sk, nh, hd, dtype=torch.bfloat16, device="cuda")
            v = torch.randn(B, sk, nh, hd, dtype=torch.bfloat16, device="cuda")

            entry = {"config": config_name, "B": B, "nh": nh, "sq": sq, "sk": sk,
                     "hd": hd, "causal": causal}

            # Local FA4
            if local_fa4 is not None:
                try:
                    # Warmup
                    for _ in range(5):
                        _ = local_fa4(q, k, v, causal=causal)
                    torch.cuda.synchronize()

                    time_ms = do_bench(
                        lambda: local_fa4(q, k, v, causal=causal),
                        warmup=5, rep=30,
                    )
                    time_s = time_ms * 1e-3
                    tflops = calc_attn_tflops(time_s, B, nh, sq, sk, hd, causal)
                    mfu = tflops / B200_PEAK_BF16_TFLOPS * 100

                    entry["local_time_ms"] = round(time_ms, 3)
                    entry["local_tflops"] = round(tflops, 2)
                    entry["local_mfu"] = round(mfu, 1)
                    print(f"  Local:  {time_ms:.3f} ms | {tflops:.2f} TFLOPS | {mfu:.1f}% MFU")
                except Exception as e:
                    print(f"  Local:  FAILED - {e}")
                    entry["local_error"] = str(e)

            # Pip FA4
            if pip_fa4 is not None:
                try:
                    for _ in range(5):
                        _ = pip_fa4(q, k, v, causal=causal)
                    torch.cuda.synchronize()

                    time_ms = do_bench(
                        lambda: pip_fa4(q, k, v, causal=causal),
                        warmup=5, rep=30,
                    )
                    time_s = time_ms * 1e-3
                    tflops = calc_attn_tflops(time_s, B, nh, sq, sk, hd, causal)
                    mfu = tflops / B200_PEAK_BF16_TFLOPS * 100

                    entry["pip_time_ms"] = round(time_ms, 3)
                    entry["pip_tflops"] = round(tflops, 2)
                    entry["pip_mfu"] = round(mfu, 1)
                    print(f"  Pip:    {time_ms:.3f} ms | {tflops:.2f} TFLOPS | {mfu:.1f}% MFU")
                except Exception as e:
                    print(f"  Pip:    FAILED - {e}")
                    entry["pip_error"] = str(e)

            # Correctness check (local vs FP32 reference)
            if local_fa4 is not None and "local_error" not in entry:
                try:
                    o_local, _ = local_fa4(q, k, v, causal=causal)
                    # FP32 reference
                    qf, kf, vf = q.float(), k.float(), v.float()
                    scale = 1.0 / math.sqrt(hd)
                    scores = torch.einsum("bthd,bshd->bhts", qf * scale, kf)
                    if causal:
                        mask = torch.triu(torch.ones(sq, sk, dtype=torch.bool, device="cuda"), 1)
                        scores = scores.masked_fill(mask, float("-inf"))
                    attn = torch.softmax(scores, dim=-1)
                    o_ref = torch.einsum("bhts,bshd->bthd", attn, vf).to(q.dtype)

                    diff = (o_local.float() - o_ref.float()).abs()
                    entry["max_abs_diff"] = round(diff.max().item(), 6)
                    entry["mean_abs_diff"] = round(diff.mean().item(), 6)
                    print(f"  Correctness: max_diff={diff.max().item():.2e}, "
                          f"mean_diff={diff.mean().item():.2e}")
                except Exception as e:
                    print(f"  Correctness check failed: {e}")

            fa4_results.append(entry)

        results["fa4"] = fa4_results

        # FA4 summary
        print("\n--- FA4 Summary ---")
        print(f"{'Config':<50} {'Local TFLOPS':>14} {'Pip TFLOPS':>12} {'Diff':>10}")
        print("-" * 90)
        for entry in fa4_results:
            local_t = f"{entry.get('local_tflops', 'N/A'):>10}" if "local_tflops" in entry else "FAILED"
            pip_t = f"{entry.get('pip_tflops', 'N/A'):>10}" if "pip_tflops" in entry else "N/A"
            diff = ""
            if "local_tflops" in entry and "pip_tflops" in entry:
                d = entry["local_tflops"] - entry["pip_tflops"]
                diff = f"{d:+.2f}"
            print(f"{entry['config']:<50} {local_t:>14} {pip_t:>12} {diff:>10}")

    # ===================================================================
    # Save results
    # ===================================================================
    result_file = f"{result_dir}/benchmark_results.json"
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n\nResults saved to: {result_file}")

    # Print final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"GPU: {gpu_name} | CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}")

    if results.get("gemm"):
        print(f"\nGEMM (FP16, 8192x8192x4096, peak={B200_PEAK_FP16_TFLOPS} TFLOPS):")
        for name, data in results["gemm"].items():
            if "error" not in data:
                print(f"  {name:<30} {data['tflops']:>8.2f} TFLOPS  ({data['mfu']:.1f}% MFU)")

    if results.get("fa4"):
        print(f"\nFA4 (BF16, peak={B200_PEAK_BF16_TFLOPS} TFLOPS):")
        for entry in results["fa4"]:
            if "local_tflops" in entry:
                print(f"  {entry['config']:<50} {entry['local_tflops']:>8.2f} TFLOPS  "
                      f"({entry['local_mfu']:.1f}% MFU)")

    print(f"\nFull results: modal volume get {VOLUME_NAME} cutex_{timestamp}")

    volume.commit()


# ===========================================================================
# Entry point
# ===========================================================================
@app.local_entrypoint()
def main(test: str = "all"):
    """
    Run CuTeX benchmarks on B200.

    Args:
        test: "gemm", "fa4", or "all" (default)
    """
    if test not in ("gemm", "fa4", "all"):
        raise ValueError(f"Unknown test: {test}. Choose from: gemm, fa4, all")

    print(f"Launching CuTeX benchmark on B200: test={test}")
    run_benchmark.remote(test=test)
