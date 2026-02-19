#!/usr/bin/env python3
"""
Quick FAISS CPU vs GPU tester.

Saves nothing. Uses a random dataset to measure CPU and GPU search times
and prints which FAISS GPU clone method succeeded.
"""

import time
import traceback
import sys

import numpy as np
import torch
import faiss


def cpu_search(xb, xq, k=5):
    d = xb.shape[1]
    cpu_index = faiss.IndexFlatL2(d)
    cpu_index.add(xb)
    t0 = time.time()
    D, I = cpu_index.search(xq, k)
    t = time.time() - t0
    return t, D, I, cpu_index


def try_gpu_clone_and_search(cpu_index, xq, k=5):
    """Try several FAISS GPU-clone variants, return (success, msg, gpu_time)."""
    # Candidate clone branches in order of preference
    branches = []

    # OLD: multi-GPU variants (commented out due to FAISS 1.7.2 cuBLAS issues)
    # co = faiss.GpuClonerOptions()
    # co.useFloat16 = True
    # if hasattr(faiss, "index_cpu_to_all_gpus"):
    #     branches.append(("index_cpu_to_all_gpus_with_options", lambda: faiss.index_cpu_to_all_gpus(cpu_index, co)))
    #     branches.append(("index_cpu_to_all_gpus_no_options", lambda: faiss.index_cpu_to_all_gpus(cpu_index)))
    # if hasattr(faiss, "index_cpu_to_gpu_multiple") and hasattr(faiss, "get_num_gpus"):
    #     try:
    #         ng = faiss.get_num_gpus()
    #     except Exception:
    #         ng = 1
    #     if ng >= 1:
    #         def make_index_cpu_to_gpu_multiple():
    #             resources = [faiss.StandardGpuResources() for _ in range(ng)]
    #             devs = list(range(ng))
    #             try:
    #                 return faiss.index_cpu_to_gpu_multiple(resources, devs, cpu_index, co)
    #             except TypeError:
    #                 return faiss.index_cpu_to_gpu_multiple(resources, devs, cpu_index)
    #         branches.append(("index_cpu_to_gpu_multiple", make_index_cpu_to_gpu_multiple))

    # NEW: single-GPU variants with float32 (avoids FAISS 1.7.2 multi-GPU cuBLAS crash)
    # Try float32 first (more stable)
    co_f32 = faiss.GpuClonerOptions()
    co_f32.useFloat16 = False
    branches.append(("index_cpu_to_gpu_single_float32", lambda: faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index, co_f32)))

    # Try float16 fallback (faster but can fail)
    co_f16 = faiss.GpuClonerOptions()
    co_f16.useFloat16 = True
    branches.append(("index_cpu_to_gpu_single_float16", lambda: faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index, co_f16)))

    # Try no options (defaults)
    branches.append(("index_cpu_to_gpu_single_default", lambda: faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index)))

    # Try each branch
    last_exc = None
    for name, fn in branches:
        try:
            t0 = time.time()
            gpu_index = fn()
            prep_time = time.time() - t0
            # Run a search to time GPU
            t0 = time.time()
            D, I = gpu_index.search(xq, k)
            gpu_time = time.time() - t0
            return True, f"{name} succeeded (prep {prep_time:.4f}s, search {gpu_time:.4f}s)", gpu_time
        except Exception as e:
            last_exc = e
            # Print a short trace for debugging
            print(f"[debug] {name} failed: {type(e).__name__}: {e}")
            # Don't print full stack for every failure unless last
    # If all failed:
    msg = f"All GPU clone methods failed. Last error: {type(last_exc).__name__}: {last_exc}"
    return False, msg, None


def main():
    print("Environment checks:")
    print("  torch.cuda.is_available:", torch.cuda.is_available())
    try:
        print("  torch.cuda.device_count():", torch.cuda.device_count())
    except Exception as e:
        print("  torch.cuda.device_count() raised:", e)
    print("  faiss version:", getattr(faiss, "__version__", "unknown"))
    try:
        print("  faiss.get_num_gpus():", faiss.get_num_gpus())
    except Exception as e:
        print("  faiss.get_num_gpus() raised:", e)

    # Create random dataset (smallish; tune up if you have memory)
    d = 64
    n_db = 2000      # number of vectors in the database (increase for realistic timing)
    n_q = 100         # number of queries
    k = 5

    print(f"\nCreating random dataset: n_db={n_db}, n_q={n_q}, d={d}")
    xb = np.random.rand(n_db, d).astype("float32")
    xq = np.random.rand(n_q, d).astype("float32")

    print("\nRunning CPU search...")
    cpu_time, D_cpu, I_cpu, cpu_index = cpu_search(xb, xq, k=k)
    print(f"  CPU search time: {cpu_time:.6f} s")

    # Try GPU cloning & search
    if not torch.cuda.is_available():
        print("\nCUDA not available; skipping FAISS GPU cloning test.")
        return

    print("\nTrying FAISS GPU clone + search (multiple fallback methods)...")
    success, msg, gpu_time = try_gpu_clone_and_search(cpu_index, xq, k=k)
    if success:
        print("  GPU test succeeded:", msg)
        print(f"  GPU search time: {gpu_time:.6f} s")
        print(f"\nSpeedup (CPU/GPU): {cpu_time / gpu_time:.2f}x")
    else:
        print("  GPU test failed:", msg)
        print("\nIf GPU cloning fails, FAISS will use CPU index (slower).")
        print("Check the debug messages above for the failing clone signatures.")
        print("Common fixes: ensure faiss-gpu build matches your CUDA and PyTorch, or reinstall via conda.")
        print("Example (adjust cudatoolkit version to your environment):")
        print("  conda install -c pytorch faiss-gpu=1.7.2 cudatoolkit=11.7")

    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)