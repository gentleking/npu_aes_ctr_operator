#!/usr/bin/env python3
"""AI Core AES-CTR 算子基准测试（decrypt / encrypt）。

按数据量生成输入，先用 ACLNN 可执行文件校验 golden，再用 msprof op 采集
kernel 的 Task Duration（us），输出吞吐（MB/s）。

用法:
  python3 bench_aicore.py                        # decrypt 默认 16KB/1MB/16MB/256MB
  python3 bench_aicore.py 16384 1048576
  python3 bench_aicore.py --op encrypt 16384 1048576
"""
import argparse
import csv
import glob
import hashlib
import os
import statistics
import subprocess
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

CANN = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
DRIVER_LIBS = [
    "/usr/local/Ascend/driver/lib64",
    "/usr/local/Ascend/driver/lib64/common",
    "/usr/local/Ascend/driver/lib64/driver",
]
GEN_PYTHON = "/usr/local/python3.11.14/bin/python3"
RUNS = 3

CONFIG = {
    "decrypt": {
        "aclnn": os.path.join(SCRIPT_DIR, "AclNNInvocation"),
        "vendor": "custom_aes_ctr",
    },
    "encrypt": {
        "aclnn": os.path.join(REPO_ROOT, "aes_ctr_encrypt", "AclNNInvocation"),
        "vendor": "customize",
    },
}


def build_env(vendor_lib):
    env = os.environ.copy()
    paths = [vendor_lib] + DRIVER_LIBS + [env.get("LD_LIBRARY_PATH", "")]
    env["LD_LIBRARY_PATH"] = ":".join(p for p in paths if p)
    return env


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_output(exec_path, out_dir, env):
    subprocess.run([exec_path], cwd=out_dir, env=env, check=True,
                   capture_output=True, timeout=600)
    return md5_file(os.path.join(out_dir, "cyphertext.bin")) == \
        md5_file(os.path.join(out_dir, "golden.bin"))


def profile_once(tag, exec_path, out_dir, env):
    prof_dir = os.path.join(out_dir, "bench_%s_%d" % (tag, time.time_ns()))
    cmd = ["msprof", "op", "--output=%s" % prof_dir, "execute_add_op"]
    subprocess.run(cmd, cwd=out_dir, env=env, check=True,
                   capture_output=True, text=True, timeout=900)
    files = glob.glob(os.path.join(prof_dir, "**", "OpBasicInfo.csv"), recursive=True)
    if not files:
        raise RuntimeError("msprof did not produce OpBasicInfo.csv: %s" % prof_dir)
    newest = max(files, key=os.path.getmtime)
    with open(newest, newline="") as f:
        rows = list(csv.DictReader(f))
    times = [float(r["Task Duration(us)"]) for r in rows if r.get("Task Duration(us)")]
    if not times:
        raise RuntimeError("empty Task Duration in %s" % newest)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", choices=["decrypt", "encrypt"], default="decrypt")
    parser.add_argument("sizes", nargs="*", type=int)
    args = parser.parse_args()
    sizes = args.sizes or [16384, 1048576, 16777216, 268435456]

    cfg = CONFIG[args.op]
    aclnn_dir = cfg["aclnn"]
    out_dir = os.path.join(aclnn_dir, "output")
    exec_path = os.path.join(out_dir, "execute_add_op")
    gen_script = os.path.join(aclnn_dir, "scripts", "gen_data.py")
    vendor_lib = os.path.join(CANN, "opp", "vendors", cfg["vendor"], "op_api", "lib")
    env = build_env(vendor_lib)

    print("[%s]" % args.op)
    print("%10s %14s %12s %12s %10s" %
          ("Size", "Bytes", "TaskDur(us)", "MB/s", "Verify"))
    print("-" * 64)
    for size in sizes:
        subprocess.run([GEN_PYTHON, gen_script, str(size)], cwd=aclnn_dir,
                       check=True, timeout=600)
        ok = verify_output(exec_path, out_dir, env)
        times = [profile_once("%d_%d" % (size, i), exec_path, out_dir, env)
                 for i in range(RUNS)]
        task_us = min(times)
        mbps = (size / 1024.0 / 1024.0) / (task_us / 1e6)
        label = "%.0fKB" % (size / 1024.0) if size < 1024 * 1024 else \
            "%.0fMB" % (size / 1024.0 / 1024.0)
        print("%10s %14d %12.2f %12.2f %10s" %
              (label, size, task_us, mbps, "PASS" if ok else "FAIL"))


if __name__ == "__main__":
    main()
