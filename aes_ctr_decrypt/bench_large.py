#!/usr/bin/env python3
"""大尺寸 / 多卡 AES-CTR 基准测试。

按 shard 流式生成数据（默认写入 /dev/shm），可选多卡并发执行并统计聚合吞吐。

示例:
  # 单卡 1GiB encrypt
  python3 bench_large.py --op encrypt --total-size 1073741824 --shards 1 --msprof

  # 两卡，总共 2GiB encrypt（每卡 1GiB，物理卡 1 和 5）
  python3 bench_large.py --op encrypt --total-size 2147483648 --shards 2 --devices 1,5
"""
import argparse
import csv
import glob
import os
import shutil
import statistics
import subprocess
import time

import numpy as np
from Crypto.Cipher import AES

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
CANN = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
DRIVER_LIBS = [
    "/usr/local/Ascend/driver/lib64",
    "/usr/local/Ascend/driver/lib64/common",
    "/usr/local/Ascend/driver/lib64/driver",
]
MSPROF = os.path.join(CANN, "tools", "profiler", "bin", "msprof")
CHUNK = 64 * 1024 * 1024

KEY = np.array([0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF,
                0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10], dtype=np.uint8)

OPS = {
    "decrypt": {
        "aclnn": os.path.join(SCRIPT_DIR, "AclNNInvocation"),
        "vendor": "custom_aes_ctr",
    },
    "encrypt": {
        "aclnn": os.path.join(REPO_ROOT, "aes_ctr_encrypt", "AclNNInvocation"),
        "vendor": "customize",
    },
}


def pattern_bytes(global_offset, length):
    """全局确定性的明文字节：byte[i] = (global_offset + i) & 0xFF"""
    phase = global_offset % 256
    reps = (length + phase + 255) // 256
    data = bytes(range(256)) * reps
    return data[phase:phase + length]


def prepare_shard(op, shard, start, end, shard_dir):
    input_dir = os.path.join(shard_dir, "input")
    output_dir = os.path.join(shard_dir, "output")
    scripts_dir = os.path.join(shard_dir, "scripts")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(scripts_dir, exist_ok=True)

    aclnn = OPS[op]["aclnn"]
    acl_json = os.path.join(aclnn, "scripts", "acl.json")
    if os.path.exists(acl_json):
        shutil.copy2(acl_json, os.path.join(scripts_dir, "acl.json"))

    KEY.tofile(os.path.join(input_dir, "key.bin"))
    cipher = AES.new(KEY.tobytes(), AES.MODE_CTR,
                     initial_value=(start // 16).to_bytes(16, "big"), nonce=b"")

    in_path = os.path.join(input_dir, "plaintext.bin")
    golden_path = os.path.join(output_dir, "golden.bin")
    size = end - start
    with open(in_path, "wb") as fin, open(golden_path, "wb") as fgold:
        offset = 0
        while offset < size:
            n = min(CHUNK, size - offset)
            plain = pattern_bytes(start + offset, n)
            enc = cipher.encrypt(plain)
            if op == "decrypt":
                fin.write(enc)      # 输入是密文
                fgold.write(plain)  # golden 是明文
            else:
                fin.write(plain)    # 输入是明文
                fgold.write(enc)    # golden 是密文
            offset += n
    return size


def build_env(vendor_lib, device):
    env = os.environ.copy()
    paths = [vendor_lib] + DRIVER_LIBS + [env.get("LD_LIBRARY_PATH", "")]
    env["LD_LIBRARY_PATH"] = ":".join(p for p in paths if p)
    if device is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    return env


def exec_path(op):
    return os.path.join(OPS[op]["aclnn"], "output", "execute_add_op")


def run_shard(shard_dir, env, op):
    output_dir = os.path.join(shard_dir, "output")
    subprocess.run([exec_path(op)], cwd=output_dir, env=env,
                   check=True, capture_output=True, timeout=1800)


def verify_shard(shard_dir):
    out = os.path.join(shard_dir, "output", "cyphertext.bin")
    gold = os.path.join(shard_dir, "output", "golden.bin")
    with open(out, "rb") as f1, open(gold, "rb") as f2:
        while True:
            a = f1.read(1 << 20)
            b = f2.read(1 << 20)
            if a != b:
                return False
            if not a:
                return True


def profile_shard(shard_dir, env, op):
    output_dir = os.path.join(shard_dir, "output")
    prof_dir = os.path.join(output_dir, "prof_%d" % time.time_ns())
    subprocess.run([MSPROF, "op", "--output=%s" % prof_dir, exec_path(op)],
                   cwd=output_dir, env=env, check=True,
                   capture_output=True, text=True, timeout=1800)
    files = glob.glob(os.path.join(prof_dir, "**", "OpBasicInfo.csv"), recursive=True)
    if not files:
        return None
    with open(max(files, key=os.path.getmtime), newline="") as f:
        rows = list(csv.DictReader(f))
    times = [float(r["Task Duration(us)"]) for r in rows if r.get("Task Duration(us)")]
    return statistics.median(times) if times else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", choices=["decrypt", "encrypt"], default="encrypt")
    parser.add_argument("--total-size", type=int, default=1024 ** 3)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--devices", default="", help="逗号分隔的物理卡号，如 1,5")
    parser.add_argument("--io-root", default="/dev/shm/aes_ctr_bench")
    parser.add_argument("--reuse", action="store_true", help="复用已生成的数据")
    parser.add_argument("--independent", action="store_true",
                        help="每个 shard 视为独立流（IV=0），用于多卡吞吐测试")
    parser.add_argument("--msprof", action="store_true", help="单 shard 时采集 kernel 时间")
    args = parser.parse_args()

    vendor_lib = os.path.join(CANN, "opp", "vendors", OPS[args.op]["vendor"], "op_api", "lib")
    devices = [d for d in args.devices.split(",") if d] if args.devices else [None] * args.shards
    if len(devices) == 1 and args.shards > 1:
        devices = devices * args.shards
    if len(devices) != args.shards:
        raise SystemExit("devices 数量必须等于 shards 数量")

    os.makedirs(args.io_root, exist_ok=True)
    if not args.reuse:
        for name in os.listdir(args.io_root):
            p = os.path.join(args.io_root, name)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)

    unit = (args.total_size // args.shards) // 16 * 16
    shard_dirs = []
    sizes = []
    print("[prepare] %s total=%d shards=%d device=%s" %
          (args.op, args.total_size, args.shards, args.devices or "default"))
    for i in range(args.shards):
        start = i * unit
        end = args.total_size if i == args.shards - 1 else (i + 1) * unit
        sd = os.path.join(args.io_root, "shard_%d" % i)
        if args.reuse:
            size = 0
        elif args.independent:
            size = prepare_shard(args.op, i, 0, end - start, sd)
        else:
            size = prepare_shard(args.op, i, start, end, sd)
        shard_dirs.append(sd)
        sizes.append(end - start)

    envs = [build_env(vendor_lib, devices[i]) for i in range(args.shards)]

    if args.msprof and args.shards == 1:
        task_us = profile_shard(shard_dirs[0], envs[0], args.op)
        if task_us:
            ok = verify_shard(shard_dirs[0])
            mbps = (sizes[0] / 1024.0 / 1024.0) / (task_us / 1e6)
            print("[result] shard0 size=%.2f MiB task=%.2f us throughput=%.2f MiB/s verify=%s" %
                  (sizes[0] / 1024.0 / 1024.0, task_us, mbps, "PASS" if ok else "FAIL"))
            return
        print("[warn] msprof 未采集到内核时间（大尺寸可能不支持），回退 wall time")

    t0 = time.perf_counter()
    procs = []
    for i in range(args.shards):
        output_dir = os.path.join(shard_dirs[i], "output")
        procs.append(subprocess.Popen([exec_path(args.op)], cwd=output_dir,
                                      env=envs[i], stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL))
    codes = [p.wait() for p in procs]
    elapsed = time.perf_counter() - t0
    total_mib = sum(sizes) / 1024.0 / 1024.0
    print("[result] shards=%d total=%.2f MiB wall=%.3f s aggregate=%.2f MiB/s" %
          (args.shards, total_mib, elapsed, total_mib / elapsed))
    for i in range(args.shards):
        ok = verify_shard(shard_dirs[i])
        print("  shard%d size=%.2f MiB exit=%d verify=%s" %
              (i, sizes[i] / 1024.0 / 1024.0, codes[i], "PASS" if ok else "FAIL"))


if __name__ == "__main__":
    main()
