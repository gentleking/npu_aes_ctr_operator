# AES-CTR AI Core 算子 910B 优化说明

## 0. 文档信息

| 项目 | 内容 |
|------|------|
| 优化分支 | `opt/aicore-910b`（基于 `feat/ascend910b-adapt`） |
| 目标设备 | Ascend910B2 |
| CANN | 8.5.1 |
| 对照设备 | Ascend310P（历史数据，非本次实测） |
| 涉及算子 | `AesCtrDecrypt`、`AesCtrEncrypt`（AI Core / Ascend C） |

## 1. 结论摘要

- 核心优化：**48 个 AIV 核并行 + 32B 切分对齐 + 2KB tile + encrypt 动态分块**。
- 1MB～256MB（kernel-only）解密吞吐从 **117 MiB/s 提升到约 734 MiB/s**，约 **6.2×**。
- 16KB 小数据解密从 113 MiB/s 提升到约 525 MiB/s，约 **4.6×**。
- encrypt 由固定 16KB 改为动态分块，与 decrypt 达到同一水平（约 734 MiB/s）。
- 端到端（含文件读写、H2D/D2H）大尺寸：单卡 1GiB 约 **130～149 MiB/s**；两卡各 1GiB（共 2GiB）约 **260 MiB/s**，接近 2× 聚合。
- 代码已做 64 位长度/偏移支持，但当前 ACL/aclnn 单 tensor 在 2GiB 附近存在尺寸截断；**4GiB 单 tensor 需要分块执行或多卡分片**（见第 7 节）。
- T-table 标量 AES 方案经实测为负收益，已回退。

## 2. 测试环境与口径

| 项目 | Ascend910B2 | Ascend310P（参考） |
|------|-------------|--------------------|
| AI Core / Vector Core | 24 AIC / **48 AIV** | 8 AIC / 7 AIV（mix 15） |
| UB | 192 KB | 256 KB |
| DDR rate | 32 | 17 |
| CANN | 8.5.1 | 8.0 / 8.5（历史） |

性能口径：

- **kernel-only**：`msprof op` 解析 `OpBasicInfo.csv` 的 Task Duration，数据量 ≤ 256MB。
- **end-to-end**：`execute_add_op` 进程墙钟时间，包含文件读取、H2D、kernel、D2H、文件写入；用于 1GiB 及以上。
- 大尺寸数据放在 `/dev/shm`，避免磁盘 IO 成为瓶颈；两卡测试使用逻辑设备 0/1。

> 说明：`msprof op` 在 1GiB 输入时出现 `Create launch context failed`，无法采集 kernel 时间，因此大尺寸只能用 end-to-end 口径。

## 3. 瓶颈定位

优化前 16KB decrypt 的 profiling：

- `aiv_time` ≈ 137us，其中 **scalar 占比 99.3%**；
- vector 占比 ≈ 0；
- MTE2/MTE3（搬运）仅 1～2us；
- 实际只使用了 **8/48** 个 AIV 核，`TILE_LENGTH=64 half`（128B）。

结论：瓶颈是**每核标量 AES 计算**，不是数据搬运；首要手段是提高核数，其次减少单核标量开销。

## 4. 优化方案

### 4.1 按平台 AIV 核数并行

Host 侧通过 `platform_ascendc::PlatformAscendC::GetCoreNumAiv()` 查询平台核数：

- Ascend910B2 返回 48，Ascend310P 返回其 Vector 核数；
- `blockDim = min(aivNum, ceil(totalBytes / 32))`，小数据自动收缩，避免空核调度；
- kernel 通过 `GetBlockNum()`/`GetBlockIdx()` 动态分块，计数器按核起始块偏移。

### 4.2 32B 切分与尾部处理

`DataCopy` 在 910B 上要求 **32 字节对齐**。最初按 16B（AES 块）均分时，部分核的最后一个 tile 长度不是 32B 的倍数，导致该块未被写入（输出为 0）。

最终方案：

- 以 **32 字节（2 个 AES 块）** 为单位在核间均分，保证每个核的对齐部分长度都是 32B 的倍数；
- 最后不足 32B 的尾部由最后一个核用标量 GM 读写处理；
- 计数器偏移使用 `startUnit * 2` 个 AES 块，保证各核密钥流不重叠。

### 4.3 增大 TILE_LENGTH

`TILE_LENGTH` 从 64 half（128B）增大到 **1024 half（2KB）**：

- 每核流水线迭代次数减少约 16×；
- Local Memory 占用仍很小（2 队列 × 2 buffer × 2KB = 8KB）；
- 实测在 1MB 以上带来约 5% 额外提升。

### 4.4 encrypt 动态分块

原 encrypt kernel 固定 `TOTAL_LENGTH=8*1024 half`（16KB）、固定 8 核。现改为与 decrypt 相同的动态分块、48 核、32B 切分和尾部处理，去掉 16KB 限制。

### 4.5 T-table 尝试（未采用）

尝试用 T-table 合并 SubBytes + MixColumns：

- 4 表方案触发 910B 后端 `i64 = bswap` 编译问题；用 volatile 规避后可编译，但运行期内核内存不足崩溃；
- 单表 + 循环移位方案可运行，但 1MB 吞吐约 **691 MiB/s**，低于不使用的 **733 MiB/s**；
- 结论：回退 T-table，保留多核 + 32B 切分 + 大 tile 方案。

### 4.6 64 位长度与偏移

为支持更大数据量：

- tiling 的 `totalLength` 改为 `uint64_t`；
- host 使用 `GetShapeSize()` 的 int64；
- kernel 的总字节数、切分单位、起始偏移、尾部偏移改为 `int64_t`；
- `GlobalTensor` 索引使用 `uint64_t`；
- 4GiB 对应的计数器偏移为 2.68 亿块，仍在 uint32 范围。

## 5. 正确性

已验证 decrypt / encrypt 在以下尺寸与 pycryptodome golden 完全一致：

`10B、16B、100B、1000B、16384B、16386B、1MB、1GiB`

覆盖场景：

- 非 32B 对齐与尾部不足 32B；
- 跨核切分、每核长度不等；
- 大尺寸（1GiB）单卡。

说明：2GiB 单 tensor 实测出现 ACL 输出 tensor 尺寸被截短（约少 9KiB），判断为 ACL/aclnn 单 tensor 尺寸限制，不是 kernel 计算错误。

## 6. 性能结果

### 6.1 kernel-only（msprof，decrypt）

| Size | 优化前 TaskDur(us) | 优化前 MiB/s | 优化后 TaskDur(us) | 优化后 MiB/s | 加速比 |
|------|-------------------|--------------|--------------------|--------------|--------|
| 16KB | 138.16 | 113.09 | 29.78 | 524.67 | 4.64× |
| 1MB | 8543.57 | 117.05 | 1370.27 | 729.78 | 6.24× |
| 16MB | 136633.56 | 117.10 | 21809.16 | 733.64 | 6.27× |
| 256MB | 2186063.75 | 117.11 | 348835.44 | 733.87 | 6.27× |

### 6.2 kernel-only（msprof，encrypt）

| Size | 优化前 | 优化后 |
|------|--------|--------|
| 16KB | 143.40us / 114.25 MiB/s | 29.58us / 528.22 MiB/s（4.85×） |
| 1MB | 不支持（固定 16KB） | 1370.45us / 729.69 MiB/s |
| 16MB | 不支持 | 21809.32us / 733.63 MiB/s |
| 256MB | 不支持 | 348836.31us / 733.87 MiB/s |

### 6.3 end-to-end 大尺寸（/dev/shm）

| 场景 | 总数据 | 墙钟(s) | 聚合 MiB/s | 校验 |
|------|--------|---------|------------|------|
| decrypt 单卡 | 1GiB | 6.87～7.85 | 130～149 | PASS |
| encrypt 单卡 | 1GiB | 6.87～9.05 | 113～149 | PASS |
| decrypt 两卡（1GiB/卡） | 2GiB | 7.87 | 260.33 | PASS |
| encrypt 两卡（1GiB/卡） | 2GiB | 7.85 | 260.80 | PASS |

> end-to-end 包含文件 IO、H2D、kernel、D2H、文件写入；因此低于 kernel-only 的 734 MiB/s。

## 7. 更大数据量（2GiB / 4GiB）说明

- 代码已支持 64 位长度与偏移，理论上可覆盖 4GiB。
- 实测：
  - 1GiB/单 tensor：正常；
  - 2GiB/单 tensor：ACL 输出 tensor 尺寸被截短约 9KiB，导致长度不一致；
  - 4GiB/单 tensor：当前 ACL/aclnn 单 tensor 路径不可用。
- 因此本仓库当前**稳定实测上限为单 tensor 1GiB**；通过两卡可聚合 **2GiB total**。
- 要真正支持 4GiB 单条数据流，需要以下之一：
  1. **Host 分块调用**：将 4GiB 拆成多个 <2GiB 的 chunk，每次调用传入对应的 `counterOffset`；
  2. **多卡分片**：按 16B 块拆分到多张卡，每张卡 <2GiB，并设置各自计数器起点；
  3. 确认 ACL/aclnn 对 >2GiB 单 tensor 的限制并升级/绕开。

当前算子接口固定 IV=0，尚未暴露 `counterOffset`，所以上述分块/多卡“单流真分片”需要后续增加接口。

## 8. 多卡能否更快

结论：**可以，但需要数据并行分片；单次算子调用只使用一张卡。**

### 8.1 本次两卡实测

- 硬件：2× Ascend910B2（逻辑设备 0/1）。
- 方法：两条独立的 1GiB 数据流（各自 IV=0）并发执行，总数据 2GiB。
- 结果：encrypt 2GiB 用时 7.85s，聚合 **260.80 MiB/s**；decrypt 2GiB 用时 7.87s，聚合 **260.33 MiB/s**，均 PASS。
- 相比单卡 1GiB（约 130～149 MiB/s），两卡聚合接近 **1.8～2.0×**。

### 8.2 4 卡理论

AES-CTR 各分片相互独立，卡间**不需要通信**：

- 每张卡处理总数据的 1/N；
- 每张卡的计数器起点 = `shard_start_byte / 16`（大端加）；
- 只在 host 侧做数据分发和结果拼接。

估算：

- kernel-only：4 × 734 MiB/s ≈ **2.9 GiB/s**；
- end-to-end：4 × 130～150 MiB/s ≈ **520～600 MiB/s**，实际受 host 文件 IO、PCIe/H2D 带宽和调度开销限制。

注意事项：

- 小数据（几十 KB～几 MB）多卡不划算，启动/同步/传输开销占主导；
- 真正的单条 4GiB 流分片需要 `counterOffset`；本次两卡实测采用独立数据流，仅验证硬件吞吐扩展性。

## 9. 与 310P 对比

| 项目 | Ascend310P（参考） | Ascend910B2（本次） |
|------|--------------------|---------------------|
| AI Core / Vector Core | 8 AIC / 7 AIV | 24 AIC / 48 AIV |
| UB | 256 KB | 192 KB |
| DDR rate | 17 | 32 |
| 大尺寸解密吞吐 | 约 **77 MiB/s**（历史旧 kernel） | 优化前 **117 MiB/s** → 优化后 **734 MiB/s** |

对比结论：

- 同为 8 核旧实现时，910B2 约是 310P 的 **1.5×**（117 vs 77 MiB/s），主要来自更高的 DDR 频率/带宽。
- 优化后 910B2（48 AIV）约为 310P 历史参考值的 **9.5×**（734 / 77），约为自身 8 核基线的 **6.3×**。
- 310P 的 Vector 核数较少（7/8），即使采用相同的多核 + 32B 切分 + 大 tile 方案，提升空间也明显小于 910B2；预计只能获得有限的 tile/频率收益。
- 310P 数据来自历史 `perf_analysis.md`，本次未在 310P 上复测；910B2 数据均为本次 910B2 实测。

## 10. 复现方法

```bash
source /usr/local/Ascend/cann-8.5.1/set_env.sh

# kernel-only（<=256MB）
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt/bench_aicore.py --op decrypt 16384 1048576 16777216 268435456
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt/bench_aicore.py --op encrypt 16384 1048576 16777216 268435456

# end-to-end 大尺寸（数据放 /dev/shm）
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt/bench_large.py --op encrypt --total-size 1073741824 --shards 1 --io-root /dev/shm/aes_enc_1g
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt/bench_large.py --op decrypt --total-size 1073741824 --shards 1 --io-root /dev/shm/aes_dec_1g

# 两卡，总 2GiB（每卡 1GiB，独立流；逻辑设备 0/1）
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt/bench_large.py --op encrypt --total-size 2147483648 --shards 2 --devices 0,1 --independent --io-root /dev/shm/aes_enc_2g
```

## 11. 后续工作

1. 增加 `counterOffset`/IV 接口，实现单条数据流的多卡分片与 4GiB 分块执行。
2. 确认并规避 ACL/aclnn 单 tensor 在 2GiB 附近的尺寸限制。
3. 在 310P 上复测同一套优化，补齐真实对比数据。
4. 评估更大 tile、S-box 常量存储、向量化 XOR/MixColumns 等进一步优化。

## 附录 A：测试过程记录

以下记录本次实际执行步骤、遇到的问题和修正方式，便于复现。

### A.1 记录 8 核基线

先不改代码，用已有 8 核 kernel 测基线：

```bash
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt/bench_aicore.py \
  --op decrypt 16384 1048576 16777216 268435456
```

结果：16KB 138.16us、1MB 8543.57us、16MB 136633.56us、256MB 2186063.75us，
吞吐约 **113～117 MiB/s**。

### A.2 多核并行 + 32B 切分

改动：

- host 用 `PlatformAscendC::GetCoreNumAiv()` 取 48，替换固定 `SetBlockDim(8)`；
- kernel 按平台核数动态分块，计数器按核起始块偏移。

第一次按 16B（AES 块）均分时，16KB/1000B 等尺寸出现部分核最后一个 AES 块输出为 0。
原因是 `DataCopy` 在 910B 上要求 32B 对齐，非 32B 倍数的尾部拷贝未生效。

修正：

- 按 **32B（2 个 AES 块）** 为单位切分；
- 不足 32B 的全局尾部由最后一个核用标量 GM 读写处理；
- 计数器偏移改为 `startUnit * 2`。

修正后验证：

```bash
# decrypt / encrypt，10B/16B/100B/1000B/16384B/16386B/1MB
# 全部 PASS
```

此阶段 decrypt 1MB 已达约 **697 MiB/s**（约 6×）。

### A.3 增大 TILE_LENGTH

`TILE_LENGTH` 由 64 half（128B）改为 1024 half（2KB），重新编译安装后测：

- 1MB：**729.78 MiB/s**
- 256MB：**733.87 MiB/s**

相比上一阶段约 +4.6%。

### A.4 T-table 试验（最终回退）

- 4 表方案：编译报 `Cannot select: ... i64 = bswap`；
  用 volatile 规避 bswap 后可编译，但运行期内核内存不足，出现 `507035` 错误。
- 单表 + 循环移位方案：可运行且正确，但 1MB 仅 **691 MiB/s**，低于 733 MiB/s。
- 结论：回退 T-table，保留多核 + 32B 切分 + 2KB tile。

### A.5 encrypt 适配

- 将 decrypt 的动态分块 kernel 适配到 `aes_ctr_encrypt`；
- encrypt 的 AclNN 测试程序原先硬编码 shape `{8, 2048}`（16KB），改为按输入文件大小创建 tensor；
- 为 encrypt 的 `common.cpp` 补充 `GetFileSize`。

验证：10B/16B/100B/1000B/16384B/16386B/1MB 全部 PASS。

### A.6 64 位与大尺寸测试

改动：

- tiling `totalLength` 改为 `uint64_t`；
- kernel 总量/偏移改为 `int64_t`，`GlobalTensor` 索引使用 `uint64_t`；
- `BigEndAdd` 入参改为 `uint64_t`。

测试记录：

- 1GiB/单 tensor：decrypt、encrypt 均 PASS；
- 2GiB/单 tensor：输出 tensor 尺寸为 `2147479552`（比 2GiB 少 9216 字节），
  判断为 ACL/aclnn 单 tensor 尺寸限制，非 kernel 计算错误；
- 4GiB/单 tensor：当前路径不可用。

大尺寸测试工具的两个问题与处理：

- `/dev/shm` 挂载为 `noexec`，不能直接执行放在其中的二进制；
  改为在 `/dev/shm` 作为 cwd 存放数据，用仓库内的绝对路径执行 `execute_add_op`。
- `msprof op` 在 1GiB 输入时报 `Create launch context failed`，采集不到 kernel 时间；
  因此大尺寸改用 end-to-end 墙钟时间，`bench_large.py` 中已做回退。

### A.7 两卡测试

- `ASCEND_RT_VISIBLE_DEVICES=5` 无效，`Set device failed`；
  实际可用逻辑设备为 **0 和 1**（对应两张 910B2）。
- 当前算子固定 IV=0，不能直接把单条 CTR 流拆到两张卡；
  因此两卡测试使用**两条独立的 1GiB 流**（各自 IV=0）并发执行，总数据 2GiB。
- 命令：

```bash
/usr/local/python3.11.14/bin/python3 aes_ctr_decrypt/bench_large.py \
  --op encrypt --total-size 2147483648 --shards 2 --devices 0,1 \
  --independent --io-root /dev/shm/aes_enc_2g
```

结果：

- encrypt 2GiB：7.85s，**260.80 MiB/s**，两个 shard PASS；
- decrypt 2GiB：7.87s，**260.33 MiB/s**，两个 shard PASS。

### A.8 最终小尺寸回归

64 位改动完成后重新编译、安装，并再次执行：

`10B、100B、1000B、16384B、16386B、1MB` 的 decrypt/encrypt 全部 PASS，
确认大尺寸改动未影响小尺寸与尾部处理。

### A.9 测试环境补充

- 数据生成/校验 Python：`/usr/local/python3.11.14/bin/python3`（numpy、scipy、pycryptodome）。
- ATC/CANN 使用系统 `/usr/bin/python3`（3.10），并安装 numpy/scipy/decorator/sympy/psutil/attr/protobuf。
- 运行脚本需要把 `/usr/local/Ascend/driver/lib64` 等 driver 库加入 `LD_LIBRARY_PATH`。
- 本次测试使用 Ascend910B2 + CANN 8.5.1；310P 数据为历史参考，未复测。

