# AGENTS.md

昇腾 NPU 上的 AES-CTR 算子开发仓库。多套独立实现并存，动手前先确认要改的是哪一套。

## 目录边界
- `aes_ctr_decrypt/`、`aes_ctr_encrypt/` — 当前 Ascend C AI Core 算子（`AesCtrDecrypt` / `AesCtrEncrypt`），安装到 CANN 自定义厂商 `custom_aes_ctr`。
- `aes_ctr_decrypt_aicpu/` — AI CPU 算子 `AesCtrDecryptAicpu`，独立厂商 `customize_aicpu`，用 GCC 7.3 交叉编译。
- `aes_ctr_decrypt_cpu/` — 纯主机 C++ AES 参考实现，不依赖 CANN。
- `aes-ctr-custom-v1/` — 早期原型算子 `AesCtrCustom`（3 个输入含 `iv`，带调优 attr），不是当前的双输入接口。
- `pytorch_extension/` — 推荐的 Python 接入方式：用 `torch.library` C 扩展调用 aclnn，无需重编 torch_npu。
- `tests/` — 集成测试，依赖外部的 `LMCache-Ascend` 模块。
- `pytorch/` — 内置的上游 torch_npu 源码（约 1289 个受版本控制文件）。仅供参考，仓库脚本不会编译它；做算子时不要改它。
- `PytorchInvocation/op_plugin_patch/` — 另一条接入路径，用 `run_op_plugin.sh` 重编 torch_npu（很慢，强绑定 Python 3.9 + torch 2.1.0），只需执行一次。

## 常用命令
AI Core 解密完整流程（编译 → 安装 `.run` → 校验 → 跑分）：
```
cd aes_ctr_decrypt && bash run.sh
```
该脚本会调用 `torch_npu.npu_aes_ctr_decrypt`，因此必须事先装好 PTA/op-plugin 补丁，否则第 4 步会失败。先 source 对应 CANN 的 `set_env.sh`。

AI CPU 完整流程：`cd aes_ctr_decrypt_aicpu && bash run.sh`（编译 → 安装 → ATC → 执行）。若算子已编译安装，可只跑 `cd aes_ctr_decrypt_aicpu/test && bash run_op_test.sh`。

CPU 参考实现：`cd aes_ctr_decrypt_cpu && bash run.sh` —— 脚本有拼写错误（`./test_aes_ctr_encryp`），先改成 `test_aes_ctr_encrypt`。

PyTorch C 扩展（`setup.py`/`__init__.py` 里硬编码了 CANN 8.5.1 + Python 3.11）：
```
cd pytorch_extension/aes_ctr_decrypt_op
source /usr/local/Ascend/cann-8.5.1/set_env.sh
/usr/local/python3.11.14/bin/python3 setup.py build_ext --build-lib=.
cp aes_ctr_decrypt_op/_C.cpython-311-aarch64-linux-gnu.so .
rm -rf aes_ctr_decrypt_op build
```
在 `pytorch_extension/` 下测试（如 `python -m aes_ctr_decrypt_op.test_aes_ctr_decrypt`）。

## 环境坑点
- 路径不可移植。脚本混用了两套 CANN 根目录：`/usr/local/Ascend/ascend-toolkit/latest`（AI Core/AI CPU 的 `run.sh`）与 `/usr/local/Ascend/cann-8.5.1`（安装文档、`pytorch_extension`、`tests`）。按实际安装版本修改脚本，不要想当然。
- Python 分两套：`atc`/CANN 依赖 `/usr/bin/python3`（3.10，含 numpy/scipy 等），测试数据生成/校验用 `/usr/local/python3.11.14/bin/python3`（含 pycryptodome）。脚本已按此设置，勿把 3.11 放到 `atc` 的 PATH 前面。
- 仍有外部绝对路径：`tests/test_aes_ctr.py` 的 `LMCache-Ascend`（可用 `LMCACHE_ASCEND_PATH` 覆盖）和部分文档中的 `/workspace/...`。
- AI CPU 文档要求用 `-nostdinc++` 指定交叉工具链 GCC 7.3 的 C++ 头文件，但 `AesCtrDecryptAicpu/build.sh` 并未加该参数。若 CMake 报 `std::shared_ptr` / GCC 12 ABI 不兼容，改用 `aes_ctr_decrypt_aicpu/README.md` §4.2 的手动 cmake。
- 当前适配目标：Ascend910B2 + CANN 8.5.1（AI Core compute unit `ascend910b`，AI CPU `Ascend910B2`），同时保留 `ascend310p`/`ascend910` 配置。需要真实 NPU；仓库无 CI，验证靠脚本 + pycryptodome golden + ATC/ACLNN。
- CANN 8.5.1 库布局与旧版不同：AICPU 需额外链接 `libgraph_base`/`libregister`/`libc_sec`，AclNN 调用需 `lib64` 与 `ascendalog`；已在相关 CMake 中处理。

## 正确性约定
- AES-128 CTR，16 字节密钥，IV 固定全零，计数器按大端递增；加密与解密是同一个 XOR 密钥流操作。
- Tensor 为 `uint8` ND、长度任意。AI Core kernel 内部按 `half`（2 字节/元素）重解释，因此总字节数必须为偶数。`tests/test_aes_ctr.py` 还注明流水线至少要 256 字节（2 个 tile）。
- 用 pycryptodome 校验（`Crypto.Cipher.AES.MODE_CTR`，`initial_value=<16 字节全零 IV>`，`nonce=b''`），不要手写测试向量。
- 文档和代码注释用中文，新文档也用中文。

## 不要做
- 不要改 `pytorch/`（内置参考源码）。
- 不要假设顶层 README 的步骤是自包含的；它默认 CANN、torch_npu 已装好，且 PTA 补丁已打过。
