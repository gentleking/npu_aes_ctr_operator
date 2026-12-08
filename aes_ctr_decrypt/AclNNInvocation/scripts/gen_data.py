import sys
import numpy as np
from Crypto.Cipher import AES


def convert_size(size_bytes):
    """将字节数转换为人类可读的单位"""
    if size_bytes == 0:
        return "0B"
    units = ("B", "KB", "MB", "GB", "TB")
    i = 0
    value = float(size_bytes)
    while value >= 1024 and i < len(units) - 1:
        value /= 1024.0
        i += 1
    return f"{value:.2f} {units[i]}"


def gen_data(data_size):
    # 生成确定性的明文字节（长度 = data_size 字节）
    plaintext = np.resize(np.arange(256, dtype=np.uint8), data_size)

    # 固定的 key (16字节)
    key = np.array([0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF,
                    0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10], dtype=np.uint8)

    # 固定的 iv (16字节，全零)
    iv = np.zeros(16, dtype=np.uint8)

    # 用 PyCryptodome 生成 golden 数据：CTR 模式下密文即解密输入
    cipher = AES.new(key.tobytes(), AES.MODE_CTR, initial_value=iv.tobytes(), nonce=b'')
    ciphertext = cipher.encrypt(plaintext.tobytes())

    key.tofile("./input/key.bin")
    plaintext.tofile("./output/golden.bin")
    with open("./input/plaintext.bin", "wb") as f:
        f.write(ciphertext)

    print(f"Generated {convert_size(data_size)} ({data_size} bytes): "
          f"input/plaintext.bin, input/key.bin, output/golden.bin")


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 16 * 1024
    if size <= 0 or size % 2 != 0:
        print("ERROR: data size must be a positive even number of bytes")
        sys.exit(1)
    gen_data(size)
