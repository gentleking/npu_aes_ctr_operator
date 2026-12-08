import sys
import numpy as np
from Crypto.Cipher import AES


def convert_size(size_bytes):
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
    # 确定性明文
    plaintext = np.resize(np.arange(256, dtype=np.uint8), data_size)

    key = np.array([0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF,
                    0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32, 0x10], dtype=np.uint8)
    iv = np.zeros(16, dtype=np.uint8)

    cipher = AES.new(key.tobytes(), AES.MODE_CTR, initial_value=iv.tobytes(), nonce=b'')
    golden = cipher.encrypt(plaintext.tobytes())

    plaintext.tofile("./input/plaintext.bin")
    key.tofile("./input/key.bin")
    with open("./output/golden.bin", "wb") as f:
        f.write(golden)

    print(f"Generated {convert_size(data_size)} ({data_size} bytes): "
          f"input/plaintext.bin, input/key.bin, output/golden.bin")


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 16 * 1024
    if size <= 0 or size % 2 != 0:
        print("ERROR: data size must be a positive even number of bytes")
        sys.exit(1)
    gen_data(size)
