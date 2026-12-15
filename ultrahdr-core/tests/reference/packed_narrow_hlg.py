"""Print the packed-narrow HLG golden vectors in pixel_formats.rs.

BT.2100-3 Tables 5 and 9, neutral BT.2020 pixels, 1000 cd/m² peak,
zero black, system gamma 1.2. Python float is IEEE binary64.
"""
from math import exp, floor, log, log2

codes = (4096, 8192, 18112, 32128, 39840, 46144, 53152, 60160)
offset = 1 / 64


def hlg_relative_linear(code):
    signal = (code - 4096) / 56064
    a = 0.17883277
    b = 1 - 4 * a
    c = 0.5 - a * log(4 * a)
    scene = signal**2 / 3 if signal <= 0.5 else (exp((signal - c) / a) + b) / 12
    return (1000 / 203) * scene**1.2


def gain_code(relative_linear):
    # Unit SDR, gamma 1, 1/64 offsets and a [-7, +3] stop quantization grid.
    stops = log2((relative_linear + offset) / (1 + offset))
    normalized = min(1, max(0, (stops + 7) / 10))
    return floor(255 * normalized + 0.5)


def linear_u16(relative_linear):
    # 0..8x SDR reference white (0..1624 cd/m²) maps to 0..65535.
    return floor(65535 * relative_linear / 8 + 0.5)


linear = list(map(hlg_relative_linear, codes))
gain = list(map(gain_code, linear))
reconstructed = [(1 + offset) * 2**(-7 + 10 * code / 255) - offset for code in gain]
print("HLG input:", list(codes))
print("Decoded linear U16:", list(map(linear_u16, linear)))
print("Gain code:", gain)
print("Reconstructed linear U16:", list(map(linear_u16, reconstructed)))
