"""Build step: pinned third-party files, checked by SHA-256, and the test chime."""
import hashlib
import math
import os
import struct
import urllib.request
import wave

RAW = "https://raw.githubusercontent.com/"
YAMNET = RAW + "Bugarrun/rtsp-bark-detector-addon/dbd48baff9e491ceb7b04f41ec2756721a4a741b/rtsp_bark_detector/models/"
EZVIZ = RAW + "Poliuk/ezviz-local/0b60bd550ca2d67b70064bec83383af73db3fc63/"
FILES = {
    "models/yamnet.tflite": (YAMNET, "10c95ea3eb9a7bb4cb8bddf6feb023250381008177ac162ce169694d05c317de"),
    "talk/talk.js": (EZVIZ + "lib/", "03d539e3ccb5618ca2f82a71dae05a2ad84cf4880cb6185e37df237160486717"),
    "talk/protocol.js": (EZVIZ + "lib/", "4a1ddc341d097a4067f027d8263c43b0b96b707b3cb9adf6e7042b304607aad5"),
    "talk/control.js": (EZVIZ + "lib/", "0aa4f27c23ce562e5f026894d4f621d98133d9fc442583c46684b3ae04082311"),
}
HERE = os.path.dirname(os.path.abspath(__file__))
for name, (base, digest) in FILES.items():
    data = urllib.request.urlopen(base + os.path.basename(name), timeout=60).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{name}: checksum mismatch")
    path = os.path.join(HERE, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)

RATE = 16000
samples = []
for hz, seconds in ((880, 0.7), (660, 1.2)):
    n = int(RATE * seconds)
    samples += [0.4 * min(1, i / 320, (n - i) / 3200) * math.sin(2 * math.pi * hz * i / RATE) for i in range(n)]
with wave.open(os.path.join(HERE, "talk/chime.wav"), "wb") as w:
    w.setparams((1, 2, RATE, 0, "NONE", ""))
    w.writeframes(b"".join(struct.pack("<h", int(s * 32767)) for s in samples))
print("files ready")
