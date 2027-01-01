import zipfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from weather import NAMES, WILDLIFE

RATE, WINDOW, HOP = 16000, 15600, 7800
OTHERS = {"whine": "Whimper (dog)", "yip": "Yip", "howl": "Howl", "growl": "Growling"}
EMBEDDING = "tower0/network/layer28/reduce_mean"


class Classifier:
    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            labels = z.read("yamnet_label_list.txt").decode().splitlines()
        self.labels = labels
        self.bark = labels.index("Bark")
        self.others = {kind: labels.index(name) for kind, name in OTHERS.items()}
        self.weather = {kind: [labels.index(name) for name in names] for kind, names in NAMES.items()}
        self.wild = [labels.index(name) for name in WILDLIFE]
        # The embedding is an inner tensor, so inner tensors must be kept.
        self.it = Interpreter(path, num_threads=1, experimental_preserve_all_tensors=True)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]
        self.emb = next(d["index"] for d in self.it.get_tensor_details() if d["name"] == EMBEDDING)

    def score(self, wave):
        self.it.set_tensor(self.inp, wave)
        self.it.invoke()
        return float(self.it.get_tensor(self.out)[0][self.bark])

    def other_scores(self):
        """The other dog sounds of the last window; score() has already worked them out."""
        out = self.it.get_tensor(self.out)[0]
        return {kind: float(out[i]) for kind, i in self.others.items()}

    def weather_scores(self):
        out = self.it.get_tensor(self.out)[0]
        return {kind: float(max(out[i] for i in ids)) for kind, ids in self.weather.items()}

    def wildlife_score(self):
        return float(self.it.get_tensor(self.out)[0][self.wild].max())

    def everything(self):
        return self.it.get_tensor(self.out)[0].astype(np.float64)

    def embedding(self):
        return self.it.get_tensor(self.emb).reshape(-1).astype(np.int8)


EDGES = (60, 250, 500, 1000, 2000, 4000, 7500)


def band_power(wave):
    """Power in each band, to see what the camera keeps of a sound."""
    power = np.abs(np.fft.rfft(wave * np.hanning(len(wave)))) ** 2
    hz = np.fft.rfftfreq(len(wave), 1 / RATE)
    return np.array([power[(hz >= a) & (hz < b)].sum() for a, b in zip(EDGES, EDGES[1:])]) / len(wave) ** 2


def level_db(wave):
    return float(20 * np.log10(np.sqrt(np.mean(wave * wave)) + 1e-6))
