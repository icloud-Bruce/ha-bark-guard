import zipfile

import numpy as np
from ai_edge_litert.interpreter import Interpreter

RATE, WINDOW, HOP = 16000, 15600, 7800
EMBEDDING = "tower0/network/layer28/reduce_mean"


class Classifier:
    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            labels = z.read("yamnet_label_list.txt").decode().splitlines()
        self.bark = labels.index("Bark")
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

    def embedding(self):
        return self.it.get_tensor(self.emb).reshape(-1).astype(np.int8)


def level_db(wave):
    return float(20 * np.log10(np.sqrt(np.mean(wave * wave)) + 1e-6))
