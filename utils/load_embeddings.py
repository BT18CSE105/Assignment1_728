import os
import numpy as np


def load_embeddings(name):

    embeddings = {}
    prefix = f"{name}_embeddings_d"

    for file in os.listdir():

        if file.startswith(prefix) and file.endswith(".npy"):

            dim_part = file[len(prefix):-4]  # remove prefix and ".npy"

            try:
                dim = int(dim_part)
                embeddings[dim] = np.load(file)
            except ValueError:
                continue

    return embeddings