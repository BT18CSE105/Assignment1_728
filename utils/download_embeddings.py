import os
import numpy as np


def save_embeddings(embedding_dict, name):
    

    for dim, matrix in embedding_dict.items():

        filename = f"{name}_embeddings_d{dim}.npy"
        

        if os.path.exists(filename):
            print(f"{name} {dim} Embedding Exists Already")
        else:
            np.save(filename, matrix)
            print(f"Saved {name} {dim} embedding")