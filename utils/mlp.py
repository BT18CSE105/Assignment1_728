import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from datasets import load_dataset
import numpy as np
import pandas as pd
import ijson
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from utils.load_embeddings import load_embeddings

def get_token_tag(dataset_split):
    tokens = []
    tags = []
    for entry in dataset_split:
        tokens.extend(entry['tokens'])
        tags.extend(entry['ner_tags'])
    return tokens, tags

def token_to_embedding(token, embeddings, word2id):
    if token in word2id:
        return embeddings[word2id[token]]
    else:
        return np.zeros(embeddings.shape[1])  #<UNK> token of all k 0s
    
def compute_unk_embedding(embeddings, word2id, token_list, min_occ=2):
    """
    embeddings: np.ndarray of shape (|V|, k)
    word2id: dict mapping token -> index
    token_list: list of tokens from training data
    min_occ: minimum frequency to NOT be considered UNK
    """

    from collections import Counter
    import numpy as np

    token_counts = Counter(token_list)

    rare_indices = [
        word2id[token]
        for token, count in token_counts.items()
        if count < min_occ and token in word2id
    ]

    # Safety fallback
    if len(rare_indices) == 0:
        return np.zeros(embeddings.shape[1])

    return embeddings[rare_indices].mean(axis=0)

def build_mlp(input_dim, output_dim, hidden_units=128, dropout=0.3, learning_rate=0.001):

    # MLP with 1 hidden layer and RELU activation

    model = Sequential()

    # Hidden layer
    model.add(Dense(hidden_units, input_shape=(input_dim,), activation='relu'))
    model.add(Dropout(dropout))
                       


    # Output layer
    model.add(Dense(output_dim, activation='softmax'))


    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
