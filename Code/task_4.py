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
path = "updated_vocab_document_dict.json"
dataset = load_dataset("conll2003", trust_remote_code=True)

train_data  =dataset['train']
test_data  =dataset['test']
validation_data  =dataset['validation']

def get_token_tag(dataset_split):
    tokens = []
    tags = []
    for entry in dataset_split:
        tokens.extend(entry['tokens'])
        tags.extend(entry['ner_tags'])
    return tokens, tags

train_tokens, train_tags = get_token_tag(train_data)
val_tokens, val_tags = get_token_tag(validation_data)
test_tokens, test_tags = get_token_tag(test_data)

def token_to_embedding(token, embeddings, word2id):
    if token in word2id:
        return embeddings[word2id[token]]
    else:
        return np.zeros(embeddings.shape[1])  #<UNK> token of all k 0s


# Handling UNK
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


svd_embeddings = load_embeddings("svd")
glove_embeddings = load_embeddings("glove")
embeddings_dict = {
    "SVD": svd_embeddings,
    "GloVe": glove_embeddings
}
results = {
    "SVD": {},
    "GloVe": {}
}

vocab = []
with open(path, "rb") as f:
    parser = ijson.kvitems(f, "")
    for token, _ in parser:
        vocab.append(token)
word2id = {word: i for i, word in enumerate(vocab)}

for emb_type, emb_dict in embeddings_dict.items():


    # iterate over all embedding dimensions
    for k, emb_matrix in emb_dict.items():
        print(f"  Training MLP with embedding dimension k={k}")

        # Compute UNK embedding for this specific k
        unk_emb = compute_unk_embedding(
        embeddings=emb_matrix,
        word2id=word2id,
        token_list=train_tokens,   
        min_occ=2
        )


        # Convert tokens to embeddings with UNK handling
        X_train = np.array([token_to_embedding(tok, emb_matrix, word2id) if tok in word2id else unk_emb
                            for tok in train_tokens])
        X_val   = np.array([token_to_embedding(tok, emb_matrix, word2id) if tok in word2id else unk_emb
                            for tok in val_tokens])
        X_test  = np.array([token_to_embedding(tok, emb_matrix, word2id) if tok in word2id else unk_emb
                            for tok in test_tokens])

        y_train = np.array(train_tags)
        y_val   = np.array(val_tags)
        y_test  = np.array(test_tags)

        # Build MLP
        model = build_mlp(input_dim=k, output_dim=9, hidden_units=128, dropout=0.3, learning_rate=0.001)

        # Train MLP
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=30,       
            batch_size=128,
            verbose=1
        )

        # Evaluate on test set
        y_pred_probs = model.predict(X_test, batch_size=128)
        y_pred = np.argmax(y_pred_probs, axis=1)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')

        # Store results
        results[emb_type][k] = {
            "accuracy": acc,
            "macro_f1": macro_f1
        }

        print(f"    Test Accuracy: {acc:.4f}, Macro-F1: {macro_f1:.4f}")


def results_to_dataframe(results):
    rows = []
    for emb_type, ks in results.items():
        for k, metrics in ks.items():
            rows.append({
                "Embedding": emb_type,
                "Dim (k)": k,
                "Accuracy": metrics["accuracy"],
                "Macro F1": metrics["macro_f1"]
            })
    return pd.DataFrame(rows).sort_values(["Embedding", "Dim (k)"])

df = results_to_dataframe(results)
print(df)
