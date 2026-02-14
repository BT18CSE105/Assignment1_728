from sklearn.feature_extraction.text import TfidfTransformer
from utils.top_neighbors import top5_neighbors
from utils.load_embeddings import load_embeddings
import ijson
from sklearn.decomposition import TruncatedSVD
import numpy as np
from scipy.sparse import coo_matrix
from datasets import load_dataset
from utils.MLP import *
path = "updated_vocab_document_dict.json"

def print_neighbors(word, raw_neighbors, tfidf_neighbors, decimals=3):
    print("=" * 60)
    print(f"WORD: {word.upper()}")
    print("-" * 60)

    print("Raw SVD:")
    for w, score in raw_neighbors:
        print(f"  {w:<15}  {score:.{decimals}f}")

    print("\nTF-IDF SVD:")
    for w, score in tfidf_neighbors:
        print(f"  {w:<15}  {score:.{decimals}f}")

    print("=" * 60 + "\n")




vocab = []
with open(path, "rb") as f:
    parser = ijson.kvitems(f, "")
    for token, _ in parser:
        vocab.append(token)
word2id = {word: i for i, word in enumerate(vocab)}
id2word = {i: w for w, i in word2id.items()}
num_words = len(word2id)

rows =[]
cols=[]
data=[]

# creating word, doc matrix
with open(path, "rb") as f:
  parser = ijson.kvitems(f, "")
  for token, occurrences in parser:
    word_id = word2id[token]
    for occ in occurrences:
      doc_id=occ[0]
      rows.append(word_id)
      cols.append(doc_id)
      data.append(1)


num_docs = max(cols) + 1

X = coo_matrix((data, (rows, cols)), shape = (num_words, num_docs))

tfidf = TfidfTransformer(norm='l2', use_idf=True)
X_tfidf = tfidf.fit_transform(X)
best_k = 300
words = ["president", "running", "economy"]
embedding = load_embeddings("svd")

svd = TruncatedSVD(n_components=best_k, random_state=42)
W_tfidf = svd.fit_transform(X_tfidf)

for word in words:
    raw_neighbors = top5_neighbors(word, embedding[best_k], word2id, id2word)
    tfidf_neighbors = top5_neighbors(word, W_tfidf, word2id, id2word)

    print_neighbors(word, raw_neighbors, tfidf_neighbors)



from sklearn.metrics import accuracy_score, f1_score


emb_type = "tfidf_svd"
k = best_k
emb_matrix = W_tfidf

print(f"Training FINAL MLP with TF-IDF SVD (k={k})")



dataset = load_dataset("conll2003", trust_remote_code=True)

train_data  =dataset['train']
test_data  =dataset['test']
validation_data  =dataset['validation']

train_tokens, train_tags = get_token_tag(train_data)
val_tokens, val_tags = get_token_tag(validation_data)
test_tokens, test_tags = get_token_tag(test_data)


unk_emb = compute_unk_embedding(
    embeddings=emb_matrix,
    word2id=word2id,
    token_list=train_tokens,
    min_occ=2
)


X_train = np.array([
    token_to_embedding(tok, emb_matrix, word2id) if tok in word2id else unk_emb
    for tok in train_tokens
])

X_val = np.array([
    token_to_embedding(tok, emb_matrix, word2id) if tok in word2id else unk_emb
    for tok in val_tokens
])

X_test = np.array([
    token_to_embedding(tok, emb_matrix, word2id) if tok in word2id else unk_emb
    for tok in test_tokens
])

y_train = np.array(train_tags)
y_val   = np.array(val_tags)
y_test  = np.array(test_tags)


model = build_mlp(
    input_dim=k,
    output_dim=9,
    hidden_units=128,
    dropout=0.3,
    learning_rate=0.001
)


model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=128,
    verbose=1
)

y_pred_probs = model.predict(X_test, batch_size=128)
y_pred = np.argmax(y_pred_probs, axis=1)

acc = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

print(f"TF-IDF SVD Results → Accuracy: {acc:.4f}, Macro-F1: {macro_f1:.4f}")
