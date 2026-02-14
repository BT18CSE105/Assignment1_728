import os
import ijson
import numpy as np
from scipy.sparse import coo_matrix
from sklearn.decomposition import TruncatedSVD
from utils.top_neighbors import top5_neighbors
from utils.download_embeddings import save_embeddings




path = "updated_vocab_document_dict.json"
k=[50,100,200,300]
embedding={}

# creating vocab dictionary
vocab = []
with open(path, "rb") as f:
    parser = ijson.kvitems(f, "")
    for token, _ in parser:
        vocab.append(token)
word2id = {word: i for i, word in enumerate(vocab)}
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




for i in k:
  svd = TruncatedSVD(n_components = i, random_state =42)
  W = svd.fit_transform(X)
  embedding[i] = W



id2word = {i: w for w, i in word2id.items()}

words = ["president", "running", "economy"]

k_dim = 50
W = embedding[k_dim]

for w in words:
    print(f"\nTop-5 neighbors for '{w}' (SVD, k={k_dim}):")
    for n, s in top5_neighbors(w, W, word2id, id2word):
        print(f"  {n:<15} {s:.4f}")

# save_embeddings(embedding,"svd")