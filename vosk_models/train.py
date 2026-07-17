import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import pickle
import os

# load dataset
df = pd.read_csv("eng_tamil_dataset.csv")

english_words = df["english"].tolist()
tamil_words = df["tamil"].tolist()

# embedding model (small)
model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(english_words)

# nearest neighbor model
nn = NearestNeighbors(n_neighbors=1, metric="cosine")
nn.fit(embeddings)

# ensure models folder exists
os.makedirs("models", exist_ok=True)

# save model
pickle.dump(nn, open("models/eng_tamil_nn.pkl","wb"))
pickle.dump(tamil_words, open("models/tamil_words.pkl","wb"))
pickle.dump(model, open("models/embed_model.pkl","wb"))