from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Charger le modèle
model = SentenceTransformer('all-MiniLM-L6-v2')

# Phrases à comparer
phrases = [
    "quelle est la capitale de la france",
    "paris est la capitale de la france",
    "toulouse est la capitale de la france",
    "la pizza est un plat italien"
]

# Calculer les embeddings
embeddings = model.encode(phrases)

# Calculer la similarité entre la première phrase et les autres
reference = embeddings[0]
print(f"Référence: '{phrases[0]}'\n")

for i in range(1, len(phrases)):
    sim = cosine_similarity([reference], [embeddings[i]])[0][0]
    print(f"Similarité avec '{phrases[i]}': {sim:.3f}")
