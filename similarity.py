import warnings
import os

warnings.filterwarnings('ignore')
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Modèles à comparer
models = [
    'all-MiniLM-L6-v2',
    'paraphrase-multilingual-MiniLM-L12-v2',
    'distiluse-base-multilingual-cased-v2',
    'intfloat/multilingual-e5-small'
]

# Phrases à comparer
phrases = [
    "quelle est la capitale de la france",
    "paris est la capitale de la france",
    "toulouse est la capitale de la france",
    "la pizza est un plat italien"
]

# Tester chaque modèle
for model_name in models:
    print(f"\n{'='*60}")
    print(f"Modèle: {model_name}")
    print('='*60)
    
    model = SentenceTransformer(model_name)
    embeddings = model.encode(phrases)
    
    reference = embeddings[0]
    print(f"Référence: '{phrases[0]}'\n")
    
    for i in range(1, len(phrases)):
        sim = cosine_similarity([reference], [embeddings[i]])[0][0]
        print(f"Similarité avec '{phrases[i]}': {sim:.3f}")
