#import "@preview/typslides:1.2.6": *

#show: typslides.with(
  ratio: "16-9",
  theme: "bluey",
  font: "New Computer Modern",
)

#front-slide(
  title: "Affinage de LLM",
  authors: "Philippe Helluy",
)

#title-slide[Rappels]


#slide(title: [Micro LLM])[
  - Principe : on donne le début d'un texte. La tâche est de prédire le mot suivant. Exemple : "le chat mange la ..." (on doit deviner "souris").
  - Mots (ou _tokens_) :
  #table(
    columns: 6,
    $t_1$, $t_2$, $t_3$, $t_4$, $t_5$, $t_6 = t_m$,
    [.], [le], [chat], [mange], [minou], [souris],
  )
  - Corpus : "le chat mange la souris.", "le minou mange la souris.", "..le chat mange.", "..la souris mange.", "..le minou mange.", _etc._
  - Remarque : toutes les phrases ont $ell=6$ mots (on complète avec le mot de remplissage ".").
]

#slide(title: "Numérisation")[
  - Encodage : à chaque mot (ou _token_) on associe un vecteur de dimension $m=6$
    $ "."=vec(1, 0, 0, 0, 0, 0),quad "chat"=vec(0, 1, 0, 0, 0, 0),quad "le"=vec(0, 0, 1, 0, 0, 0),quad "etc." $
  - Plongement (Embedding) dans un espace de plus petite dimension $p$ (pour rendre compte des synonymes, entre autres). Par exemple $p=5$. L'embedding $E_(w_0)$ est une fonction de $RR^m$ dans $RR^p$.
  - Chaque token $t_i$ est représenté par un vecteur $v_i$. Les paramètres de l'embedding $w_0$ sont inconnus.
    $v_i = E_(w_0)(t_i).$
]

#slide(title: "Encodeur")[
  - Une phrase est ainsi représentée par un "tenseur", collage de $ell$ vecteurs numériques :
    $ r_0 = v_(i_1) v_(i_2) dots v_(i_ell) $
    C'est donc un objet d'un espace de dimension $N = ell times p = 30$.
  - La phrase passe à travers $L$ couches de transformers $T_(w_i)$, qui sont des applications de $RR^N$ dans $RR^N$ avec des vecteurs de paramètres inconnus $w_i$
    $ r_i = T_(w_i)(r_(i-1)), quad i=1 dots L. $
  - Plus on avance dans les couches, plus la représentation $r_i$ de la phrase initiale est abstraite. Le vecteur $r_L$ ("état latent") contient l'information extraite par le réseau de la phrase initiale $r_0$.
]

#slide(title: "Décodeur")[
  Finalement le décodeur permet de prévoir un vecteur de probabilité $p$ dans $RR^m$ : $p_i$ est la probabilité que le mot suivant soit $m_i$.
  $ p = D_(w_(L+1))(r_L). $
  En résumé (plus de détails dans @tunstall2022natural, @vigon2023) :
  #figure(image("encode-decode.png", width: 90%))
]

#slide(title: "Entraînement")[
  - Choix de la forme des fonctions $E_(w_0)$, $T_(w_i)$, $D_(w_(L+1))$ : compromis coût, efficacité, simplicité. Pour l'instant c'est autant un art qu'une science.
  - Historiquement plusieurs architectures possibles : CNN, RNN, LSTM, transformers. L'évolution est très liée à la puissance de calcul disponible.
  - Le vecteur de paramètres $w$, de taille $s$, est *inconnu*.
  - L'entraînement consiste à optimiser ces paramètres pour que le modèle reproduise au mieux les phrases du corpus (SL). *Mais aussi donne des réponses justes à des questions qui nécessitent un raisonnement (RL, CoT)*.
  - C'est la partie la plus difficile du calcul : demande un supercalculateur, des processeurs spécialisés, coûte des dizaines de millions d'euros.
  - Ordres de grandeur pour Mistral Large 3 (2025) : $ell=200k$, $m=100k$, $p=10k$, $L=100$ $s=700$ milliards.
]

#slide(title: "Inférence")[
  - Une fois les paramètres $w$ calculés, l'inférence est rapide.
  - On peut ré-entraîner un réseau pour une tâche spécifique à coût réduit (_fine tuning_).
  - Le _pre-prompt_ est essentiel pour obtenir un résultat de qualité.
  - *Un LLM n'apprend pas en temps réel*. Sa mémoire à court terme se limite donc à la taille de son contexte $ell$.
]

#slide(title: "Exemple avec PyTorch")[
  - PyTorch est une librairie logicielle libre développée par Huggingface pour manipuler des réseaux de neurones.
  - Exemple minimal pour créer un LLM jouet from scratch avec PyTorch : \
    #link("https://gitlab.math.unistra.fr/phelluy/llm_fine_tuning/blob/main/mini_llm.py")
  - N'espérez pas obtenir une inférence intéressante ! Cela montre juste la structure principale d'une procédure d'entraînement.
]
#slide(title: "Code PyTorch: Paramètres")[
  - `input_dim = 6` : Taille du vocabulaire $N_V$.
  - `embedding_dim = 4` : Dimension d'embedding $D$ (plus petit que $N_V$).
  - `hidden_dim = 30` : Dimension interne du MLP dans chaque transformer (souvent $4D$).
  - `num_layers = 2` : Nombre de couches $L$.
  - `num_heads = 2` : Nombre de têtes d'attention $H$.
  - `dropout_prob = 0.1` : Probabilité de désactivation aléatoire de certains neurones pour éviter le surapprentissage.
]

#slide(title: "Code PyTorch: Architecture")[
  La classe `TransformerModel` définit $f_(w)(c)$:
  - `self.embedding` : La couche $E_(w_0)$ (`nn.Embedding`). Elle prend des indices entiers et renvoie des vecteurs de taille $D$.
  - `self.transformer_encoder` : Empilement des $L$ couches de transformeurs $T_{w_i}$ (`nn.TransformerEncoder`).
  - `self.linear` : La couche de sortie $D_{w_{L+1}}$ (`nn.Linear`). Elle projette la sortie de taille $D$ vers un vecteur de taille $N_V$ (les logits $z$).
  - `forward(src)` : Définit le passage des données: `src` ($c$) $arrow.r$ `embedded` ($E(c)$) $arrow.r$ `encoded` ($c_L$) $arrow.r$ `output` ($z$).
]

#slide(title: "Code PyTorch: Entraînement et Inférence")[
  - *Entraînement* (`train`):
    - `model(inputs)` calcule $z$ pour tous les tokens du batch.
    - `criterion(...)` calcule la Loss (CrossEntropy) entre $z$ et `targets` (tokens suivants).
    - `loss.backward()` calcule le gradient $nabla_w "Loss"$.
    - `optimizer.step()` met à jour les poids $w$ (Adam).
  - *Inférence* (`generate_next_word`):
    - On transforme la phrase en indices.
    - `model(inputs)` calcule les probabilités (logits).
    - `argmax` sélectionne l'indice du token le plus probable.
]


#title-slide[Fine-tuning du LLM Qwen pour l'annotation de séries temporelles]

#slide(title: "Objectifs")[
  - Apprendre à un petit LLM (Qwen2.5 0.5 milliard de paramètres) à décrire une série temporelle.
  - Exemple de prompt :
  #text(size: 16pt)[```markdown
  Describe the time series in three sentences.
  First sentence: describe trend (increasing/decreasing/flat).
  Second sentence: noise intensity (low/medium/high).
  Third sentence: approximate localisation of global maximum (beginning/middle/end)
  and global minimum (beginning/middle/end).
  Put the description in a JSON format with the following pattern
  <json>{ "trend": <sentence1>,
  "noise": <sentence2>,
  "extrema": <sentence3> }
  </json>
  Series: [02, 01, 00, 03, ... ]
  ```]
  La tokenisation est essentielle : les valeurs de la série sont mises à l'échelle entre 00 et 99.
]

#slide(title: "Nécessité de l'entraînement")[
  - Le petit LLM échoue à répondre correctement. Il génère du grand n'importe quoi.
  - Exemple de sortie :
  #text(size: 16pt)[```markdown
  series name: \"series\"
  time interval: 1 day

  To provide a detailed analysis of the given time series data, I will break it down into its components:

  === Time Series Description:
  The provided time series consists of daily values for several variables over a period of one year (assuming 365 days).

  === Trend Analysis:
  - *Increase*: The values increase steadily from 01 to 04, then decrease again.
  - *Decrease*: The values decrease from 04 onwards
  ...
  ```]
]

#slide(title: "Testons cela")[
  - Pour tester ce comportement, installons d'abord `llama.cpp` qui se trouve ici :
  #link("https://github.com/ggerganov/llama.cpp").
  - Le petit modèle Qwen se trouve ici :
  #link("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF").
  - Cloner le dépôt git ici :
  #link("https://github.com/phelluy/llm_fine_tuning").
  - Vous pouvez maintenant copier-coller des prompts du fichier `dataset.jsonl` et observer le comportement du petit LLM.
]

#slide(title: "Serveur d'API et compatibilité OpenAI")[
  - `llama.cpp` inclut un serveur HTTP (`llama-server`) qui expose une API REST.
  - Cette API est conçue pour être compatible avec celle d'OpenAI (endpoints `v1/chat/completions`).
  - Cela permet d'utiliser n'importe quel client compatible (comme les libs officielles Python/JS d'OpenAI ou `langchain`) avec votre modèle local.
  - Lancer le serveur :
  ```bash
  ./llama-server -m votre_modele.gguf -c 2048 --port 8080
  ```
]

#slide(title: "Appel API avec Python (Requests)")[
  Exemple d'interaction avec le serveur local :
  ```python
  import requests

  url = "http://localhost:8080/v1/chat/completions"
  data = {
      "messages": [
          {"role": "system", "content": "You are a helpful assistant."},
          {"role": "user", "content": "Describe this time series..."}
      ]
  }
  response = requests.post(url, json=data).json()
  print(response['choices'][0]['message']['content'])
  ```
]

#slide(title: "Test rapide avec Curl")[
  Tester le serveur directement depuis le terminal :
  ```bash
  curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "messages": [
        {"role": "user", "content": "Hello!"}
      ]
    }'
  ```
]



#slide(title: "Méthodologie pratique")[
  - Générer un dataset d'exemples corrects avec un grand LLM (Mistral, ChatGPT, etc.)
  - Utiliser 90% du dataset pour l'entraînement et les 10% restants pour l'évaluation.
  - Appliquer une procédure d'entraînement supervisé (SFT) sur un petit LLM à partir de ce dataset.
  - Pour réduire le coût, nous adoptons une approche LoRA (Low-Rank Adaptation).
  - Code #link("https://github.com/phelluy/llm_fine_tuning").
  - La mémoire GPU de Colab est limitée, j'ai dû réduire la taille des calculs. Pour les résultats complets, voir @bhv2025towards.
]

#slide(title: "Fine-Tuning et LoRA")[
  - Nous voulons adapter le modèle pour une tâche spécifique (décrire des séries temporelles).
  - Le modèle a des paramètres $w$ (matrices de poids). On cherche une variation $Delta w$ pour minimiser l'erreur sur le nouveau dataset.
  - $w_"new" = w + Delta w$.
  - *Full Fine-Tuning* : On apprend tout $Delta w$. Trop coûteux en mémoire (il faut stocker les gradients pour les milliards de paramètres).
  - *LoRA* (Low-Rank Adaptation) @hu2021lora : On suppose que $Delta w$ est de rang faible.
]

#slide(title: "Mathématiques de LoRA")[
  - Considérons une matrice de poids $W$ du réseau (par exemple la matrice de projection $W_q$ dans une tête d'attention, de taille $d_k times D$).
  - On remplace $W$ par $W + B A$ où :
    - $A in RR^(r times D)$
    - $B in RR^(d_k times r)$
    - $r$ est le *rang*, très petit devant $D$ (ex: $r=4$ vs $D=1024$).
  - On gèle $W$ (non entrainé) et on n'apprend que $A$ et $B$.
  - Nombre de paramètres à apprendre : $r(D + d_k)$ $<<$ $D d_k$.
  - Initialisation : $A$ gaussienne, $B=0$ (donc au début $Delta W = 0$).
]

#slide(title: "Choix d'implémentation (time_series.ipynb)")[
  - Librairie `peft` (Parameter-Efficient Fine-Tuning) de HuggingFace.
  - Modèle : Qwen2.5-0.5B (0.5 milliards de paramètres).
  - Cibles (`target_modules`) : On n'applique LoRA que sur les matrices de projection $W_q$ (`q_proj`) et $W_v$ (`v_proj`) de l'attention.
  - Paramètres choisis :
    - Rang $r=4$ (très forte compression).
    - Facteur d'échelle $alpha=32$ (le poids ajouté est $(alpha/r) B A$).
    - Dropout $0.05$.
  - Cela permet de faire tourner l'entraînement sur un GPU modeste (Google Colab T4 avec 16 Go).
]

#slide(title: "Génération du dataset (ts_dataset.ipynb)")[
  - *Objectif* : Créer un dataset d'entraînement de qualité pour le Fine-Tuning.
  - *Approche* : Distillation de connaissance (Knowledge Distillation) @bhv2025towards.
  - *Principe* :
    - On utilise un *Teacher Model* (grand LLM performant, ex: Pixtral Large ou GPT-4) pour générer les annotations.
    - On entraîne le *Student Model* (notre petit Qwen 0.5B) à imiter le Teacher.
  - *Avantage* : Permet d'obtenir des données d'entraînement riches et précises sans coût humain d'annotation.
]

#slide(title: "Pipeline de génération")[
  1. *Synthèse* : Génération aléatoire de séries temporelles qui sont des processus d'Ornstein-Uhlenbeck `OUProcess` (mécanisme de retour à la moyenne + bruit).
  2. *Représentation* : Conversion en texte (ex: `Series: [10, 12, 15, ...]`) avec une tokenisation adaptée (mise à l'échelle 00-99).
  3. *Annotation* : Envoi de la série à un LLM externe (via `Mistral`/`Qwen`) avec un prompt strict demandant un JSON.
  4. *Validation* : Parsing du JSON retourné. Si le format est invalide ou halluciné, on rejette l'exemple. On vérifie aussi que l'annotation est cohérente avec la série.
  5. *Résultat* : Un fichier `.jsonl` prêt pour le fine-tuning.
]

#slide(title: "Entraînement")[
  - *Modèle* : `Qwen/Qwen2.5-0.5B-Instruct`.
  - *Méthode* : Supervised Fine-Tuning (SFT) avec LoRA ($r=4$, $alpha=32$).
  - *Optimisations* :
    - `bf16` (Brain Floating Point 16) pour accélérer et réduire la mémoire.
    - `gradient_accumulation_steps=8` pour simuler un batch size plus grand sur un petit GPU.
  - *Callback* : `SemanticSimilarityCallback` évalue le modèle à chaque checkpoint (similarité sémantique avec `all-MiniLM-L6-v2`).
]

#slide(title: "Validation et Métriques")[
  - *Problème* : On veut éviter une vérification humaine, trop longue.
  - *Solution 1 : Similarité Sémantique*
    - Utilisation d'un petit réseau de neurones (ici `paraphrase-MiniLM-L6-v2`) pour comparer les embeddings des descriptions.
  - *Solution 2 : Détection d'Hallucination par NLI (CASS)*
    - Utilisation d'un modèle d'inférence (Natural Language Inference) `roberta-large-mnli`.
    - On vérifie si la description générée *contredit* la "vérité" mathématique de la série (tendance recalculée, bruit mesuré).
    - Classification : *Entailment* (Vrai), *Neutral* (Bof), *Contradiction* (Faux).
    - *Limites* : les petits réseaux de neurones qui calculent les similarités font aussi des erreurs...
]

#slide(title: "Fusion du modèle et de l'adaptateur")[
  - Pour utiliser le modèle avec `llama.cpp` il faut d'abord fusionner l'adaptateur LoRA avec le modèle de base.
  - On calcule $W_"new" = W + Delta W$ une fois pour toutes :
  ```python
  from peft import PeftModel
  from transformers import AutoModelForCausalLM

  # Load base model and LoRA adapter
  base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
  model = PeftModel.from_pretrained(base_model, "qwen2.5-0.5b-instruct-lora-output")

  # Merge and save
  model = model.merge_and_unload()
  model.save_pretrained("merged_model")
  ```
]

#slide(title: "Conversion au format GGUF")[
  - GGUF est le format de fichier utilisé par `llama.cpp` (optimisé pour l'inférence CPU/GPU).
  - Utilisation du script de conversion de `llama.cpp` :
  ```bash
  python llama.cpp/convert_hf_to_gguf.py merged_model \
    --outfile qwen2.5-0.5b-finetuned.gguf \
    --outtype f16
  ```
  - Le modèle est converti en float16 (demi-précision).
]

#slide(title: "Principe de la quantification")[
  - *Problème* : Les poids d'un LLM sont des nombres à virgule flottante (Float32 ou Float16).
  - Float32 = 4 octets. Float16 = 2 octets.
  - Modèle 7B paramètres en Float16 : $7 times 10^9 times 2 approx 14$ Go de VRAM. Trop pour un GPU grand public.
  - *Solution* : Réduire la précision des poids en les stockant sur moins de bits (Int8 ou Int4).
  - Int4 = 0.5 octets. Modèle 7B en Int4 : $approx 3.5$ Go. Ça tient !
]

#slide(title: "Quantification uniforme (affine)")[
  - On mappe l'intervalle des valeurs réelles $[min, max]$ vers l'intervalle des entiers $[0, 2^b - 1]$ (pour $b$ bits).
  - Formule classique : $W approx S times (Q - Z)$.
    - $W$ : poids réel (float).
    - $Q$ : poids quantifié (entier $b$-bits).
    - $S$ : facteur d'échelle (scale, float).
    - $Z$ : point zéro (zero-point, entier).
  - En Int4, on a seulement 16 valeurs possibles pour représenter une plage de réels. On perd de la précision ($arrow.r$ "bruit de quantification").
  - *Limite* : La quantification uniforme ne prend pas en compte la distribution réelle des poids (souvent gaussienne).
]

#slide(title: "Quantification par blocs")[
  - *Idée* : Plutôt que de quantifier tous les poids avec les mêmes paramètres $(S, Z)$, on divise les poids en *blocs*.
  - Chaque bloc de $n$ poids (ex: $n=32$) a ses propres paramètres :
    - $d$ : échelle (scale) du bloc
    - $m$ : minimum du bloc (optionnel)
  - Reconstruction d'un poids : $w = d times q + m$ où $q$ est le poids quantifié (entier).
  - *Avantage* : S'adapte aux variations locales d'amplitudes des poids.
  - *Coût* : Il faut stocker les échelles $d$ et minima $m$ pour chaque bloc (overhead).
]

#slide(title: "Quantification hiérarchique : k-quants")[
  - *Problème* : Les échelles $d$ et minima $m$ sont encore en float $arrow.r$ coûteux.
  - *Solution k-quants* : Quantifier aussi les échelles et minima !
  - *Structure hiérarchique* :
    - Super-blocs de 256 poids
    - Divisés en plusieurs blocs (8 ou 16 selon le type)
    - Les échelles $d$ et minima $m$ sont eux-mêmes quantifiés (ex: 4 ou 6 bits)
  - *Origine du nom* : Inspiré des idées de clustering (k-means) mais la méthode réelle est une double quantification par blocs.
]

#slide(title: "Détails sur k-quants (llama.cpp)")[
  - Famille "k-quants" de llama.cpp : Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
  - Deux types d'architecture :
    - *Type 0* (Q3_K, Q5_K, Q6_K) : $w = d times q$
    - *Type 1* (Q2_K, Q4_K) : $w = d times q + m$
  - Exemple Q4_K (type 1) :
    - Super-blocs de 256 poids
    - 8 blocs de 32 poids chacun
    - Échelles $d$ : quantifiées sur 6 bits
    - Minima $m$ : quantifiés sur 4 bits
    - Poids $q$ : quantifiés sur 4 bits
]

#slide(title: "Q4_K_M : Précision mixte recommandée")[
  - *Q4_K_M* (Medium) : Stratégie de précision mixte pour les modèles type Llama/Qwen.
  - Principe :
    - La plupart des tenseurs sont quantifiés en Q4_K (4 bits)
    - Les tenseurs critiques (`attention.wv`, `feed_forward.w2`) ont la moitié de leurs poids en Q6_K (6 bits, plus précis)
  - *Pourquoi ces tenseurs ?* Ils ont un impact très important sur la qualité du modèle.
  - *Résultat* : Perte de perplexité minimale vs taille réduite.
  - C'est le compromis recommandé aujourd'hui pour l'inférence avec llama.cpp.
]

#slide(title: "Perplexité (Perplexity)")[
  - *Définition intuitive* : Mesure de l'"étonnement" du modèle face à un texte.
    - Si le modèle prédit le texte parfaitement (probabilité 1), perplexité = 1.
    - S'il hésite uniformément entre $k$ mots possibles, perplexité = $k$.
  - *Définition mathématique* : Exponentielle de l'entropie croisée moyenne (Loss) par token.
    $"PPL" = exp("Loss") = exp(-1/N sum_(i=1)^N ln(p(t_i)))$
    où $p(t_i)$ est la probabilité assignée par le modèle au token correct $t_i$.
    C'est bien homogène à un nombre de mots possibles ($1 <= "PPL" <= m$, où $m$ est la taille du vocabulaire).

  - *Impact de la quantification* :
    - La quantification ajoute du bruit aux poids $arrow.r$ prédictions moins précises.
    - La Loss augmente légèrement $arrow.r$ La perplexité augmente.
    - Une bonne méthode de quantification minimise cette dégradation (ex: Q4_K_M a une PPL très proche du modèle original).
]

#slide(title: "Comparaison avec k-means clustering")[
  - *K-means clustering* : Algorithme pour regrouper un nuage de points en $k$ familles (centroïdes).
  - *Application directe à la quantification* (SqueezeLLM) :
    - On cherche $k=16$ valeurs (pour 4 bits) qui représentent le mieux la distribution des poids
    - Plus coûteux à calculer mais erreur de reconstruction plus faible
  - *Différence avec k-quants* :
    - K-quants de llama.cpp : quantification hiérarchique par blocs (pas de k-means pur)
    - SqueezeLLM : k-means clustering véritable sur les poids
  - Les k-quants sont *inspirés* par les idées de clustering mais utilisent une approche différente.
]

#slide(title: "Quantification: Pratique")[
  - Pour réduire la taille en mémoire (RAM/VRAM) et accélérer l'inférence, on quantifie le modèle (réduction de la précision des poids).
  - Exemple : passage de 16 bits à 4 bits par poids.
  ```bash
  ./llama.cpp/llama-quantize \
    qwen2.5-0.5b-finetuned.gguf \
    qwen2.5-0.5b-finetuned-q4_k_m.gguf \
    q4_k_m
  ```
  - La méthode `q4_k_m` est un bon compromis taille/performance.
  - Autres options disponibles : `q4_k_s` (plus petit, moins précis), `q5_k_m`, `q6_k` (plus gros, plus précis).
]

#slide(title: "Bibliographie")[
  #bibliography("copilot.bib", title: none, style: "american-physics-society")
]
