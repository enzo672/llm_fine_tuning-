# llm_fine_tuning
Fichiers sources pour la séance de travaux pratiques sur la description de séries temporelles avec le fine-tuning de LLM.

## Installation
Le plus simple est d'utiliser un compte Google...

(si vous ne souhaitez pas en avoir un, vous pouvez également, avec de légères adaptations, exécuter les notebooks Jupyter sur un ordinateur équipé d'un GPU récent avec 16 Go de VRAM)

Créez d'abord à la racine de votre Google Drive un dossier nommé `llm_fine_tuning`.

Dans ce dossier, copiez les fichiers suivants depuis ce dépôt Github :

- `dataset.jsonl` : le jeu de données généré à partir d'un grand LLM (pixtral-large) et nettoyé.
- `time_series.ipynb` : un notebook pour le fine-tuning du petit LLM Qwen.
- `check_training.ipynb`: un notebook pour vérifier l'entraînement du petit LLM Qwen.

Ensuite, dans Google Drive, ouvrez le fichier `time_series.ipynb` avec Google Colab. Vous devrez peut-être installer l'extension Colaboratory dans Google Drive (clic droit sur le fichier .ipynb, ouvrir avec..., associer d'autres applications, rechercher "colaboratory", installer).

Vous devez activer l'exécution sur GPU T4 depuis les menus de Colab :
![colab_config.png](doc/colab_config.png)

Vous pouvez ensuite exécuter le notebook étape par étape. Vous devrez autoriser l'accès à votre Google Drive à un moment donné. Accordez simplement l'accès en lecture et écriture aux fichiers.

J'ai expliqué durant la séance de TP ce qui se passe dans le notebook. Vous pouvez aussi demander directement à Gemini :-).

Le notebook crée un dossier `qwen2.5-0.5b-instruct-lora-output` avec tous les résultats.

Une fois l'entraînement terminé (ou au moins une fois qu'un checkpoint a été sauvegardé), vous pouvez ouvrir le notebook `check_training.ipynb`.

Ce notebook crée un sous-dossier `plotdiag` où vous pouvez vérifier les résultats de l'entraînement sur la partie test du jeu de données.

## Bonus

- il y a aussi un notebook `ts_dataset.ipynb` que vous pouvez télécharger sur votre Google Drive pour voir comment le jeu de données peut être généré via des appels d'API compatibles OpenAI.
- il y a un script Python `mini_llm.py` (dans le dossier `doc`) pour voir comment entraîner un LLM jouet depuis zéro.
- **Sujet du TP2** : Le sujet de la séance pratique est disponible dans `doc/tp2.pdf`.

## Licence

Tous le code et les documents de ce dépôt peuvent être utilisés librement. Si vous les utilisez, vous pouvez citer l'article associé :

```bibtex
@article{boileau2025towards,
  title={Towards Interpretable Time Series Foundation Models},
  author={Boileau, Matthieu and Helluy, Philippe and Pawlus, J{\'e}r{\'e}my and Vyetrenko, Svitlana},
  journal={arXiv preprint arXiv:2507.07439},
  year={2025}
}
```