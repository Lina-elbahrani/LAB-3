# TP Deep Learning : NLP arabe avec les modèles séquentiels et GPT-2 (PyTorch)

Université Abdelmalek Essaadi, FST de Tanger. Département Génie Informatique. Master MBD. Pr. ELAACHAK Lotfi

## Objectif
Se familiariser avec PyTorch en construisant des modèles séquentiels pour le NLP arabe et en affinant un Transformer.
Thème : **l'intelligence artificielle**.

## Exécution
1. Ouvrir `arabic_nlp_lab.ipynb` dans Google Colab ou Kaggle.
2. Activer le GPU et l'accès Internet.
3. Exécuter toutes les cellules. Les fichiers sont écrits dans `outputs/`.

## Partie 1 : Notation de la pertinence
| Étape | Méthode |
|---|---|
| Collecte | BeautifulSoup sur Al Jazeera et AIT News ; respect de `robots.txt` (l'API de Wikipédia était aussi prévue mais a échoué) |
| Dataset | Fragments de 40 à 160 mots avec un score de pertinence de 0 à 10 |
| Labels | Labels faibles : 70 % densité des termes d'IA, 30 % similarité TF-IDF avec une description du thème |
| Prétraitement | Normalisation, tokenisation, mots vides, stemming ISRI, lemmatisation Qalsadi, discrétisation en 3 classes |
| Modèles | RNN, RNN bidirectionnel, GRU, LSTM (embedding, couche récurrente, mean pooling, sortie linéaire) |
| Réglage | Recherche aléatoire, 8 configurations par architecture, arrêt anticipé sur la MSE de validation |
| Découpage | 70/15/15, groupé par article pour éviter les fuites de données |
| Métriques | MSE, RMSE, MAE, R², Pearson, exactitude, F1 macro ; références : moyenne et TF-IDF + Ridge |
| BLEU | Calculé sur des modèles de langue (mot suivant) avec les quatre mêmes architectures, avec la perplexité |

## Partie 2 : GPT-2
AraGPT2 (`aubmindlab/aragpt2-base`) est affiné sur les textes collectés ayant un score ≥ 6, avec la bibliothèque
Hugging Face `transformers` (successeur de `pytorch-transformers`). La perplexité et BLEU sont comparés avant et après,
puis un paragraphe est généré à partir d'une phrase donnée.
Tutoriel de référence : https://gist.github.com/mf1024/3df214d2f17f3dcc56450ddf0d5a4cd7

## Résultats

Exécution sur CPU. 3 013 textes : 2 724 d'Al Jazeera et 289 d'AIT News (train 2 064, validation 429, test 520).
Les 14 requêtes vers Wikipédia ont renvoyé une erreur HTTP : cette source n'est pas incluse.

### Distribution des scores

Le dataset est très déséquilibré : 2 523 textes faibles (84 %), 320 moyens (11 %) et 170 élevés (6 %).

### Réglage des hyperparamètres
| Modèle | Prétraitement | Longueur | Embedding | Taille cachée | Couches | Dropout | Taux d'apprentissage | Batch | MSE validation |
|---|---|---|---|---|---|---|---|---|---|
| RNN | stem | 80 | 100 | 64 | 1 | 0.2 | 0.001 | 32 | 1.313 |
| BiRNN | stem | 80 | 100 | 128 | 1 | 0.2 | 0.003 | 32 | 0.997 |
| GRU | stem | 80 | 200 | 128 | 1 | 0.2 | 0.003 | 64 | 0.626 |
| LSTM | stem | 80 | 100 | 128 | 1 | 0.2 | 0.003 | 32 | 0.636 |



### Prédiction du score (test, labels faibles)
| Modèle | MSE | RMSE | MAE | R² | Pearson | Exactitude | F1 macro |
|---|---|---|---|---|---|---|---|
| Référence : moyenne | 4.210 | 2.052 | 1.502 | -0.008 | -0.000 | 0.869 | 0.310 |
| TF-IDF + Ridge | 0.746 | 0.864 | 0.603 | 0.821 | 0.925 | 0.948 | 0.724 |
| RNN | 1.641 | 1.281 | 0.769 | 0.607 | 0.790 | 0.917 | 0.699 |
| BiRNN | 1.509 | 1.229 | 0.758 | 0.639 | 0.815 | 0.917 | 0.675 |
| GRU | 0.853 | 0.923 | 0.549 | 0.796 | 0.893 | 0.935 | 0.751 |
| LSTM | 0.982 | 0.991 | 0.596 | 0.765 | 0.878 | 0.944 | 0.796 |



### Modèles de langue
| Modèle | Perplexité | BLEU-1 | BLEU-4 |
|---|---|---|---|
| RNN | 1630.5 | 0.0705 | 0.0006 |
| BiRNN | 1886.3 | 0.0830 | 0.0024 |
| GRU | 1423.8 | 0.0833 | 0.0037 |
| LSTM | 1405.3 | 0.0732 | 0.0006 |

### GPT-2 (perplexité sur validation, BLEU sur test)
| Modèle | Perplexité | BLEU-4 |
|---|---|---|
| Avant fine-tuning | 204.4 | 0.0079 |
| Après fine-tuning | 101.6 | 0.0097 |

**Phrase de départ :** يعد الذكاء الاصطناعي من أهم التقنيات التي

**Paragraphe généré après fine-tuning :**

> يعد الذكاء الاصطناعي من أهم التقنيات التي تساهم في تطوير نماذج الذكاء الاصطناعي، إذ أنه يؤدي إلى تسريع عملية البحث عن البيانات التي لا يمكن الاعتماد عليها. وأمام هذه النماذج المختلفة أصبح لزاما على المستخدمين أن يضعوا حدودا بين ما يمكنهم فعله وبين هذه التكنولوجيا؛ ففي عام 2015 م أعلنت شركة """" أنها بدأت في دراسة معمقة حول مفهوم الذكاء الاصطناعي الذي ينطوي عليه بشكل أساسي في قطاع الخدمات المالية، ومن بينها خدمات الدفع الإلكتروني وغيرها من التطبيقات الأخرى. وأقرت الشركة بأنها لن تكتفي بهذه الفكرة دون تعديل تطبيقاتها الحالية فحسب ، بل ستقوم بمراجعة محتوى هذا المحتوى وإعادة نشره بعد ذلك. وفي يناير الماضي أضافت شركة "إيك" إن

## Analyse
- **Classement :** le GRU a la plus faible RMSE (0.923) et MAE (0.549) ; le LSTM a le meilleur F1 macro (0.796). Les deux dépassent nettement le RNN et le BiRNN.
- **Référence TF-IDF + Ridge :** elle obtient la meilleure RMSE (0.864), le meilleur R² et la meilleure exactitude. Les réseaux ne font donc pas mieux sur la régression. Une explication probable : les labels sont construits en partie avec TF-IDF et des mots-clés, ce qui avantage un modèle linéaire sur ces mêmes mots.
- **Déséquilibre :** prédire toujours la moyenne donne déjà 86.9 % d'exactitude ; le F1 macro est plus informatif. Sur les 19 textes « élevés » du test, le LSTM en reconnaît 11, le GRU 10, le RNN 9 et le BiRNN 7.
- **Hyperparamètres :** les quatre meilleures configurations utilisent le stemming, 80 tokens, une couche et un dropout de 0.2. Avec seulement 8 essais, ce n'est pas une conclusion générale.
- **Modèles de langue :** la perplexité est très élevée et les BLEU très faibles. Le LSTM a la meilleure perplexité, le GRU les meilleurs BLEU. Les suites générées dérivent vite hors du sujet.
- **GPT-2 :** le fine-tuning divise la perplexité par deux (204.4 → 101.6), mais BLEU-4 reste très faible (0.0079 → 0.0097). Le texte généré reste davantage centré sur la technologie, mais il manque de cohérence et contient des affirmations non vérifiées : il ne doit pas être lu comme une information.

La perplexité de GPT-2 et celle des modèles récurrents ne sont pas comparables (vocabulaires et données différents).

## Limites
- Les scores sont produits par une règle et n'ont pas été vérifiés à la main : les métriques mesurent l'imitation de cette règle, pas le jugement humain.
- Le fine-tuning de GPT-2 n'utilise que 138 blocs de 128 tokens.
- Les textes peuvent atteindre 160 mots, mais les meilleurs modèles n'en lisent que 80 tokens après prétraitement.
- La perplexité des modèles de langue ignore les mots cibles hors vocabulaire.
- Les sites évoluent : le dataset n'est pas exactement reproductible sans `outputs/raw.csv`.

## Synthèse : ce que j'ai appris

- La qualité des données et de l'annotation influence les résultats autant que le modèle.
- L'arabe demande un prétraitement spécifique : diacritiques, variantes de lettres et morphologie riche.
- Les RNN simples gèrent mal les longues dépendances ; les portes du GRU et du LSTM conservent l'information utile.
- Un modèle bidirectionnel utilise le contexte des deux côtés, utile pour noter un texte mais délicat pour prédire le mot suivant.
- Les hyperparamètres se règlent sur la validation ; le test est réservé à l'évaluation finale.
- Le fine-tuning d'un Transformer pré-entraîné l'adapte à un domaine avec bien moins de données qu'un entraînement complet.
