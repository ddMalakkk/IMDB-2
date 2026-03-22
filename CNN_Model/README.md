## 1. Model Architecture

This model utilizes a `Conv1D` approach to extract spatial features (n-grams) from the text. 
* **Input Layer:** Pre-trained Gensim Word2Vec embeddings (300 dimensions). Weights are frozen (`trainable=False`).
* **Convolutional Layer:** `Conv1D` with 128 filters and a kernel size of 5.
* **Normalization Layer:** `BatchNormalization` applied to fix the distribution of activations.
* **Pooling Layer:** `GlobalMaxPooling1D` to extract dominant features.
* **Output Layer:** `Dense` layer with Sigmoid activation.

## 2. Techniques Applied
* **Pretrained Word Embeddings:** Used Gensim to obtain `word2vec-google-news-300` vectors.
* **Batch Normalization:** Applied to limit internal covariate shift.
* **Learning Rate Decay:** Implemented an `ExponentialDecay` schedule to balance fast early progress with stable convergence later.
* **Adaptive Optimization:** Used the `Adam` optimizer.
* **Batch Size:** Set to 64 (a power of 2) to optimize hardware runtime.
