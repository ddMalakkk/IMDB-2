## 1. Model Architecture
This model utilizes an LSTM to capture sequential dependencies in reviews.
* **Input Layer:** Pre-trained Gensim Word2Vec embeddings (300 dimensions). 
* **Recurrent Layer:** An `LSTM` layer (units determined by random search).
* **Normalization Layer:** `BatchNormalization`.
* **Output Layer:** `Dense` layer with Sigmoid activation.

## 2. Techniques Applied
* **Pretrained Embeddings:** Leveraged Gensim Word2Vec vectors.
* **Hyperparameter Tuning (Random Search):** Executed a random search strategy to test multiple model configurations.
* **Logarithmic Scaling:** Sampled the learning rate on a logarithmic scale ($10^r$ where $r \sim U(-4, -2)$) to properly explore the learning rate space.
* **Batch Size Selection:** Sampled mini-batch sizes strictly as powers of 2 (32, 64, 128).
* **Batch Normalization:** Included to reduce internal covariate shift in the hidden layer.
