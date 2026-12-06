# Movie Recommender System

This project implements a movie recommender system using PyTorch and the [MovieLens 32M dataset](https://grouplens.org/datasets/movielens/32m/). It compares Matrix Factorization (MF) and Neural Matrix Factorization (NeuMF), and uses Bayesian Personalized Ranking (BPR) to train models for personalized Top-N recommendations.

The system also supports explicit rating prediction, chronological evaluation, movie similarity search, genre-based personalization, new-user cold-start recommendations through fold-in, and an interactive recommendation interface.

## Features

- Exploratory analysis of MovieLens ratings and user-item matrix sparsity.
- Baseline models, Matrix Factorization, and NeuMF comparison.
- Movie-genre features incorporated into the NeuMF item representations.
- Explicit rating prediction evaluated with RMSE and MAE.
- Pairwise BPR training for personalized Top-N ranking.
- Ranking evaluation with Precision@10, Recall@10, NDCG@10, and HitRate@10.
- Recommendations for known users and search for similar movies.
- Personalized recommendations based on favorite movies and selected genres.
- New-user recommendations using fold-in optimization.
- Interactive interface built with `ipywidgets`.
- Model checkpoint saving and loading.

## Dataset

The project uses [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/), published by GroupLens Research. The dataset contains:

- 32,000,204 ratings;
- 200,948 users;
- 84,432 movies with ratings;
- 87,585 movies in the movie catalog.

The notebook uses two files:

- `ratings.csv`: user IDs, movie IDs, explicit ratings, and timestamps;
- `movies.csv`: movie titles and genre metadata.

If the dataset is not already available locally, the notebook downloads and extracts it into `data/ml-32m/`.

## Models and Methods

### Matrix Factorization (MF)

Learns latent embeddings for users and movies. Their interaction is modeled through a dot product, with global, user, and item bias terms for rating prediction.

### Neural Matrix Factorization (NeuMF)

Combines two neural branches:

- **Generalized Matrix Factorization (GMF):** models user-item interactions using the element-wise product of their embeddings.
- **Multilayer Perceptron (MLP):** learns non-linear user-item interactions through fully connected layers.

The implementation also encodes the 18 movie genres as multi-hot vectors and incorporates the projected genre representation into the item embeddings. The embedding dimension is 32, and the MLP uses hidden layers of 64 and 32 units.

### Rating Prediction

MF and NeuMF are trained to predict explicit ratings using a squared-error objective with L2 regularization. Learning rate, L2 regularization, and NeuMF dropout are selected using training and validation data. Early stopping restores the best validation checkpoint. RMSE and MAE are reported on the test set.

### Bayesian Personalized Ranking (BPR)

For Top-N recommendation, the notebook trains MF and NeuMF with a pairwise ranking objective. Ratings of 4.0 or higher are treated as positive interactions. Unrated movies are sampled as negatives for training; this is a sampling assumption and does not mean the user explicitly disliked those movies.

Negative sampling combines uniform sampling and popularity-based sampling, with a 50/50 mixture in the recorded configuration.

## Getting Started

### Requirements

Python 3.10 or later is recommended. The notebook uses:

- PyTorch
- NumPy and Pandas
- SciPy
- Matplotlib
- Jupyter Notebook or Google Colab
- `ipywidgets` for the interactive interface
- `certifi` (optional; used when available for SSL certificate verification during dataset download)

Install the dependencies with:

```bash
pip install torch numpy pandas scipy matplotlib jupyter ipywidgets certifi
```

For GPU execution, install the PyTorch build that matches your CUDA environment. Follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

### Run the notebook

1. Clone or download this repository.
2. Open the notebook in Jupyter Notebook or Google Colab.
3. Run the cells in order, from top to bottom.
4. On the first run, the notebook downloads and extracts MovieLens 32M if the data files are not already present.
5. The final cells create the interactive recommender and save the trained model checkpoint.

The interactive interface uses `ipywidgets`. In Google Colab, the notebook attempts to enable widget support automatically.

## Experiment Configuration

The main settings in the recorded CPU run are:

| Setting | Value |
|---|---:|
| Random seed | `42` |
| Embedding dimension | `32` |
| Temporal split | Global chronological split |
| Train / validation / test proportions | `80% / 10% / 10%` |
| Maximum training sample on CPU | `500,000` interactions |
| Batch size on CPU | `2,048` |
| Batch size on GPU | `32,768` |
| Positive interaction threshold for BPR | `4.0` stars |
| Popularity-based negative sampling mixture | `50%` |
| Negative-sampling popularity exponent | `0.75` |
| Top-N list size used for evaluation | `10` |

The global temporal split applies common timestamp cutoffs to all users and keeps interactions with identical timestamps together.

**Training data note:** although MovieLens 32M contains more than 32 million ratings, the recorded CPU run capped the model-fitting sample at 500,000 interactions from the 25,600,164 training-partition rows. The sample-selection procedure is designed to preserve user, item, and positive-interaction coverage. In the default GPU configuration, `TRAIN_SAMPLE_SIZE` is set to `None`, allowing the full training partition to be used, subject to available memory and runtime.

To attempt full-partition training on CPU, set `TRAIN_SAMPLE_SIZE = None` in the configuration cell. This can substantially increase memory use and execution time.

## Results

The figures below are from the notebook's recorded run. They depend on the data split, sampling, random seed, hardware, and configured hyperparameters.

### Top-10 ranking

The selected personalized model is **NeuMF + movie genres trained with BPR**. On the recorded test evaluation (1,000 sampled users), it achieved:

| Metric | NeuMF + genres (BPR) | Popularity baseline |
|---|---:|---:|
| Precision@10 | 0.0760 | 0.0659 |
| Recall@10 | 0.0350 | 0.0312 |
| NDCG@10 | 0.0907 | 0.0813 |
| HitRate@10 | 0.358 | 0.342 |

### Explicit rating prediction

On 312,952 warm-start test ratings, the user-item bias baseline performed better than the neural models for rating prediction:

| Model | RMSE | MAE |
|---|---:|---:|
| User-item bias | 0.9178 | 0.6881 |
| NeuMF + genres | 0.9254 | 0.6955 |
| Matrix Factorization | 0.9589 | 0.7196 |

This highlights that the best model for rating prediction is not necessarily the best model for Top-N recommendation.

### Cold-start evaluation

In the evaluation of users with no interactions before the global training cutoff, the fold-in method achieved NDCG@10 of **0.1014**, compared with **0.0833** for the popularity baseline, using 10 support ratings and a sample of 100 eligible users.

Results are protocol-dependent. In a separate user-disjoint cold-start experiment, the popularity baseline achieved NDCG@10 of 0.2138, while fold-in achieved 0.1611. These two cold-start evaluations represent different scenarios and should be interpreted separately.

## Using the Recommender

The notebook provides the following main functions:

- `recommend_for_user(user_id, top_n=10)`: recommends movies for a user represented in the training index and can exclude previously seen movies.
- `search_movies(text, limit=10)`: searches the catalog by movie title.
- `similar_movies(title_query, top_n=10)`: retrieves similar movies using cosine similarity between learned item representations.
- `recommend_for_preferences(...)`: generates recommendations from favorite movies and selected genres.
- `recommend_for_new_user(...)`: generates recommendations for a new user using fold-in, provided that the selected movies have learned representations.

The interactive interface allows users to search for movies, select favorites and genres, choose the number of recommendations, and view personalized results.

## Saving and Loading

The final notebook section saves the recommender to:

```text
movie_recommender_32m_pytorch.pt
```

The checkpoint stores the selected models and the metadata needed to reconstruct the user and movie indexes, interaction histories, catalog information, and recommendation settings. The `load_recommender()` function loads the saved recommender without repeating the full training process.

For security, only load checkpoints generated by this notebook or obtained from a trusted source.

## Theoretical Background and Related Work

The main theoretical reference for this project is the survey by Zhang et al. (2019), which reviews deep learning approaches to recommender systems, including neural collaborative filtering, representation learning, and the use of auxiliary user and item information. The implementation applies concepts discussed in the survey; it is not a reproduction of a single model proposed by that paper.

- ZHANG, Shuai; YAO, Lina; SUN, Aixin; TAY, Yi. Deep learning based recommender system: a survey and new perspectives. *ACM Computing Surveys*, 52, 1, Article 5, 2019. [https://doi.org/10.1145/3285029](https://doi.org/10.1145/3285029).
- HE, Xiangnan et al. Neural Collaborative Filtering. *Proceedings of the 26th International Conference on World Wide Web*, 2017. [https://arxiv.org/abs/1708.05031](https://arxiv.org/abs/1708.05031).
- RENDLE, Steffen et al. BPR: Bayesian Personalized Ranking from Implicit Feedback. *Proceedings of the 25th Conference on Uncertainty in Artificial Intelligence*, 2009. [https://proceedings.mlr.press/r7/rendle09a.html](https://proceedings.mlr.press/r7/rendle09a.html).

## AI Usage

This project was developed with the assistance of a large language model (LLM), primarily to help with command syntax and to support the selection of effective strategies for model development and training. All outputs, code, and modeling decisions were manually reviewed, tested, and validated.

## License

This project is licensed under the [MIT License](https://opensource.org/license/mit/). See the `LICENSE` file for details.

## Credits

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872.
