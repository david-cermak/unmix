import numpy as np

from unmix.config import Config
from unmix.embed import _parse_embedding_vector, l2_normalize_rows
from unmix.reduce import fit_fastica, fit_pca


def test_parse_embedding_vector_embed_and_legacy_shapes():
    assert _parse_embedding_vector({"embedding": [1.0, 2.0]}) == [1.0, 2.0]
    assert _parse_embedding_vector({"embeddings": [[0.5, -0.5]]}) == [0.5, -0.5]
    assert _parse_embedding_vector({"embedding": []}) is None
    assert _parse_embedding_vector({"embeddings": []}) is None


def test_l2_normalize_rows_unit_norm():
    X = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float64)
    Y = l2_normalize_rows(X)
    norms = np.linalg.norm(Y, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-9)


def test_pca_ica_toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8))
    X = l2_normalize_rows(X)
    cfg = Config(pca_components=5, ica_components=4, random_state=0)
    pca, X_pca = fit_pca(X, cfg)
    assert X_pca.shape[0] == 40
    assert X_pca.shape[1] <= 5
    ica, S = fit_fastica(X_pca, cfg)
    assert S.shape == (40, ica.n_components)
