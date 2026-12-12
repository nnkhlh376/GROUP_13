"""Test cho lớp DPA trong model.py (issue #16), dùng mật độ kNN vì PAk (#10) chưa có."""

import numpy as np
import pytest

from src.clustering import merge_clusters, preliminary_clustering
from src.density import compute_neighbors, knn_density
from src.model import DPA


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [8.0, 0.0], [4.0, 7.0]])
    return np.vstack([rng.normal(m, 1.0, size=(150, 2)) for m in means])


def knn_model(**kwargs):
    params = {"density": "knn", "k": 20, "k_max": 50, "intrinsic_dim": 2.0}
    return DPA(**{**params, **kwargs})


def manual(X, Z=1.5, k=20, k_max=50, metric="euclidean"):
    neighbors = compute_neighbors(X, k_max, metric=metric)
    density = knn_density(X, k, intrinsic_dim=2.0, neighbors=neighbors)
    return merge_clusters(density, preliminary_clustering(density, X, metric), Z)


def assert_same_result(model, result):
    np.testing.assert_array_equal(model.labels_, result.labels)
    np.testing.assert_array_equal(model.labels_halo_, result.labels_halo)
    np.testing.assert_array_equal(model.centers_, result.centers)
    np.testing.assert_allclose(model.topography_, result.topography)
    assert model.n_clusters_ == result.n_clusters


def test_default_k_max_follows_benchmark():
    assert DPA().k_max == 1000


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_fit_matches_manual_pipeline(metric):
    X = blobs()
    model = knn_model(metric=metric)
    assert model.fit(X) is model
    assert_same_result(model, manual(X, metric=metric))
    assert model.intrinsic_dim_ == 2.0
    assert model.density_.method == "knn"
    assert model.density_.neighbors.k_max == 50


def test_set_Z_reuses_cache():
    X = blobs()
    model = knn_model(Z=0.5).fit(X)
    density, prelim = model.density_, model.prelim_
    for Z in (4.0, 0.5, 2.0):
        assert model.set_Z(Z) is model
        assert model.Z == Z
        assert_same_result(model, manual(X, Z=Z))
    assert model.density_ is density and model.prelim_ is prelim


def test_fit_predict_returns_halo_labels():
    X = blobs()
    model = knn_model()
    labels = model.fit_predict(X)
    np.testing.assert_array_equal(labels, model.labels_halo_)


def test_estimates_intrinsic_dim():
    model = knn_model(intrinsic_dim=None).fit(blobs())
    assert 1.5 < model.intrinsic_dim_ < 2.5
    assert model.density_.intrinsic_dim == model.intrinsic_dim_


def test_k_max_is_clipped_to_dataset_size():
    X = blobs()
    model = knn_model(k_max=1000).fit(X)
    assert model.density_.neighbors.k_max == len(X) - 1
    assert model.k_max == 1000  # tham số người dùng không bị sửa


def test_k_larger_than_k_max():
    model = knn_model(k=60, k_max=50).fit(blobs())
    assert model.density_.neighbors.k_max == 60


@pytest.mark.parametrize("kwargs", [{"density": "kde"}, {"density": "knn", "k": None}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        knn_model(**kwargs).fit(blobs())


def test_set_Z_before_fit():
    with pytest.raises(RuntimeError, match="fit"):
        knn_model().set_Z(2.0)
