import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from sklearn.ensemble import IsolationForest as SkIsolationForest

from coniferest.datasets import MalanchevDataset
from coniferest.evaluator import ForestEvaluator
from coniferest.isoforest import IsolationForest


@pytest.fixture()
def isoforest_results():
    return IsoforestResults()


class IsoforestResults:
    inliers = 1000
    outliers = 50

    def __init__(self):
        seed = 622341
        self.dataset = MalanchevDataset(inliers=self.inliers, outliers=self.outliers, regions=[1, 1, -1], rng=seed)

        data = self.dataset.data
        trees = 1000

        forest = IsolationForest(n_trees=trees, random_seed=seed + 1)
        self.scores = self.calc_forest_scores(forest, data)
        self.forest = forest

        forest = SkIsolationForest(n_estimators=trees, random_state=seed + 2)
        self.skores0 = self.calc_forest_scores(forest, data)

        forest = SkIsolationForest(n_estimators=trees, random_state=seed + 3)
        self.skores1 = self.calc_forest_scores(forest, data)

    @staticmethod
    def calc_forest_scores(forest, data):
        forest.fit(data)
        return forest.score_samples(data)


def test_isolation_forest(isoforest_results):
    """
    Does assigned scores by our isoforest are somewhere near assigned by sklearn's isoforest?
    """
    r = isoforest_results
    diff_sk_to_sk = np.max(np.abs(r.skores0 - r.skores1))
    diff_coni_to_sk = np.max(np.abs(r.skores0 - r.scores))
    assert diff_coni_to_sk < 1.5 * diff_sk_to_sk


def test_serialization(isoforest_results):
    """
    Does (de)serialization work correctly?
    """
    import pickle

    r = isoforest_results
    s = pickle.dumps(r.forest)
    reforest = pickle.loads(s)
    assert_allclose(reforest.score_samples(r.dataset.data), r.scores, atol=1e-12)


def assert_forest_scores(forest1: IsolationForest, forest2: IsolationForest, data=None, n_features=None):
    if data is None:
        if n_features is None:
            raise ValueError("Either data or n_features")
        data = np.random.standard_normal((1024, n_features))
    assert_equal(forest1.score_samples(data), forest2.score_samples(data))


def build_forest(n_features: int, random_seed: int) -> IsolationForest:
    n_trees = 100
    n_subsamples = 256

    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_trees * n_subsamples, n_features))

    forest = IsolationForest(
        n_trees=n_trees,
        n_subsamples=n_subsamples,
        max_depth=None,
        random_seed=random_seed,
    )
    forest.fit(data)
    return forest


def test_reproducibility():
    n_features = 16
    random_seed = np.random.randint(1 << 16)
    forest1 = build_forest(n_features, random_seed)
    forest2 = build_forest(n_features, random_seed)
    assert_forest_scores(forest1, forest2, n_features=n_features)


def test_apply_dense():
    n_features = 16
    n_trees = 100
    n_subsamples = 256

    random_seed = np.random.randint(1 << 16)
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_trees * n_subsamples, n_features))

    forest = IsolationForest(
        n_trees=n_trees,
        n_subsamples=n_subsamples,
        max_depth=None,
        random_seed=random_seed,
    )

    forest.fit(data)

    leafs = forest.apply(data)
    scores = np.sum(ForestEvaluator.combine_leaf_values(forest.core_forest)[leafs], axis=1)
    scores = -(2 ** (-scores / (forest.evaluator.average_path_length(n_subsamples) * n_trees)))
    assert_allclose(forest.score_samples(data), scores)


def test_apply_sparse():
    n_features = 16
    n_trees = 100
    n_subsamples = 256

    random_seed = np.random.randint(1 << 16)
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_trees * n_subsamples, n_features))

    forest = IsolationForest(
        n_trees=n_trees,
        n_subsamples=n_subsamples,
        max_depth=None,
        random_seed=random_seed,
    )

    forest.fit(data)

    leafs = forest.apply(data, "sparse")
    scores = leafs @ ForestEvaluator.combine_leaf_values(forest.core_forest)
    scores = -(2 ** (-scores / (forest.evaluator.average_path_length(n_subsamples) * n_trees)))
    assert_allclose(forest.score_samples(data), scores)


@pytest.mark.regression
def test_regression(regression_data):
    random_seed = 0
    n_features = 16
    n_samples = 128
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = build_forest(n_features=n_features, random_seed=random_seed)
    scores = forest.score_samples(data)
    regression_data.assert_allclose(scores)


@pytest.mark.regression
def test_regression_signatures(regression_data):
    random_seed = 0
    n_features = 16
    n_samples = 128
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = build_forest(n_features=n_features, random_seed=random_seed)
    signatures = forest.feature_signature(data)
    regression_data.assert_allclose(signatures)


@pytest.mark.regression
def test_regression_importance(regression_data):
    random_seed = 0
    n_features = 16
    n_samples = 128
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = build_forest(n_features=n_features, random_seed=random_seed)
    importance = forest.feature_importance(data)
    regression_data.assert_allclose(importance)


def test_n_jobs():
    random_seed = 0
    n_features = 16
    n_samples = 1024
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))

    reference_forest = IsolationForest(n_trees=5, random_seed=random_seed)
    reference_forest.fit(data)

    for n_jobs in [1, 2, -1]:
        forest = IsolationForest(n_trees=5, n_jobs=n_jobs, random_seed=random_seed)
        forest.fit(data)
        assert_forest_scores(reference_forest, forest, data=data)


@pytest.mark.benchmark
@pytest.mark.long
def test_benchmark_score_float32(n_jobs, benchmark):
    benchmark.group = f"IsolationForest.score_samples float32 {n_jobs = :2d}"
    benchmark.name = "coniferest.isoforest.IsolationForest"

    random_seed = 0
    n_samples = 1 << 20
    n_features = 16
    n_trees = 100
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features), dtype=np.float32)
    forest = IsolationForest(n_trees=n_trees, n_jobs=n_jobs, random_seed=random_seed)
    forest.fit(data)

    benchmark(forest.score_samples, data)


@pytest.mark.benchmark
@pytest.mark.long
@pytest.mark.parametrize("n_trees", [128, 1024])
def test_benchmark_fit(n_trees, n_jobs, benchmark):
    benchmark.group = f"IsolationForest.fit {n_trees = :4d}, {n_jobs = :2d}"
    benchmark.name = "coniferest.isoforest.IsolationForest"

    random_seed = 0
    n_samples = 16_384
    n_features = 16
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = IsolationForest(n_trees=n_trees, n_jobs=n_jobs, random_seed=random_seed)

    benchmark(forest.fit, data)


# We need to merge it with previous one when we make interface consistent with sklearn's
# https://github.com/snad-space/coniferest/issues/113
@pytest.mark.benchmark
@pytest.mark.long
@pytest.mark.parametrize("n_trees", [128, 1024])
def test_benchmark_fit_sklearn(n_trees, n_jobs, benchmark):
    benchmark.group = f"IsolationForest.fit {n_trees = :4d}, {n_jobs = :2d}"
    benchmark.name = "sklearn.ensemble.IsolationForest"

    random_seed = 0
    n_samples = 16_384
    n_features = 16
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = SkIsolationForest(n_estimators=n_trees, n_jobs=n_jobs, random_state=random_seed)

    benchmark(forest.fit, data)


@pytest.mark.benchmark
@pytest.mark.long
@pytest.mark.parametrize("n_samples", [1 << 10, 1 << 20])
def test_benchmark_score(n_samples, n_jobs, benchmark):
    benchmark.group = f"IsolationForest.score_samples {n_samples = :7d}, {n_jobs = :2d}"
    benchmark.name = "coniferest.isoforest.IsolationForest"

    random_seed = 0
    n_features = 16
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = IsolationForest(n_trees=128, n_jobs=n_jobs, random_seed=random_seed)
    forest.fit(data)

    benchmark(forest.score_samples, data)


# We need to merge it with previous one when we make interface consistent with sklearn's
# https://github.com/snad-space/coniferest/issues/113
@pytest.mark.benchmark
@pytest.mark.long
@pytest.mark.parametrize("n_samples", [1 << 10, 1 << 20])
def test_benchmark_score_sklearn(n_samples, n_jobs, benchmark):
    benchmark.group = f"IsolationForest.score_samples {n_samples = :7d}, {n_jobs = :2d}"
    benchmark.name = "sklearn.ensemble.IsolationForest"

    random_seed = 0
    n_features = 16
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = SkIsolationForest(n_estimators=128, n_jobs=n_jobs, random_state=random_seed)
    forest.fit(data)

    benchmark(forest.score_samples, data)


@pytest.mark.benchmark
@pytest.mark.long
@pytest.mark.parametrize("n_features", [2, 128])
def test_benchmark_feature_signature(n_features, n_jobs, benchmark):
    benchmark.group = f"IsolationForest.feature_signature {n_features = :3d}, {n_jobs = :2d}"
    benchmark.name = "coniferest.isoforest.IsolationForest"

    random_seed = 0
    n_samples = 1 << 14
    n_trees = 1024
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = IsolationForest(n_trees=n_trees, n_jobs=n_jobs, random_seed=random_seed)
    forest.fit(data)

    benchmark(forest.feature_signature, data[:1])


@pytest.mark.benchmark
@pytest.mark.long
@pytest.mark.parametrize("n_samples", [1 << 10, 1 << 20])
def test_benchmark_decision_path(n_samples, n_jobs, benchmark):
    benchmark.group = f"IsolationForest.decision_path {n_samples = :3d}, {n_jobs = :2d}"
    benchmark.name = "coniferest.isoforest.IsolationForest"

    random_seed = 0
    n_features = 16
    n_trees = 1024
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples, n_features))
    forest = IsolationForest(n_trees=n_trees, n_jobs=n_jobs, random_seed=random_seed)
    forest.fit(data)

    benchmark(forest.decision_path, data[:1])


@pytest.mark.benchmark
@pytest.mark.long
@pytest.mark.parametrize("n_samples", [1, 1 << 5, 1 << 10, 1 << 20])
@pytest.mark.parametrize("n_trees", [1 << 6, 1 << 7, 1 << 8])
@pytest.mark.parametrize("n_jobs", [1, 2, 4])
def test_benchmark_score_samples(n_samples, n_trees, n_jobs, benchmark):
    benchmark.group = f"IsolationForest.score_samples {n_samples = :7d}, {n_trees = :4d}, {n_jobs = :2d}"
    benchmark.name = "coniferest.isoforest.IsolationForest"

    random_seed = 0
    n_features = 374
    n_samples_build = 1 << 20
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_samples_build, n_features))
    forest = IsolationForest(n_trees=n_trees, n_jobs=n_jobs, random_seed=random_seed)
    forest.fit(data)

    test_data = data[:n_samples]
    benchmark(forest.score_samples, test_data)


def test_float32_data():
    """
    Trees are built on the data dtype; scoring data of a different dtype
    is cast (copied) to it.
    """
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2048, 4), dtype=np.float32)

    forest = IsolationForest(n_trees=32, random_seed=0)
    forest.fit(data)
    assert all(tree.dtype == "float32" for tree in forest.core_forest)
    assert forest.evaluator.dtype == np.float32

    scores = forest.score_samples(data)
    assert_equal(forest.score_samples(data.astype(np.float64)), scores)


def test_decision_path():
    n_features = 16
    n_trees = 100
    n_subsamples = 256

    random_seed = np.random.randint(1 << 16)
    rng = np.random.default_rng(random_seed)
    data = rng.standard_normal((n_trees * n_subsamples, n_features))

    forest = IsolationForest(
        n_trees=n_trees,
        n_subsamples=n_subsamples,
        max_depth=None,
        random_seed=random_seed,
    )

    forest.fit(data)

    nodes, n_nodes_ptr = forest.decision_path(data)

    # The indicator spans the global node-index space and is a CSR matrix.
    n_nodes = forest.evaluator.n_nodes
    assert nodes.shape == (data.shape[0], n_nodes)
    assert nodes.format == "csr"

    # `n_nodes_ptr` is the per-tree node offset table, ends with the total node
    # count and agrees with the forest's own `node_offsets`.
    expected_offsets = np.cumsum([0] + [tree.n_nodes for tree in forest.core_forest])
    assert_equal(n_nodes_ptr, expected_offsets)
    assert_equal(n_nodes_ptr, forest.core_forest.node_offsets)
    assert_equal(n_nodes_ptr[-1], n_nodes)

    # Check that `n_trees` leaf nodes are present for each sample
    leaf_mask = np.concatenate([tree.left == 0 for tree in forest.core_forest])
    assert_equal(nodes[:, leaf_mask].count_nonzero(axis=1), np.full(data.shape[0], n_trees, dtype=np.uint64))

    # Check that `n_trees` root nodes are present for each sample
    assert_equal(
        nodes[:, n_nodes_ptr[:-1]].count_nonzero(axis=1),
        np.full(data.shape[0], n_trees, dtype=np.uint64),
    )


def test_decision_path_is_connected():
    """
    Each row of the indicator marks, per tree, a connected root-to-leaf path.
    """
    n_features = 8
    n_trees = 20
    n_subsamples = 128
    rng = np.random.default_rng(0)
    data = rng.standard_normal((256, n_features))

    forest = IsolationForest(n_trees=n_trees, n_subsamples=n_subsamples, random_seed=0)
    forest.fit(data)

    nodes, n_nodes_ptr = forest.decision_path(data)
    nodes = nodes.tocsr()

    # Global leaf index reached by every sample in every tree.
    leaves = forest.apply(data)
    leaf_offsets = forest.core_forest.leaf_offsets

    # Global node indices visited by every sample.
    visited = [set(nodes.indices[nodes.indptr[i] : nodes.indptr[i + 1]]) for i in range(data.shape[0])]

    for t, tree in enumerate(forest.core_forest):
        left = tree.left
        internal = left != 0
        parents = np.full(tree.n_nodes, -1, dtype=np.int64)
        parents[left[internal]] = np.flatnonzero(internal)
        parents[left[internal] + 1] = np.flatnonzero(internal)
        # Leaves are numbered sequentially in node order.
        leaf_nodes = np.flatnonzero(~internal)
        offset = n_nodes_ptr[t]

        for i in range(data.shape[0]):
            local_leaf = leaves[i, t] - leaf_offsets[t]

            # Independently walk from the reached leaf up to the root.
            expected = set()
            node = leaf_nodes[local_leaf]
            while node != -1:
                expected.add(offset + node)
                node = parents[node]

            # Visited nodes restricted to this tree must match the path exactly.
            in_tree = {node for node in visited[i] if offset <= node < offset + tree.n_nodes}
            assert in_tree == expected
