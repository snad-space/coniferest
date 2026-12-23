import math

import numpy as np
from scipy.sparse import csr_array

from .utils import average_path_length

__all__ = ["ForestEvaluator"]


class ForestEvaluator:
    def __init__(self, samples, core_forest, *, sampletrees_per_batch):
        """
        Base class for the forest evaluators. It is a thin layer on top of a
        `coniferest._core.CoreForest`: it computes the anomaly-score formula,
        converts the dense leaf indices to a sparse representation and the
        leaf co-occurrence distance.

        Parameters
        ----------
        samples
            Number of samples in every tree.

        core_forest
            `coniferest._core.CoreForest` instance to evaluate.

        sampletrees_per_batch : int
            Target number of sample-tree pairs per parallel batch.
        """
        self.samples = samples
        self.core_forest = core_forest
        self.sampletrees_per_batch = sampletrees_per_batch

    @property
    def batch_size(self):
        return math.ceil(self.sampletrees_per_batch / self.n_trees)

    @staticmethod
    def combine_leaf_values(core_forest):
        """Concatenate per-tree leaf values into one global-leaf-indexed array."""
        if len(core_forest) == 0:
            return np.empty((0,), dtype=np.float64)
        return np.concatenate([tree.leaf_values() for tree in core_forest])

    @staticmethod
    def combine_node_values(core_forest):
        """Concatenate per-tree node values into one global-leaf-indexed array."""
        if len(core_forest) == 0:
            return np.empty((0,), dtype=np.float64)

        acc = []
        for tree in core_forest:
            values = np.ones(tree.n_nodes, dtype=tree.dtype)
            leaves_mask = tree.left == 0
            values[leaves_mask] = tree.node_average_path_length[leaves_mask]
            acc.append(values)

        return np.concatenate(acc)

    @property
    def dtype(self):
        """Data dtype the trees were built on."""
        return self.core_forest.dtype

    def _prepare_x(self, x):
        """C-contiguous array of the trees' dtype, copying only if needed."""
        return np.ascontiguousarray(x, dtype=self.dtype)

    @property
    def n_trees(self):
        return len(self.core_forest)

    @property
    def n_leaves(self):
        return self.core_forest.n_leaves

    @property
    def n_nodes(self):
        return self.core_forest.n_nodes

    def score_samples(self, x):
        """
        Perform the computations.

        Parameters
        ----------
        x
            Features to calculate scores of. The data is copied unless it is
            C-contiguous and of the same dtype the trees were built on.

        Returns
        -------
        Array of scores.
        """
        x = self._prepare_x(x)

        paths_sum = self.core_forest.calc_paths_sum(x, batch_size=self.batch_size)
        return -(2 ** (-paths_sum / (self.average_path_length(self.samples) * self.n_trees)))

    def _feature_delta_sum(self, x):
        x = self._prepare_x(x)

        return self.core_forest.calc_feature_delta_sum(x, batch_size=self.batch_size)

    def feature_signature(self, x):
        delta_sum, hit_count = self._feature_delta_sum(x)

        return delta_sum / hit_count / self.average_path_length(self.samples)

    def leaf_values(self, x):
        x = self._prepare_x(x)

        return self.core_forest.calc_leaf_values(x, batch_size=self.batch_size)

    def feature_importance(self, x):
        delta_sum, hit_count = self._feature_delta_sum(x)

        return np.sum(delta_sum, axis=0) / np.sum(hit_count, axis=0) / self.average_path_length(self.samples)

    def _dense_apply(self, x):
        x = self._prepare_x(x)

        return self.core_forest.calc_apply(x, batch_size=self.batch_size)

    def _sparse_apply(self, x):
        dense = self._dense_apply(x)

        n_samples, n_estimators = dense.shape
        n_leaves = self.n_leaves

        data = np.ones(n_samples * n_estimators, dtype=np.float32)
        indices = dense.ravel()
        indptr = np.arange(0, n_samples * n_estimators + 1, n_estimators)

        return csr_array((data, indices, indptr), shape=(n_samples, n_leaves))

    def apply(self, x, output=None):
        """
        Apply the forest to X, return leaf indices.

        Parameters
        ----------
        x : ndarray shape (n_samples, n_features)
            2-d array with features. The data is copied unless it is
            C-contiguous and of the same dtype the trees were built on.
        output : {"dense", "sparse"}, default="dense"
            If "dense", returns a dense array of leaf indices per tree.
            If "sparse", returns a sparse CSR matrix of shape (n_samples, n_leaves)
            where each row has non-zero entries for leaves reached by the sample.

        Returns
        -------
        x_leafs : ndarray of shape (n_samples, n_estimators) or csr_matrix of shape (n_samples, n_leaves)
            For each datapoint x in X and for each tree in the forest,
            return the index of the leaf x ends up in (dense format).
            If output="sparse", returns a sparse matrix with 1.0 in entries where
            sample reaches the leaf.
        """

        if output is None:
            output = "dense"

        if output not in ["dense", "sparse"]:
            raise ValueError("output is neither dense nor sparse")

        if output == "dense":
            return self._dense_apply(x)
        elif output == "sparse":
            return self._sparse_apply(x)

    def _common_leaf_ratio_distance(self, x, y):
        n_trees = self.n_trees

        x = np.atleast_2d(x)
        x_leaves = self._sparse_apply(x)

        if y is not None:
            y = np.atleast_2d(y)
            y_leaves = self._sparse_apply(y)
        else:
            y_leaves = x_leaves

        return 1 - (x_leaves @ y_leaves.T).toarray() / n_trees

    def decision_path(self, x):
        """
        Return the decision path of each sample through the forest.

        Every sample is routed from the root of each tree down to a leaf,
        visiting the nodes along the way. The visited nodes are reported as a
        sparse indicator matrix in the global node-index space, together with
        the per-tree node offsets, mirroring the output of
        :meth:`sklearn.ensemble.IsolationForest.decision_path`.

        Parameters
        ----------
        x : ndarray of shape (n_samples, n_features)
            Input samples. The data is copied unless it is C-contiguous and of
            the same dtype the trees were built on.

        Returns
        -------
        indicator : scipy.sparse.csr_array of shape (n_samples, n_nodes)
            Return a node indicator matrix where non zero elements indicates that the samples goes through the nodes.

        n_nodes_ptr : ndarray of shape (n_trees + 1,)
            The columns from ``indicator[n_nodes_ptr[i]:n_nodes_ptr[i+1]]`` gives
            the indicator value for the i-th estimator.
        """
        x = self._prepare_x(x)

        n_samples = x.shape[0]
        n_nodes = self.n_nodes

        indices, indptr = self.core_forest.calc_decision_path(x, batch_size=self.batch_size)
        data = np.ones_like(indices, dtype=np.float32)

        indicator = csr_array((data, indices, indptr), shape=(n_samples, n_nodes))
        n_nodes_ptr = self.core_forest.node_offsets

        return indicator, n_nodes_ptr

    def distance(self, x, y, *, method=None):
        """
        Compute distance matrix between samples based on leaf co-occurrence.

        The distance is defined as 1 minus the fraction of trees where two samples
        land in the same leaf. This gives a measure of dissimilarity between
        samples based on their paths through the forest.

        Parameters
        ----------
        x : ndarray shape (n_samples_x, n_features) or (n_features,)
            Input samples. If 1-D, treated as a single sample.
        y : ndarray shape (n_samples_y, n_features) or (n_features,), optional
            Second set of samples for pairwise distance. If None (default),
            computes distances between all pairs in x.
        method : {"common_leaf_ratio"}, default="common_leaf_ratio"
            Distance computation method. Currently only "common_leaf_ratio"
            is supported.

        Returns
        -------
        distances : ndarray shape (n_samples_x, n_samples_y)
            Distance matrix where distances[i, j] is the distance between
            the i-th sample in x and j-th sample in y.
            If y is None, returns a square symmetric matrix of shape
            (n_samples_x, n_samples_x).

        Raises
        ------
        ValueError
            If method is not one of the known methods.
        """
        KNOWN_METHODS = ["common_leaf_ratio"]

        if method is None:
            method = "common_leaf_ratio"

        if method not in KNOWN_METHODS:
            raise ValueError(f"method is not one of {', '.join(KNOWN_METHODS)}.")

        return self._common_leaf_ratio_distance(x, y)

    @classmethod
    def average_path_length(cls, n_nodes):
        """
        Average path length is abstracted because in different cases we may want to
        use a bit different formulas to make the exact match with other software.

        By default we use our own implementation.
        """
        return average_path_length(n_nodes)
