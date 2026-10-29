import numpy as np

from .coniferest import Coniferest, ConiferestEvaluator
from .evaluator import ForestEvaluator
from .label import Label

__all__ = ["PineForest"]


class PineForest(Coniferest):
    """
    Pine Forest for active anomaly detection.

    Pine Forests are filtering isolation forests. That's a simple concept
    of incorporating prior knowledge about what is anomalous and what is not.

    Standard fit procedure with two parameters works exactly the same as the
    isolation forests' one. It differs when we supply additional parameter
    `labels`, then the behaviour changes. At that case fit generates additional
    not only `n_trees` but with additional `n_spare_trees` and then filters out
    `n_spare_trees`, leaving only those `n_trees` that deliver better scores
    for the data known to be anomalous.

    Parameters
    ----------
    n_trees : int, optional
        Number of trees to keep for estimating anomaly scores.

    n_subsamples : int, optional
        How many subsamples should be used to build every tree.

    max_depth : int or None, optional
        Maximum depth of every tree. If None, `log2(n_subsamples)` is used.

    n_spare_trees : int, optional
        Number of trees to generate additionally for further filtering.

    regenerate_trees : bool, optional
        Should we throughout all the trees during retraining or should we
        mix old trees with the fresh ones. False by default, so we mix.

    weight_ratio : float, optional
        What is the relative weight of false positives relative to true
        positives (i.e. we are not interested in negatives in anomaly
        detection, right?). The weight is used during the filtering
        process.

    n_jobs : int, default=-1
        Number of threads to use for scoring. If -1, use all available CPUs.

    random_seed : int or None, optional
        Random seed. If None - random seed is used.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during :term:`fit`. Available only after
        :meth:`fit` or :meth:`fit_known` has been called.
    """

    def __init__(
        self,
        n_trees=100,
        n_subsamples=256,
        max_depth=None,
        n_spare_trees=400,
        regenerate_trees=False,
        weight_ratio=1.0,
        n_jobs=-1,
        random_seed=None,
        sampletrees_per_batch=1 << 14,
    ):
        super().__init__(
            n_subsamples=n_subsamples,
            max_depth=max_depth,
            n_jobs=n_jobs,
            random_seed=random_seed,
            sampletrees_per_batch=sampletrees_per_batch,
        )
        self.n_trees = n_trees
        self.n_spare_trees = n_spare_trees
        self.weight_ratio = weight_ratio
        self.regenerate_trees = regenerate_trees

        self.evaluator = None

    def _expand_trees(self, data, n_trees):
        """
        Expand the forest. Grow new trees.

        Parameters
        ----------
        data
            Data to build the trees from.

        n_trees
            What tree population are we aiming at?

        Returns
        -------
        None
        """
        n = n_trees - (0 if self.core_forest is None else len(self.core_forest))
        if n > 0:
            new_forest = self.build_forest(data, n)
            if self.core_forest is None:
                self.core_forest = new_forest
            else:
                self.core_forest += new_forest

    def _contract_trees(self, known_data, known_labels, n_trees):
        """
        Contract the forest with a chainsaw. According to the known data.

        Parameters
        ----------
        known_data
            Array with features of objects we know labels about.

        known_labels
            Array with labels. Of Label type.

        n_trees
            Aiming tree population after contraction.

        Returns
        -------
        None
        """
        n_filter = len(self.core_forest) - n_trees
        if n_filter > 0:
            self.core_forest = self.filter_trees(
                core_forest=self.core_forest,
                data=known_data,
                labels=known_labels,
                n_filter=n_filter,
                weight_ratio=self.weight_ratio,
            )

    def fit(self, data, labels=None):
        """
        Build the trees with the data `data`.

        Parameters
        ----------
        data
            Array with feature values of objects.

        labels
            Optional. Labels of objects. May be regular, anomalous or unknown.
            See `Label` data for details.

        Returns
        -------
        self
        """
        # If no labels were supplied, train with them.
        if labels is None:
            self.fit_known(data)
            return self

        # Otherwise select known data, and train on it.
        labels = np.asarray(labels)
        index = labels != Label.UNKNOWN
        return self.fit_known(data, data[index, :], labels[index])

    def fit_known(self, data, known_data=None, known_labels=None):
        """
        The same `fit` but with a bit of different API. Known data and labels
        are separated from training data for time and space optimality. High
        chances are that `known_data` is much smaller that `data`. At that case
        it is not reasonable to hold the labels for whole `data`.

        Parameters
        ----------
        data
            Training data (array with feature values) to build trees with.

        known_data
            Feature values of known data.

        known_labels
            Labels of known data.

        Returns
        -------
        self
        """

        known_data, known_labels = self._validate_known_data(known_data, known_labels)

        if self.regenerate_trees:
            self.core_forest = None

        if (
            known_data is None
            or len(known_data) == 0
            or known_labels is None
            or len(known_labels) == 0
            or np.all(known_labels == Label.UNKNOWN)
        ):
            self._expand_trees(data, self.n_trees)
        else:
            self._expand_trees(data, self.n_trees + self.n_spare_trees)
            self._contract_trees(known_data, known_labels, self.n_trees)

        self.evaluator = ConiferestEvaluator(self)
        return self

    # Made non-static to make sure we always use it in a way that makes inheritance with truly non-static methods
    # possible.
    def filter_trees(self, core_forest, data, labels, n_filter, weight_ratio=1):
        """
        Filter the worst-scoring trees out of the forest.

        Parameters
        ----------
        core_forest
            `CoreForest` to filter the trees from.

        n_filter
            Number of trees to filter out.

        data
            The labeled objects themselves.

        labels
            The labels of the objects. -1 is anomaly, 1 is not anomaly, 0 is uninformative.

        weight_ratio
            Weight of the false positive experience relative to false negative. Defaults to 1.

        Returns
        -------
        CoreForest
            A new forest with the `n_filter` worst-scoring trees removed.
        """
        data = self._prepare_data(data)

        # `core_forest` is the pre-filter superset (n_trees + n_spare_trees), which generally
        # doesn't match self.core_forest/self.evaluator (built for the previous, smaller tree
        # set), so apply() needs its own evaluator built from `core_forest` rather than
        # self.evaluator, or leaf indices below would be computed against the wrong trees.
        evaluator = ForestEvaluator(
            samples=self.n_subsamples,
            core_forest=core_forest,
            sampletrees_per_batch=self.sampletrees_per_batch,
        )

        heights = evaluator.leaf_values(data)

        weights = labels.copy()
        weights[labels == Label.REGULAR] = weight_ratio * Label.REGULAR
        weighted_paths = (heights * np.reshape(weights, (-1, 1))).sum(axis=0)
        keep_indices = weighted_paths.argsort()[n_filter:]

        return core_forest[keep_indices]

    def score_samples(self, samples):
        """
        Computer scores for the supplied data.

        Parameters
        ----------
        samples
            Feature values to compute scores on.

        Returns
        -------
        Array with computed scores.
        """
        return self.evaluator.score_samples(samples)

    def feature_signature(self, x):
        return self.evaluator.feature_signature(x)

    def feature_importance(self, x):
        return self.evaluator.feature_importance(x)

    def apply(self, x, output=None):
        """
        Apply the forest to X, return leaf indices.

        Parameters
        ----------
        x : ndarray shape (n_samples, n_features)
            2-d array with features.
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
        return self.evaluator.apply(x, output)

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
        return self.evaluator.decision_path(x)

    def distance(self, x, y=None, *, method=None):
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
        return self.evaluator.distance(x, y, method=method)
