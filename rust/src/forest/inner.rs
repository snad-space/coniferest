//! Implementation details of the Forest class

use crate::tree::{TreeInner, TreeVariant};
use ndarray::parallel::Parallel;
use ndarray::{Dimension, NdProducer, Zip};
use pyo3::PyResult;
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::OnceLock;

#[derive(Clone)]
pub(super) enum ForestVariant {
    F32(ForestInner<f32>),
    F64(ForestInner<f64>),
}

/// Dispatch `$body` over variants of [ForestVariant] and [TreeVariant].
macro_rules! dispatch_forest_tree {
    ($forest_variant:expr, $tree_variant:expr, |$forest:ident, $tree:ident| => $body:expr) => {
        match ($forest_variant, $tree_variant) {
            (ForestVariant::F32($forest), TreeVariant::F32($tree)) => $body,
            (ForestVariant::F64($forest), TreeVariant::F64($tree)) => $body,
            (ForestVariant::F32(_), TreeVariant::F64(_)) => {
                return Err(PyTypeError::new_err(
                    "Forest dtype float32 does not match tree dtype float64. Please either cast the tree or rebuild the forest.",
                ));
            }
            (ForestVariant::F64(_), TreeVariant::F32(_)) => {
                return Err(PyTypeError::new_err(
                    "Forest dtype float64 does not match tree dtype float32. Please either cast the tree or rebuild the forest.",
                ));
            }
        }
    };
}
pub(super) use dispatch_forest_tree;

impl ForestVariant {
    /// Push one tree, validating its dtype matches the forest's (via
    /// [dispatch_forest_tree]) and that it doesn't reference a feature
    /// index beyond the forest's `n_features`. Empty trees are always
    /// accepted.
    fn try_push_tree(&mut self, tree: TreeVariant) -> PyResult<()> {
        dispatch_forest_tree!(self, tree, |forest, tree| => {
            if let Some(max_feature) = tree.max_split_feature()
                && max_feature >= forest.n_features()
            {
                return Err(PyValueError::new_err(format!(
                    "n_features ({}) must be greater than the maximum split feature index used by the trees, \
                     but trees[{}] uses feature index {}",
                    forest.n_features(), forest.trees().len(), max_feature
                )));
            }
            forest.trees_mut().push(tree);
        });
        Ok(())
    }

    /// Wrap a non-empty, dtype-homogeneous list of trees into a forest.
    pub(super) fn from_trees(
        trees: Vec<TreeVariant>,
        n_features: u32,
        num_threads: usize,
    ) -> PyResult<Self> {
        let mut iter = trees.into_iter();
        let first = iter.next().ok_or_else(|| {
            PyValueError::new_err("cannot build a CoreForest from an empty list of trees")
        })?;

        let mut forest = match &first {
            TreeVariant::F32(_) => ForestVariant::F32(ForestInner::new(n_features, num_threads)),
            TreeVariant::F64(_) => ForestVariant::F64(ForestInner::new(n_features, num_threads)),
        };
        forest.try_push_tree(first)?;
        for tree in iter {
            forest.try_push_tree(tree)?;
        }
        Ok(forest)
    }

    /// Return the numpy dtype name.
    pub(super) fn dtype_str(&self) -> &'static str {
        match self {
            ForestVariant::F32(_) => "float32",
            ForestVariant::F64(_) => "float64",
        }
    }
}

/// Serially iterate a [Zip], passing its items as a single tuple the way the
/// rayon bridge does, rather than as one argument per producer.
pub(super) trait ZipForEachTuple {
    type Item;

    fn for_each_tuple(self, function: impl FnMut(Self::Item));
}

impl<D, P1, P2> ZipForEachTuple for Zip<(P1, P2), D>
where
    D: Dimension,
    P1: NdProducer<Dim = D>,
    P2: NdProducer<Dim = D>,
{
    type Item = (P1::Item, P2::Item);

    fn for_each_tuple(self, mut function: impl FnMut(Self::Item)) {
        self.for_each(|item1, item2| function((item1, item2)));
    }
}

impl<D, P1, P2, P3> ZipForEachTuple for Zip<(P1, P2, P3), D>
where
    D: Dimension,
    P1: NdProducer<Dim = D>,
    P2: NdProducer<Dim = D>,
    P3: NdProducer<Dim = D>,
{
    type Item = (P1::Item, P2::Item, P3::Item);

    fn for_each_tuple(self, mut function: impl FnMut(Self::Item)) {
        self.for_each(|item1, item2, item3| function((item1, item2, item3)));
    }
}

pub(super) struct ForestInner<T> {
    trees: Vec<Arc<TreeInner<T>>>,
    n_features: u32,
    num_threads: usize,
    leaf_offsets: OnceLock<Vec<usize>>,
    node_offsets: OnceLock<Vec<usize>>,
    thread_pool: OnceLock<Option<rayon::ThreadPool>>,
}

impl<T> ForestInner<T> {
    pub(crate) fn new(n_features: u32, num_threads: usize) -> Self {
        Self {
            trees: Vec::new(),
            n_features,
            num_threads,
            leaf_offsets: OnceLock::new(),
            node_offsets: OnceLock::new(),
            thread_pool: OnceLock::new(),
        }
    }

    pub(crate) fn with_thread_pool(
        trees: Vec<Arc<TreeInner<T>>>,
        n_features: u32,
        thread_pool: Option<rayon::ThreadPool>,
    ) -> Self {
        let num_threads = match &thread_pool {
            Some(thread_pool) => thread_pool.current_num_threads(),
            None => 1,
        };
        Self {
            trees,
            n_features,
            num_threads,
            leaf_offsets: OnceLock::new(),
            node_offsets: OnceLock::new(),
            thread_pool: OnceLock::from(thread_pool),
        }
    }

    pub(super) fn trees(&self) -> &[Arc<TreeInner<T>>] {
        &self.trees
    }

    /// Drop the cached leaf and node offsets after the tree set changed.
    fn invalidate_offsets(&mut self) {
        self.leaf_offsets.take();
        self.node_offsets.take();
    }

    pub(crate) fn trees_mut(&mut self) -> &mut Vec<Arc<TreeInner<T>>> {
        self.invalidate_offsets();
        &mut self.trees
    }

    pub(crate) fn n_features(&self) -> u32 {
        self.n_features
    }

    pub(crate) fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub(crate) fn set_num_threads(&mut self, num_threads: usize) {
        self.num_threads = num_threads;
        self.thread_pool.take();
    }

    /// Prefix offsets for the per-tree index spaces, plus the total count.
    ///
    /// `len` returns the size of one tree's index space (leaves or nodes), so
    /// the result has `trees.len() + 1` entries: the first `trees.len()` are
    /// the offsets and the last one is the total.
    fn init_offsets(
        trees: &[Arc<TreeInner<T>>],
        len_fn: impl Fn(&TreeInner<T>) -> usize,
    ) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(trees.len() + 1);
        let mut offset = 0;
        for tree in trees {
            offsets.push(offset);
            offset += len_fn(tree);
        }
        offsets.push(offset);
        offsets
    }

    pub(crate) fn leaf_offsets(&self) -> &[usize] {
        self.leaf_offsets
            .get_or_init(|| Self::init_offsets(&self.trees, |tree| tree.n_leaves() as usize))
    }

    pub(crate) fn node_offsets(&self) -> &[usize] {
        self.node_offsets
            .get_or_init(|| Self::init_offsets(&self.trees, |tree| tree.nodes().len()))
    }

    pub(crate) fn n_leaves(&self) -> usize {
        // When no trees are present, offsets are [0]
        *self.leaf_offsets().last().unwrap()
    }

    pub(crate) fn n_nodes(&self) -> usize {
        // When no trees are present, offsets are [0]
        *self.node_offsets().last().unwrap()
    }

    pub(super) fn init_thread_pool(n_jobs: usize) -> Option<rayon::ThreadPool> {
        if n_jobs == 1 {
            None
        } else {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n_jobs)
                    .build()
                    .unwrap(),
            )
        }
    }

    /// The cached rayon pool to use for a traversal over `nrows` rows, or
    /// `None` to run serially. Returns `None` for a single-threaded forest or
    /// a single-batch workload, whose cross-thread dispatch would cost more
    /// than the traversal. The pool is materialised only when actually used.
    pub(super) fn parallel_pool(
        &self,
        nrows: usize,
        batch_size: usize,
    ) -> Option<&rayon::ThreadPool> {
        if self.num_threads == 1 || nrows.div_ceil(batch_size.max(1)) <= 1 {
            return None;
        }
        self.thread_pool
            .get_or_init(|| Self::init_thread_pool(self.num_threads))
            .as_ref()
    }

    /// Apply `function` to each element tuple of `zip`, spreading the rows over
    /// the forest's thread pool in `batch_size` chunks when it is worth it.
    pub(crate) fn parallel_process<Parts, D, Item>(
        &self,
        zip: Zip<Parts, D>,
        function: impl Fn(Item) + Send + Sync,
        batch_size: usize,
    ) where
        D: Dimension,
        Item: Send,
        Zip<Parts, D>: ZipForEachTuple<Item = Item>
            + IntoParallelIterator<Iter = Parallel<Zip<Parts, D>>>
            + Send,
        Parallel<Zip<Parts, D>>: ParallelIterator<Item = Item>,
    {
        let batch_size = usize::max(batch_size, 1);
        if let Some(thread_pool) = self.parallel_pool(zip.size(), batch_size) {
            thread_pool.install(|| {
                zip.into_par_iter()
                    .with_min_len(batch_size)
                    .for_each(function)
            });
        } else {
            zip.for_each_tuple(function);
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&Arc<TreeInner<T>>, usize)> {
        // Borrow the trees rather than cloning the `Arc`s: this iterator runs
        // once per sample inside the parallel scoring loop, and cloning would
        // hammer the shared atomic refcounts across threads.
        self.trees.iter().zip(self.leaf_offsets().iter().cloned())
    }

    pub(super) fn iter_nodes(&self) -> impl Iterator<Item = (&Arc<TreeInner<T>>, usize)> {
        self.trees.iter().zip(self.node_offsets().iter().cloned())
    }

    pub(crate) fn get(&self, index: usize) -> Option<Arc<TreeInner<T>>> {
        self.trees.get(index).cloned()
    }

    /// A new forest holding `indices`' trees, in the order given.
    pub(crate) fn select(
        &self,
        indices: impl IntoIterator<Item = PyResult<usize>>,
    ) -> PyResult<Self> {
        let trees = indices
            .into_iter()
            .map(|index| {
                let index = index?;
                self.trees.get(index).cloned().ok_or_else(|| {
                    PyIndexError::new_err(format!(
                        "forest tree index {index} is out of range for a forest of {} trees",
                        self.trees.len()
                    ))
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self {
            trees,
            n_features: self.n_features,
            num_threads: self.num_threads,
            leaf_offsets: OnceLock::new(),
            node_offsets: OnceLock::new(),
            thread_pool: OnceLock::new(),
        })
    }

    pub(crate) fn try_remove_tree(&mut self, index: usize) -> Option<Arc<TreeInner<T>>> {
        self.invalidate_offsets();
        if index >= self.trees.len() {
            None
        } else {
            Some(self.trees.remove(index))
        }
    }
}

impl<T> Clone for ForestInner<T>
where
    T: Clone,
{
    fn clone(&self) -> Self {
        Self {
            trees: self.trees.clone(),
            n_features: self.n_features,
            num_threads: self.num_threads,
            leaf_offsets: self.leaf_offsets.clone(),
            node_offsets: self.node_offsets.clone(),
            thread_pool: OnceLock::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    /// Build a forest of `n_trees` f64 trees on random data with `n_features`
    /// columns. Uses [ForestInner] directly to keep the test free of the
    /// pyo3-returning constructor (which cannot link into a test binary).
    fn build_forest(n_trees: usize, n_features: u32) -> ForestInner<f64> {
        let n_subsamples = 64;
        let n_rows = 4 * n_subsamples;
        let mut rng = StdRng::seed_from_u64(0);
        let trees = (0..n_trees)
            .map(|_| {
                let data =
                    Array2::<f64>::from_shape_simple_fn((n_rows, n_features as usize), || {
                        rng.random::<f64>()
                    });
                Arc::new(TreeInner::build(&data.view(), n_subsamples, 8, &mut rng))
            })
            .collect();
        ForestInner::with_thread_pool(trees, n_features, None)
    }

    /// Every tree's local leaf indices, shifted by its global offset, must map
    /// onto a distinct slot in `0..n_leaves` with no gaps or overlaps, i.e. the
    /// offsets tile the global leaf-index space (regression test for a
    /// shifted-offset bug where consecutive trees shared the same offset).
    #[test]
    fn leaf_offsets_tile_leaf_index_space() {
        let forest = build_forest(5, 3);

        let total = forest.n_leaves();
        // Sanity: several trees each with several leaves, so tiling is non-trivial.
        assert!(total > forest.trees().len());

        let mut seen = vec![false; total];
        for (tree, offset) in forest.iter() {
            for local in 0..tree.n_leaves() as usize {
                let global = offset + local;
                assert!(
                    global < total,
                    "global leaf id {global} out of range 0..{total}"
                );
                assert!(
                    !seen[global],
                    "global leaf id {global} assigned to two trees"
                );
                seen[global] = true;
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "some global leaf ids were never assigned"
        );
    }

    /// An empty forest has no leaves and its offset table is well-formed.
    #[test]
    fn empty_forest_has_no_leaves() {
        let forest = ForestInner::<f64>::new(3, 1);
        assert_eq!(forest.n_leaves(), 0);
        assert_eq!(forest.n_nodes(), 0);
        assert_eq!(forest.iter().count(), 0);
        assert_eq!(forest.iter_nodes().count(), 0);
    }

    /// Node offsets tile the global node-index space and agree with `n_nodes`.
    #[test]
    fn node_offsets_tile_node_index_space() {
        let forest = build_forest(5, 3);

        let total = forest.n_nodes();
        // Sanity: several trees each with several nodes, so tiling is non-trivial.
        assert!(total > forest.trees().len());

        let mut seen = vec![false; total];
        for (tree, offset) in forest.iter_nodes() {
            for local in 0..tree.nodes().len() {
                let global = offset + local;
                assert!(
                    global < total,
                    "global node id {global} out of range 0..{total}"
                );
                assert!(
                    !seen[global],
                    "global node id {global} assigned to two trees"
                );
                seen[global] = true;
            }
        }
        assert!(
            seen.iter().all(|&s| s),
            "some global node ids were never assigned"
        );
    }

    /// Mutating the tree set must drop the cached leaf and node offsets.
    #[test]
    fn offsets_are_invalidated_on_mutation() {
        let mut forest = build_forest(3, 3);

        let expected_nodes = |forest: &ForestInner<f64>| {
            forest
                .trees()
                .iter()
                .map(|tree| tree.nodes().len())
                .sum::<usize>()
        };
        let expected_leaves = |forest: &ForestInner<f64>| {
            forest
                .trees()
                .iter()
                .map(|tree| tree.n_leaves() as usize)
                .sum::<usize>()
        };

        let removed = forest.try_remove_tree(0).unwrap();
        assert_eq!(forest.n_nodes(), expected_nodes(&forest));
        assert_eq!(forest.n_leaves(), expected_leaves(&forest));

        let removed_again = forest.trees_mut().pop().unwrap();
        assert_eq!(forest.n_nodes(), expected_nodes(&forest));
        assert_eq!(forest.n_leaves(), expected_leaves(&forest));

        let _ = (removed, removed_again);
    }

    /// Cloning carries the cached offsets over unchanged.
    #[test]
    fn clone_preserves_offsets() {
        let forest = build_forest(3, 3);
        let cloned = forest.clone();

        assert_eq!(forest.n_nodes(), cloned.n_nodes());
        assert_eq!(forest.n_leaves(), cloned.n_leaves());
        assert_eq!(
            forest
                .iter_nodes()
                .map(|(_, offset)| offset)
                .collect::<Vec<_>>(),
            cloned
                .iter_nodes()
                .map(|(_, offset)| offset)
                .collect::<Vec<_>>(),
        );
    }
}
