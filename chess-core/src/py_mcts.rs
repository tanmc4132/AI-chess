//! Python side of the MCTS: Node handles, EvalCache, Search (select / expand / roots).
use std::sync::{Arc, Mutex};

use numpy::ndarray::Array4;
use numpy::{IntoPyArray, PyArray4, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::mcts::{EvalCache, Search, SharedTree, Tree, NONE};
use crate::py_rules::{PyBoard, PyMove};
use crate::rules::encode_into;

#[pyclass(name = "EvalCache", module = "chess_core")]
pub struct PyEvalCache {
    pub inner: Arc<Mutex<EvalCache>>,
}

#[pymethods]
impl PyEvalCache {
    #[new]
    fn new(capacity: usize) -> PyEvalCache {
        PyEvalCache { inner: Arc::new(Mutex::new(EvalCache::new(capacity.max(1)))) }
    }
    fn __len__(&self) -> usize {
        self.inner.lock().unwrap().map.len()
    }
    fn clear(&self) {
        self.inner.lock().unwrap().clear();
    }
}

/// Handle to one node of a search tree. Re-pointed in place when its subtree is reused as a root.
#[pyclass(name = "Node", module = "chess_core")]
pub struct PyNode {
    pub tree: SharedTree,
    pub idx: u32,
}

impl PyNode {
    fn with<R>(&self, f: impl FnOnce(&crate::mcts::Node) -> R) -> R {
        f(&self.tree.lock().unwrap().nodes[self.idx as usize])
    }
    fn handle(&self, idx: u32) -> PyNode {
        PyNode { tree: self.tree.clone(), idx }
    }
}

#[pymethods]
impl PyNode {
    #[getter(r#move)]
    fn mv(&self) -> Option<PyMove> {
        self.with(|n| n.mv.map(PyMove::from_mv))
    }
    #[getter]
    fn prior(&self) -> f64 {
        self.with(|n| n.prior)
    }
    #[getter]
    fn visits(&self) -> i64 {
        self.with(|n| n.visits)
    }
    #[getter]
    fn value_sum(&self) -> f64 {
        self.with(|n| n.value_sum)
    }
    #[getter]
    fn draw_sum(&self) -> f64 {
        self.with(|n| n.draw_sum)
    }
    #[getter]
    fn is_expanded(&self) -> bool {
        self.with(|n| n.expanded)
    }
    #[getter]
    fn terminal_value(&self) -> Option<f64> {
        self.with(|n| n.terminal)
    }
    #[getter]
    fn children(&self) -> Vec<PyNode> {
        let range = self.with(|n| n.children());
        range.map(|c| self.handle(c)).collect()
    }
    #[getter]
    fn parent(&self) -> Option<PyNode> {
        let p = self.with(|n| n.parent);
        (p != NONE).then(|| self.handle(p))
    }
    /// The node's board if already built (children build theirs lazily), else None.
    #[getter]
    fn board(&self) -> Option<PyBoard> {
        self.with(|n| n.board.clone().map(|b| PyBoard { b }))
    }
    fn ensure_board(&self) -> PyBoard {
        PyBoard { b: self.tree.lock().unwrap().ensure_board(self.idx).clone() }
    }
    fn q_value(&self) -> f64 {
        self.with(|n| n.q())
    }
    fn d_value(&self) -> f64 {
        self.with(|n| n.d())
    }
    #[pyo3(signature = (max_plies = 6))]
    fn pv_san(&self, max_plies: usize) -> Vec<String> {
        self.tree.lock().unwrap().pv_san(self.idx, max_plies)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<PyNode>() {
            Ok(o) => {
                let o = o.borrow();
                Arc::ptr_eq(&o.tree, &self.tree) && o.idx == self.idx
            }
            Err(_) => false,
        }
    }
    fn __hash__(&self) -> u64 {
        (Arc::as_ptr(&self.tree) as u64) ^ ((self.idx as u64) << 1)
    }
}

#[pyclass(name = "Search", module = "chess_core")]
pub struct PySearch {
    search: Search,
    handles: Vec<Py<PyNode>>,
}

#[pymethods]
impl PySearch {
    /// One search per board. reuse_roots[i] (a Node holding boards[i]) is copied into a fresh tree
    /// and that same Node object is re-pointed to it, so it becomes the new, detached root.
    #[new]
    #[pyo3(signature = (boards, add_dirichlet, simulations, batch_size, c_puct, time_limit_ms, w_nn, cache, reuse_roots = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        boards: Vec<PyRef<'_, PyBoard>>,
        add_dirichlet: Vec<bool>,
        simulations: i64,
        batch_size: usize,
        c_puct: f64,
        time_limit_ms: f64,
        w_nn: f64,
        cache: PyRef<'_, PyEvalCache>,
        reuse_roots: Option<Vec<Option<Py<PyNode>>>>,
    ) -> PyResult<PySearch> {
        let n = boards.len();
        if add_dirichlet.len() != n || reuse_roots.as_ref().is_some_and(|r| r.len() != n) {
            return Err(PyValueError::new_err("boards, add_dirichlet and reuse_roots must have the same length"));
        }
        let reuse = reuse_roots.unwrap_or_else(|| (0..n).map(|_| None).collect());
        let mut roots = Vec::with_capacity(n);
        let mut handles = Vec::with_capacity(n);
        for ((b, flag), r) in boards.iter().zip(add_dirichlet).zip(reuse) {
            let (tree, handle): (SharedTree, Py<PyNode>) = match r {
                None => {
                    let tree = Arc::new(Mutex::new(Tree::new(b.b.clone())));
                    let h = Py::new(py, PyNode { tree: tree.clone(), idx: 0 })?;
                    (tree, h)
                }
                Some(h) => {
                    let copy = {
                        let node = h.borrow(py);
                        let mut old = node.tree.lock().unwrap();
                        old.copy_subtree(node.idx)
                    };
                    let tree = Arc::new(Mutex::new(copy));
                    {
                        let mut node = h.borrow_mut(py);
                        node.tree = tree.clone();
                        node.idx = 0;
                    }
                    (tree, h)
                }
            };
            roots.push((tree, flag));
            handles.push(handle);
        }
        let search = Search::new(roots, simulations, batch_size, c_puct, time_limit_ms, w_nn, cache.inner.clone());
        Ok(PySearch { search, handles })
    }

    /// float32 (N, 18, 8, 8) positions that need the network this step, or None when done.
    fn select<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray4<f32>>> {
        let boards = py.detach(|| self.search.select())?;
        let mut a = Array4::<f32>::zeros((boards.len(), 18, 8, 8));
        let flat = a.as_slice_mut().expect("contiguous");
        for (i, b) in boards.iter().enumerate() {
            encode_into(b, &mut flat[i * 1152..(i + 1) * 1152]);
        }
        Some(a.into_pyarray(py))
    }

    /// Network outputs for the last select(): logits (N, 4096) and WDL probabilities (N, 3).
    fn expand(&mut self, py: Python<'_>, logits: PyReadonlyArray2<'_, f32>, wdl: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        let l = logits.as_array().to_owned();
        let w = wdl.as_array().to_owned();
        if l.ncols() != 4096 || w.ncols() != 3 || l.nrows() != w.nrows() {
            return Err(PyValueError::new_err("expand: expected logits (N, 4096) and wdl (N, 3)"));
        }
        let (l, w) = (l.as_standard_layout().to_owned(), w.as_standard_layout().to_owned());
        py.detach(|| self.search.expand(l.as_slice().unwrap(), w.as_slice().unwrap()));
        Ok(())
    }

    /// Per board: (root Node, nodes, max depth, new simulations), as _run_mcts_multi returned.
    fn roots(&self, py: Python<'_>) -> Vec<(Py<PyNode>, i64, i64, i64)> {
        self.handles
            .iter()
            .zip(&self.search.roots)
            .map(|(h, r)| (h.clone_ref(py), r.nodes, r.depth, r.sims))
            .collect()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEvalCache>()?;
    m.add_class::<PyNode>()?;
    m.add_class::<PySearch>()?;
    Ok(())
}
