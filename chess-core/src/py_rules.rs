//! Python classes Board / Move with the same API as ai-server/chess_logic.py.
use numpy::ndarray::Array4;
use numpy::{IntoPyArray, PyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::eval::{evaluate, piece_value};
use crate::rules::{encode_into, idx_to_sq, sq_to_idx, Board, Mv, START_FEN};

fn val_err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

#[pyclass(name = "Move", module = "chess_core", from_py_object)]
#[derive(Clone)]
pub struct PyMove {
    pub mv: Mv,
    #[pyo3(get, set)]
    pub san: Option<String>,
}

impl PyMove {
    pub fn from_mv(mv: Mv) -> PyMove {
        PyMove { mv, san: None }
    }
}

#[pymethods]
impl PyMove {
    #[new]
    #[pyo3(signature = (from_sq, to_sq, promotion = None, san = None))]
    fn new(from_sq: &str, to_sq: &str, promotion: Option<&str>, san: Option<String>) -> PyResult<PyMove> {
        let promo = match promotion {
            None | Some("") => None,
            Some(p) => match p.to_ascii_lowercase().as_str() {
                "q" => Some(b'q'),
                "r" => Some(b'r'),
                "b" => Some(b'b'),
                "n" => Some(b'n'),
                _ => return Err(PyValueError::new_err(format!("Invalid promotion: {p:?}"))),
            },
        };
        let mv = Mv { promo, ..Mv::new(sq_to_idx(from_sq).map_err(val_err)?, sq_to_idx(to_sq).map_err(val_err)?) };
        Ok(PyMove { mv, san })
    }
    #[getter]
    fn from_sq(&self) -> String {
        idx_to_sq(self.mv.from)
    }
    #[getter]
    fn to_sq(&self) -> String {
        idx_to_sq(self.mv.to)
    }
    #[getter]
    fn promotion(&self) -> Option<String> {
        self.mv.promo.map(|p| (p as char).to_string())
    }
    #[getter]
    fn from_idx(&self) -> u8 {
        self.mv.from
    }
    #[getter]
    fn to_idx(&self) -> u8 {
        self.mv.to
    }
    #[getter]
    fn is_capture(&self) -> bool {
        self.mv.capture
    }
    #[getter]
    fn is_en_passant(&self) -> bool {
        self.mv.ep
    }
    #[getter]
    fn is_castling(&self) -> bool {
        self.mv.castle
    }
    fn policy_index(&self) -> usize {
        self.mv.policy_index()
    }
    fn uci(&self) -> String {
        self.mv.uci()
    }
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("from", self.from_sq())?;
        d.set_item("to", self.to_sq())?;
        d.set_item("promotion", self.promotion())?;
        d.set_item("san", self.san.clone())?;
        Ok(d)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        match other.cast::<PyMove>() {
            Ok(o) => {
                let o = o.borrow();
                (o.mv.from, o.mv.to, o.mv.promo) == (self.mv.from, self.mv.to, self.mv.promo)
            }
            Err(_) => false,
        }
    }
    fn __hash__(&self) -> u64 {
        ((self.mv.from as u64) << 16) | ((self.mv.to as u64) << 8) | self.mv.promo.unwrap_or(0) as u64
    }
    fn __repr__(&self) -> String {
        format!("Move({})", self.mv.uci())
    }
}

#[pyclass(name = "Board", module = "chess_core", from_py_object)]
#[derive(Clone)]
pub struct PyBoard {
    pub b: Board,
}

/// Borrows each move only while copying it: the cache may contain the move being formatted.
fn moves_of(cache: Option<Vec<Bound<'_, PyMove>>>) -> Option<Vec<Mv>> {
    cache.map(|v| v.iter().map(|m| m.borrow().mv).collect())
}

#[pymethods]
impl PyBoard {
    #[new]
    fn new() -> PyBoard {
        // chess_logic.Board(): empty squares, White to move, KQkq
        PyBoard { b: Board { squares: [0; 64], white_to_move: true, castling: 15, ep: None, halfmove: 0, fullmove: 1 } }
    }
    #[staticmethod]
    #[pyo3(signature = (fen = START_FEN))]
    fn from_fen(fen: &str) -> PyResult<PyBoard> {
        Ok(PyBoard { b: Board::from_fen(fen).map_err(val_err)? })
    }
    fn to_fen(&self) -> String {
        self.b.to_fen()
    }
    fn clone(&self) -> PyBoard {
        PyBoard { b: self.b.clone() }
    }
    fn __copy__(&self) -> PyBoard {
        self.clone()
    }
    #[getter]
    fn turn(&self) -> &'static str {
        if self.b.white_to_move { "w" } else { "b" }
    }
    #[getter]
    fn castling(&self) -> String {
        self.b.castling_str()
    }
    #[getter]
    fn ep_idx(&self) -> Option<u8> {
        self.b.ep
    }
    #[getter]
    fn halfmove_clock(&self) -> u64 {
        self.b.halfmove
    }
    #[getter]
    fn fullmove_number(&self) -> u64 {
        self.b.fullmove
    }
    /// A copy: list of piece letters or None, index 0 = a1.
    #[getter]
    fn squares(&self) -> Vec<Option<String>> {
        self.b.squares.iter().map(|&p| (p != 0).then(|| (p as char).to_string())).collect()
    }
    fn legal_moves(&self) -> Vec<PyMove> {
        self.b.legal_moves().into_iter().map(PyMove::from_mv).collect()
    }
    fn push(&mut self, mv: PyRef<'_, PyMove>) -> PyResult<()> {
        if self.b.squares[mv.mv.from as usize] == 0 {
            return Err(PyValueError::new_err(format!("No piece at {} for move {}", idx_to_sq(mv.mv.from), mv.mv.uci())));
        }
        self.b.push(mv.mv);
        Ok(())
    }
    #[pyo3(signature = (color = None))]
    fn in_check(&self, color: Option<&str>) -> bool {
        match color {
            None => self.b.in_check(),
            Some(c) => self.b.in_check_color(c == "w"),
        }
    }
    #[pyo3(signature = (legal_moves_cache = None))]
    fn game_status(&self, legal_moves_cache: Option<Vec<Bound<'_, PyMove>>>) -> &'static str {
        let legal = moves_of(legal_moves_cache).unwrap_or_else(|| self.b.legal_moves());
        self.b.status(&legal).as_str()
    }
    fn move_to_uci(&self, mv: PyRef<'_, PyMove>) -> String {
        mv.mv.uci()
    }
    #[pyo3(signature = (mv, legal_moves_cache = None))]
    fn move_to_san(&self, mv: Bound<'_, PyMove>, legal_moves_cache: Option<Vec<Bound<'_, PyMove>>>) -> String {
        let m = mv.borrow().mv;
        if self.b.squares[m.from as usize] == 0 {
            return m.uci();
        }
        let legal = moves_of(legal_moves_cache).unwrap_or_else(|| self.b.legal_moves());
        let san = self.b.san(m, &legal);
        mv.borrow_mut().san = Some(san.clone());
        san
    }
    fn evaluate_material_tactical(&self) -> i32 {
        evaluate(&self.b)
    }
    fn __repr__(&self) -> String {
        format!("Board('{}')", self.b.to_fen())
    }
}

#[pyfunction]
fn encode_boards<'py>(py: Python<'py>, boards: Vec<PyRef<'py, PyBoard>>) -> Bound<'py, PyArray4<f32>> {
    let mut a = Array4::<f32>::zeros((boards.len(), 18, 8, 8));
    let flat = a.as_slice_mut().expect("contiguous");
    for (i, b) in boards.iter().enumerate() {
        encode_into(&b.b, &mut flat[i * 1152..(i + 1) * 1152]);
    }
    a.into_pyarray(py)
}

#[pyfunction(name = "sq_to_idx")]
fn py_sq_to_idx(sq: &str) -> PyResult<u8> {
    sq_to_idx(sq).map_err(val_err)
}

#[pyfunction(name = "idx_to_sq")]
fn py_idx_to_sq(idx: u8) -> PyResult<String> {
    if idx >= 64 {
        return Err(PyValueError::new_err(format!("Invalid square index: {idx}")));
    }
    Ok(idx_to_sq(idx))
}

#[pyfunction]
fn move_to_policy_index(from_sq: &str, to_sq: &str) -> PyResult<usize> {
    Ok(sq_to_idx(from_sq).map_err(val_err)? as usize * 64 + sq_to_idx(to_sq).map_err(val_err)? as usize)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_class::<PyBoard>()?;
    m.add_class::<PyMove>()?;
    m.add_function(wrap_pyfunction!(encode_boards, m)?)?;
    m.add_function(wrap_pyfunction!(py_sq_to_idx, m)?)?;
    m.add_function(wrap_pyfunction!(py_idx_to_sq, m)?)?;
    m.add_function(wrap_pyfunction!(move_to_policy_index, m)?)?;
    m.add("START_FEN", START_FEN)?;
    let planes = PyDict::new(py);
    for (i, c) in "PNBRQKpnbrqk".chars().enumerate() {
        planes.set_item(c.to_string(), i)?;
    }
    m.add("PIECE_TO_PLANE", planes)?;
    let values = PyDict::new(py);
    for c in "PNBRQK".chars() {
        values.set_item(c.to_string(), piece_value(c as u8))?;
    }
    m.add("PIECE_VALUES_CP", values)?;
    Ok(())
}

/// Absolute time.perf_counter() deadline -> Instant (None = no deadline).
pub fn deadline_from_perf(py: Python<'_>, deadline_s: Option<f64>) -> PyResult<Option<std::time::Instant>> {
    let Some(d) = deadline_s else { return Ok(None) };
    let now: f64 = py.import("time")?.call_method0("perf_counter")?.extract()?;
    let left = (d - now).max(0.0);
    Ok(Some(std::time::Instant::now() + std::time::Duration::from_secs_f64(left.min(1e6))))
}

#[pyfunction]
fn tactical_move_prior_score(board: PyRef<'_, PyBoard>, mv: PyRef<'_, PyMove>) -> f64 {
    crate::tactics::tactical_move_prior_score(&board.b, mv.mv)
}

#[pyfunction]
fn mvv_lva_key(board: PyRef<'_, PyBoard>, mv: PyRef<'_, PyMove>) -> i32 {
    crate::tactics::mvv_lva_key(&board.b, mv.mv)
}

#[pyfunction]
fn has_mate_in_1(board: PyRef<'_, PyBoard>) -> Option<PyMove> {
    crate::tactics::has_mate_in_1(&board.b).map(PyMove::from_mv)
}

#[pyfunction]
#[pyo3(signature = (child_board, deadline_s = None))]
fn is_forced_mate_in_2(py: Python<'_>, child_board: PyRef<'_, PyBoard>, deadline_s: Option<f64>) -> PyResult<bool> {
    Ok(crate::tactics::is_forced_mate_in_2(&child_board.b, deadline_from_perf(py, deadline_s)?))
}

#[pyfunction]
#[pyo3(signature = (board, alpha, beta, depth_left = 2, deadline_s = None))]
fn quiescence_cp(py: Python<'_>, board: PyRef<'_, PyBoard>, alpha: i32, beta: i32, depth_left: i32, deadline_s: Option<f64>) -> PyResult<i32> {
    Ok(crate::tactics::quiescence_cp(&board.b, alpha, beta, depth_left, deadline_from_perf(py, deadline_s)?))
}

pub fn register_tactics(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tactical_move_prior_score, m)?)?;
    m.add_function(wrap_pyfunction!(mvv_lva_key, m)?)?;
    m.add_function(wrap_pyfunction!(has_mate_in_1, m)?)?;
    m.add_function(wrap_pyfunction!(is_forced_mate_in_2, m)?)?;
    m.add_function(wrap_pyfunction!(quiescence_cp, m)?)?;
    Ok(())
}
