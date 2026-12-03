pub mod rules;
pub mod eval;
pub mod py_rules;
pub mod tactics;
pub mod mcts;
pub mod py_mcts;

use pyo3::prelude::*;

#[pymodule]
fn chess_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    py_rules::register(m)?;
    py_rules::register_tactics(m)?;
    py_mcts::register(m)?;
    Ok(())
}
