//! Tensor Engine.
//!
//! Este módulo é organizado em arquivos por responsabilidade:
//! - `base`: a struct `Tensor`, `TensorError`, criação, indexação e reshape.
//! - `ops`: operações matemáticas fundamentais (elementwise, escalar, matmul).
//! - `reductions`: reduções (`mean`, `max`, `min`).
//! - `shape_ops`: operações que mudam a forma dos dados (`transpose`, `slice`).
//!
//! Essa separação foi introduzida em v0.2.0 (Foundation); em v0.1.0 tudo
//! vivia em um único arquivo.

mod base;
mod ops;
mod reductions;
mod shape_ops;

pub use base::{Tensor, TensorError};
