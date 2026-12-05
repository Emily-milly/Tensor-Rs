//! Reduções sobre todos os elementos do tensor.
//!
//! v0.2.0 — Foundation.
//!
//! Estas são reduções "totais" (retornam um único `f64`), análogas ao
//! `sum()` já existente desde v0.1.0. Reduções por eixo (ex.: `mean`
//! apenas ao longo de uma dimensão, mantendo as demais) ficam para uma
//! versão futura, quando broadcasting também estiver disponível.

use super::{Tensor, TensorError};

impl Tensor {
    /// Média aritmética de todos os elementos do tensor.
    ///
    /// Retorna erro se o tensor não tiver elementos.
    pub fn mean(&self) -> Result<f64, TensorError> {
        if self.size() == 0 {
            return Err(TensorError::EmptyReduction);
        }
        Ok(self.sum() / self.size() as f64)
    }

    /// Maior valor entre todos os elementos do tensor.
    ///
    /// Retorna erro se o tensor não tiver elementos. Valores `NaN` são
    /// ignorados na comparação (comportamento de `f64::max`).
    pub fn max(&self) -> Result<f64, TensorError> {
        if self.size() == 0 {
            return Err(TensorError::EmptyReduction);
        }
        Ok(self
            .data()
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max))
    }

    /// Menor valor entre todos os elementos do tensor.
    ///
    /// Retorna erro se o tensor não tiver elementos. Valores `NaN` são
    /// ignorados na comparação (comportamento de `f64::min`).
    pub fn min(&self) -> Result<f64, TensorError> {
        if self.size() == 0 {
            return Err(TensorError::EmptyReduction);
        }
        Ok(self.data().iter().cloned().fold(f64::INFINITY, f64::min))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        Tensor::from_vec(data, shape).unwrap()
    }

    #[test]
    fn test_mean() {
        let a = t(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
        assert_eq!(a.mean().unwrap(), 2.5);
    }

    #[test]
    fn test_max_min() {
        let a = t(vec![3.0, -1.0, 7.0, 2.0], vec![2, 2]);
        assert_eq!(a.max().unwrap(), 7.0);
        assert_eq!(a.min().unwrap(), -1.0);
    }

    #[test]
    fn test_reductions_on_empty_tensor() {
        let empty = Tensor::zeros(vec![0]);
        assert_eq!(empty.mean().unwrap_err(), TensorError::EmptyReduction);
        assert_eq!(empty.max().unwrap_err(), TensorError::EmptyReduction);
        assert_eq!(empty.min().unwrap_err(), TensorError::EmptyReduction);
    }

    #[test]
    fn test_reductions_on_scalar() {
        let s = Tensor::scalar(42.0);
        assert_eq!(s.mean().unwrap(), 42.0);
        assert_eq!(s.max().unwrap(), 42.0);
        assert_eq!(s.min().unwrap(), 42.0);
    }
}
