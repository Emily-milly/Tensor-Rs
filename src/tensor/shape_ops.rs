//! Operações que reorganizam os dados do tensor (além de `reshape`, que
//! já existe em `base.rs` desde v0.1.0 por não mover dados).
//!
//! v0.2.0 — Foundation.
//!
//! - `transpose`: troca linhas por colunas em um tensor 2D.
//! - `slice`: recorta um intervalo `[start, end)` ao longo de uma única
//!   dimensão, mantendo as demais dimensões inalteradas. Funciona para
//!   tensores de qualquer rank.

use super::{Tensor, TensorError};

/// Gera todas as combinações de índices multidimensionais para um dado
/// shape, em ordem row-major. Usado internamente por `slice`.
///
/// Implementação simples (materializa todos os índices em memória);
/// adequada para o escopo desta versão. Otimizações de desempenho para
/// tensores grandes ficam para a Linha 3 (versões avançadas).
fn all_indices(shape: &[usize]) -> Vec<Vec<usize>> {
    if shape.is_empty() {
        return vec![vec![]];
    }
    let mut result = Vec::new();
    let sub = all_indices(&shape[1..]);
    for i in 0..shape[0] {
        for s in &sub {
            let mut idx = Vec::with_capacity(shape.len());
            idx.push(i);
            idx.extend_from_slice(s);
            result.push(idx);
        }
    }
    result
}

impl Tensor {
    /// Transpõe um tensor 2D (troca linhas por colunas).
    ///
    /// Retorna erro se o tensor não for 2D. Transposição de tensores
    /// N-D genéricos (com eixos arbitrários) fica para uma versão futura.
    pub fn transpose(&self) -> Result<Tensor, TensorError> {
        if self.ndim() != 2 {
            return Err(TensorError::TransposeRankError {
                shape: self.shape().to_vec(),
            });
        }
        let (rows, cols) = (self.shape()[0], self.shape()[1]);
        let mut data = vec![0.0; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                // elemento (i, j) do original vira (j, i) no resultado
                data[j * rows + i] = self.get(&[i, j]).expect("índice dentro dos limites");
            }
        }
        Tensor::from_vec(data, vec![cols, rows])
    }

    /// Recorta o intervalo `[start, end)` ao longo da dimensão `dim`,
    /// mantendo as demais dimensões inalteradas. Retorna uma cópia
    /// (não uma view).
    ///
    /// Funciona para tensores de qualquer rank >= 1.
    pub fn slice(&self, dim: usize, start: usize, end: usize) -> Result<Tensor, TensorError> {
        if dim >= self.ndim() {
            return Err(TensorError::SliceDimOutOfRange {
                dim,
                ndim: self.ndim(),
            });
        }
        let dim_size = self.shape()[dim];
        if start >= end || end > dim_size {
            return Err(TensorError::SliceRangeInvalid {
                dim,
                start,
                end,
                dim_size,
            });
        }

        let mut new_shape = self.shape().to_vec();
        new_shape[dim] = end - start;

        let indices = all_indices(&new_shape);
        let mut data = Vec::with_capacity(indices.len());
        for idx in &indices {
            let mut original_idx = idx.clone();
            original_idx[dim] += start;
            data.push(
                self.get(&original_idx)
                    .expect("índice reconstruído deve estar dentro dos limites originais"),
            );
        }

        Tensor::from_vec(data, new_shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        Tensor::from_vec(data, shape).unwrap()
    }

    #[test]
    fn test_transpose_basic() {
        // [[1, 2, 3], [4, 5, 6]] (2x3) -> [[1, 4], [2, 5], [3, 6]] (3x2)
        let a = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = a.transpose().unwrap();
        assert_eq!(b.shape(), &[3, 2]);
        assert_eq!(b.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_transpose_twice_is_identity() {
        let a = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let back = a.transpose().unwrap().transpose().unwrap();
        assert_eq!(back.shape(), a.shape());
        assert_eq!(back.data(), a.data());
    }

    #[test]
    fn test_transpose_rank_error() {
        let a = Tensor::zeros(vec![2, 2, 2]);
        let err = a.transpose().unwrap_err();
        assert!(matches!(err, TensorError::TransposeRankError { .. }));
    }

    #[test]
    fn test_slice_1d() {
        let a = t(vec![10.0, 20.0, 30.0, 40.0, 50.0], vec![5]);
        let s = a.slice(0, 1, 4).unwrap();
        assert_eq!(s.shape(), &[3]);
        assert_eq!(s.data(), &[20.0, 30.0, 40.0]);
    }

    #[test]
    fn test_slice_2d_rows() {
        // matriz 3x2: [[1,2],[3,4],[5,6]], fatiar linhas [1,3) -> [[3,4],[5,6]]
        let a = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let s = a.slice(0, 1, 3).unwrap();
        assert_eq!(s.shape(), &[2, 2]);
        assert_eq!(s.data(), &[3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_slice_2d_cols() {
        // matriz 2x3: [[1,2,3],[4,5,6]], fatiar colunas [1,3) -> [[2,3],[5,6]]
        let a = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let s = a.slice(1, 1, 3).unwrap();
        assert_eq!(s.shape(), &[2, 2]);
        assert_eq!(s.data(), &[2.0, 3.0, 5.0, 6.0]);
    }

    #[test]
    fn test_slice_dim_out_of_range() {
        let a = Tensor::zeros(vec![2, 2]);
        let err = a.slice(5, 0, 1).unwrap_err();
        assert!(matches!(err, TensorError::SliceDimOutOfRange { .. }));
    }

    #[test]
    fn test_slice_invalid_range() {
        let a = Tensor::zeros(vec![4]);
        // start >= end
        assert!(matches!(
            a.slice(0, 2, 2).unwrap_err(),
            TensorError::SliceRangeInvalid { .. }
        ));
        // end > dim_size
        assert!(matches!(
            a.slice(0, 0, 10).unwrap_err(),
            TensorError::SliceRangeInvalid { .. }
        ));
    }
}
