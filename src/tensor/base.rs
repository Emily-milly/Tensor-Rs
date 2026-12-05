use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    ShapeDataMismatch { expected: usize, got: usize },
    InvalidReshape { from: Vec<usize>, to: Vec<usize> },
    IndexOutOfBounds {
        index: Vec<usize>,
        shape: Vec<usize>,
    },
    RankMismatch { expected: usize, got: usize },
    ShapeMismatch { a: Vec<usize>, b: Vec<usize> },
    MatMulRankError { shape: Vec<usize> },
    MatMulDimMismatch { a: Vec<usize>, b: Vec<usize> },
    DivisionByZero,
    EmptyReduction,
    TransposeRankError { shape: Vec<usize> },
    SliceDimOutOfRange { dim: usize, ndim: usize },
    SliceRangeInvalid {
        dim: usize,
        start: usize,
        end: usize,
        dim_size: usize,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeDataMismatch { expected, got } => write!(
                f,
                "shape espera {} elemento(s), mas {} foram fornecidos",
                expected, got
            ),
            TensorError::InvalidReshape { from, to } => write!(
                f,
                "não é possível fazer reshape de {:?} para {:?}: número de elementos difere",
                from, to
            ),
            TensorError::IndexOutOfBounds { index, shape } => write!(
                f,
                "índice {:?} fora dos limites para shape {:?}",
                index, shape
            ),
            TensorError::RankMismatch { expected, got } => write!(
                f,
                "número de índices incorreto: esperado {}, recebido {}",
                expected, got
            ),
            TensorError::ShapeMismatch { a, b } => write!(
                f,
                "operação elementwise requer shapes iguais: {:?} vs {:?} (broadcasting ainda não implementado nesta versão)",
                a, b
            ),
            TensorError::MatMulRankError { shape } => write!(
                f,
                "matmul requer tensores 2D (matrizes); recebido shape {:?}",
                shape
            ),
            TensorError::MatMulDimMismatch { a, b } => write!(
                f,
                "dimensões incompatíveis para matmul: A{:?} x B{:?} (colunas de A devem ser iguais às linhas de B)",
                a, b
            ),
            TensorError::DivisionByZero => write!(f, "divisão por zero"),
            TensorError::EmptyReduction => {
                write!(f, "não é possível reduzir (mean/max/min) um tensor vazio")
            }
            TensorError::TransposeRankError { shape } => write!(
                f,
                "transpose requer um tensor 2D; recebido shape {:?}",
                shape
            ),
            TensorError::SliceDimOutOfRange { dim, ndim } => write!(
                f,
                "dimensão {} inválida para slice: tensor tem {} dimensão(ões)",
                dim, ndim
            ),
            TensorError::SliceRangeInvalid {
                dim,
                start,
                end,
                dim_size,
            } => write!(
                f,
                "intervalo de slice inválido na dimensão {}: [{}, {}) para tamanho {}",
                dim, start, end, dim_size
            ),
        }
    }
}

impl std::error::Error for TensorError {}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f64>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    pub fn from_vec(data: Vec<f64>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(TensorError::ShapeDataMismatch {
                expected,
                got: data.len(),
            });
        }
        let strides = Self::compute_strides(&shape);
        Ok(Tensor {
            data,
            shape,
            strides,
        })
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let strides = Self::compute_strides(&shape);
        Tensor {
            data: vec![0.0; size],
            shape,
            strides,
        }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        let strides = Self::compute_strides(&shape);
        Tensor {
            data: vec![1.0; size],
            shape,
            strides,
        }
    }

    pub fn scalar(value: f64) -> Self {
        Tensor {
            data: vec![value],
            shape: vec![],
            strides: vec![],
        }
    }

    fn compute_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        strides
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn size(&self) -> usize {
        self.data.len()
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    fn linear_index(&self, index: &[usize]) -> Result<usize, TensorError> {
        if index.len() != self.shape.len() {
            return Err(TensorError::RankMismatch {
                expected: self.shape.len(),
                got: index.len(),
            });
        }
        for (dim, (&idx, &dim_size)) in index.iter().zip(self.shape.iter()).enumerate() {
            if idx >= dim_size {
                let _ = dim;
                return Err(TensorError::IndexOutOfBounds {
                    index: index.to_vec(),
                    shape: self.shape.clone(),
                });
            }
        }
        let linear = index
            .iter()
            .zip(self.strides.iter())
            .map(|(idx, stride)| idx * stride)
            .sum();
        Ok(linear)
    }

    pub fn get(&self, index: &[usize]) -> Result<f64, TensorError> {
        let linear = self.linear_index(index)?;
        Ok(self.data[linear])
    }

    pub fn set(&mut self, index: &[usize], value: f64) -> Result<(), TensorError> {
        let linear = self.linear_index(index)?;
        self.data[linear] = value;
        Ok(())
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Tensor, TensorError> {
        let new_size: usize = new_shape.iter().product();
        if new_size != self.data.len() {
            return Err(TensorError::InvalidReshape {
                from: self.shape.clone(),
                to: new_shape,
            });
        }
        let strides = Self::compute_strides(&new_shape);
        Ok(Tensor {
            data: self.data.clone(),
            shape: new_shape,
            strides,
        })
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor(shape={:?}, data={:?})", self.shape, self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_from_vec_valid() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        assert_eq!(t.shape(), &[2, 2]);
        assert_eq!(t.size(), 4);
    }

    #[test]
    fn test_from_vec_shape_mismatch() {
        let err = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![2, 2]).unwrap_err();
        assert_eq!(
            err,
            TensorError::ShapeDataMismatch {
                expected: 4,
                got: 3
            }
        );
    }

    #[test]
    fn test_zeros_and_ones() {
        let z = Tensor::zeros(vec![2, 3]);
        assert_eq!(z.size(), 6);
        assert!(z.data().iter().all(|&v| v == 0.0));

        let o = Tensor::ones(vec![3]);
        assert_eq!(o.size(), 3);
        assert!(o.data().iter().all(|&v| v == 1.0));
    }

    #[test]
    fn test_scalar() {
        let s = Tensor::scalar(42.0);
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.size(), 1);
        assert_eq!(s.get(&[]).unwrap(), 42.0);
    }

    #[test]
    fn test_get_set_2d() {
        let mut t = Tensor::zeros(vec![2, 3]);
        t.set(&[0, 0], 1.0).unwrap();
        t.set(&[1, 2], 9.0).unwrap();
        assert_eq!(t.get(&[0, 0]).unwrap(), 1.0);
        assert_eq!(t.get(&[1, 2]).unwrap(), 9.0);
        assert_eq!(t.get(&[0, 1]).unwrap(), 0.0);
    }

    #[test]
    fn test_get_out_of_bounds() {
        let t = Tensor::zeros(vec![2, 2]);
        let err = t.get(&[2, 0]).unwrap_err();
        assert!(matches!(err, TensorError::IndexOutOfBounds { .. }));
    }

    #[test]
    fn test_get_rank_mismatch() {
        let t = Tensor::zeros(vec![2, 2]);
        let err = t.get(&[0]).unwrap_err();
        assert_eq!(
            err,
            TensorError::RankMismatch {
                expected: 2,
                got: 1
            }
        );
    }

    #[test]
    fn test_reshape_valid() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let r = t.reshape(vec![3, 2]).unwrap();
        assert_eq!(r.shape(), &[3, 2]);
        assert_eq!(r.get(&[0, 0]).unwrap(), 1.0);
        assert_eq!(r.get(&[2, 1]).unwrap(), 6.0);
    }

    #[test]
    fn test_reshape_invalid() {
        let t = Tensor::zeros(vec![2, 3]);
        let err = t.reshape(vec![4, 2]).unwrap_err();
        assert!(matches!(err, TensorError::InvalidReshape { .. }));
    }

    #[test]
    fn test_row_major_layout() {
        let t = Tensor::from_vec(vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0], vec![2, 3]).unwrap();
        assert_eq!(t.get(&[0, 2]).unwrap(), 12.0);
        assert_eq!(t.get(&[1, 0]).unwrap(), 20.0);
    }

    #[test]
    fn test_display() {
        let t = Tensor::from_vec(vec![1.0, 2.0], vec![2]).unwrap();
        let s = format!("{}", t);
        assert!(s.contains("shape"));
    }
}
