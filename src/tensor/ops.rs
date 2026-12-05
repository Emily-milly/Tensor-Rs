use super::{Tensor, TensorError};
use std::ops::{Add, Div, Mul, Neg, Sub};

impl Tensor {
    fn elementwise<F>(&self, other: &Tensor, f: F) -> Result<Tensor, TensorError>
    where
        F: Fn(f64, f64) -> f64,
    {
        if self.shape() != other.shape() {
            return Err(TensorError::ShapeMismatch {
                a: self.shape().to_vec(),
                b: other.shape().to_vec(),
            });
        }
        let data: Vec<f64> = self
            .data()
            .iter()
            .zip(other.data().iter())
            .map(|(&x, &y)| f(x, y))
            .collect();
        Tensor::from_vec(data, self.shape().to_vec())
    }

    fn map<F>(&self, f: F) -> Tensor
    where
        F: Fn(f64) -> f64,
    {
        let data: Vec<f64> = self.data().iter().map(|&x| f(x)).collect();
        Tensor::from_vec(data, self.shape().to_vec())
            .expect("map preserva o shape original, não deveria falhar")
    }

    pub fn add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |a, b| a - b)
    }

    pub fn mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |a, b| a * b)
    }

    pub fn div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if other.data().iter().any(|&v| v == 0.0) {
            return Err(TensorError::DivisionByZero);
        }
        self.elementwise(other, |a, b| a / b)
    }

    pub fn add_scalar(&self, scalar: f64) -> Tensor {
        self.map(|x| x + scalar)
    }

    pub fn sub_scalar(&self, scalar: f64) -> Tensor {
        self.map(|x| x - scalar)
    }

    pub fn mul_scalar(&self, scalar: f64) -> Tensor {
        self.map(|x| x * scalar)
    }

    pub fn div_scalar(&self, scalar: f64) -> Result<Tensor, TensorError> {
        if scalar == 0.0 {
            return Err(TensorError::DivisionByZero);
        }
        Ok(self.map(|x| x / scalar))
    }

    pub fn negate(&self) -> Tensor {
        self.map(|x| -x)
    }

    pub fn sum(&self) -> f64 {
        self.data().iter().sum()
    }

    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if self.ndim() != 2 {
            return Err(TensorError::MatMulRankError {
                shape: self.shape().to_vec(),
            });
        }
        if other.ndim() != 2 {
            return Err(TensorError::MatMulRankError {
                shape: other.shape().to_vec(),
            });
        }

        let (m, k_a) = (self.shape()[0], self.shape()[1]);
        let (k_b, n) = (other.shape()[0], other.shape()[1]);

        if k_a != k_b {
            return Err(TensorError::MatMulDimMismatch {
                a: self.shape().to_vec(),
                b: other.shape().to_vec(),
            });
        }

        let mut result = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for k in 0..k_a {
                    acc += self.get(&[i, k]).unwrap() * other.get(&[k, j]).unwrap();
                }
                result[i * n + j] = acc;
            }
        }

        Tensor::from_vec(result, vec![m, n])
    }
}

impl Add for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        Tensor::add(self, rhs).expect("falha ao somar tensores (shapes incompatíveis)")
    }
}

impl Sub for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        Tensor::sub(self, rhs).expect("falha ao subtrair tensores (shapes incompatíveis)")
    }
}

impl Mul for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        Tensor::mul(self, rhs).expect("falha ao multiplicar tensores (shapes incompatíveis)")
    }
}

impl Div for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: &Tensor) -> Tensor {
        Tensor::div(self, rhs).expect("falha ao dividir tensores (shapes incompatíveis ou divisão por zero)")
    }
}

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::negate(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(data: Vec<f64>, shape: Vec<usize>) -> Tensor {
        Tensor::from_vec(data, shape).unwrap()
    }

    #[test]
    fn test_add_elementwise() {
        let a = t(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = t(vec![10.0, 20.0, 30.0, 40.0], vec![2, 2]);
        let r = a.add(&b).unwrap();
        assert_eq!(r.data(), &[11.0, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn test_add_shape_mismatch() {
        let a = t(vec![1.0, 2.0], vec![2]);
        let b = t(vec![1.0, 2.0, 3.0], vec![3]);
        let err = a.add(&b).unwrap_err();
        assert!(matches!(err, TensorError::ShapeMismatch { .. }));
    }

    #[test]
    fn test_sub_mul_div_elementwise() {
        let a = t(vec![4.0, 9.0], vec![2]);
        let b = t(vec![2.0, 3.0], vec![2]);
        assert_eq!(a.sub(&b).unwrap().data(), &[2.0, 6.0]);
        assert_eq!(a.mul(&b).unwrap().data(), &[8.0, 27.0]);
        assert_eq!(a.div(&b).unwrap().data(), &[2.0, 3.0]);
    }

    #[test]
    fn test_div_by_zero_elementwise() {
        let a = t(vec![1.0, 2.0], vec![2]);
        let b = t(vec![1.0, 0.0], vec![2]);
        let err = a.div(&b).unwrap_err();
        assert_eq!(err, TensorError::DivisionByZero);
    }

    #[test]
    fn test_scalar_ops() {
        let a = t(vec![1.0, 2.0, 3.0], vec![3]);
        assert_eq!(a.add_scalar(10.0).data(), &[11.0, 12.0, 13.0]);
        assert_eq!(a.sub_scalar(1.0).data(), &[0.0, 1.0, 2.0]);
        assert_eq!(a.mul_scalar(2.0).data(), &[2.0, 4.0, 6.0]);
        assert_eq!(a.div_scalar(2.0).unwrap().data(), &[0.5, 1.0, 1.5]);
        assert_eq!(a.div_scalar(0.0).unwrap_err(), TensorError::DivisionByZero);
    }

    #[test]
    fn test_negate_and_sum() {
        let a = t(vec![1.0, -2.0, 3.0], vec![3]);
        assert_eq!(a.negate().data(), &[-1.0, 2.0, -3.0]);
        assert_eq!(a.sum(), 2.0);
    }

    #[test]
    fn test_matmul_basic() {
        let a = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = t(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        assert_eq!(c.data(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn test_matmul_dim_mismatch() {
        let a = t(vec![1.0, 2.0], vec![1, 2]);
        let b = t(vec![1.0, 2.0], vec![1, 2]);
        let err = a.matmul(&b).unwrap_err();
        assert!(matches!(err, TensorError::MatMulDimMismatch { .. }));
    }

    #[test]
    fn test_matmul_rank_error() {
        let a = t(vec![1.0, 2.0], vec![2]);
        let b = t(vec![1.0, 2.0], vec![2]);
        let err = a.matmul(&b).unwrap_err();
        assert!(matches!(err, TensorError::MatMulRankError { .. }));
    }

    #[test]
    fn test_operators() {
        let a = t(vec![1.0, 2.0], vec![2]);
        let b = t(vec![3.0, 4.0], vec![2]);
        assert_eq!((&a + &b).data(), &[4.0, 6.0]);
        assert_eq!((&a - &b).data(), &[-2.0, -2.0]);
        assert_eq!((&a * &b).data(), &[3.0, 8.0]);
        assert_eq!((&b / &a).data(), &[3.0, 2.0]);
        assert_eq!((-&a).data(), &[-1.0, -2.0]);
    }

    #[test]
    #[should_panic(expected = "shapes incompatíveis")]
    fn test_add_operator_panics_on_mismatch() {
        let a = t(vec![1.0], vec![1]);
        let b = t(vec![1.0, 2.0], vec![2]);
        let _ = &a + &b;
    }
}
