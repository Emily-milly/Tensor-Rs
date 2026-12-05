//! Operações matemáticas fundamentais sobre `Tensor`.
//!
//! v0.1.0 — Prototype.
//!
//! Escopo proposital desta versão:
//! - Operações elementwise: adição, subtração, multiplicação, divisão
//!   (exigem shapes idênticos; broadcasting fica para uma versão futura
//!   da linha de Tensor Engine).
//! - Operações escalares: soma, subtração, multiplicação, divisão por um
//!   único `f64`.
//! - Negação unária.
//! - Multiplicação de matrizes (`matmul`) para tensores 2D.
//! - Redução simples: `sum()`.
//!
//! Operadores Rust idiomáticos (`+`, `-`, `*`, `/`, unário `-`) são
//! fornecidos como conveniência sobre `&Tensor`, delegando para os
//! métodos seguros que retornam `Result`. Os operadores entram em
//! pânico em caso de erro (comportamento padrão em bibliotecas de
//! tensores); para tratamento de erro explícito, use os métodos
//! `checked_*` ou os próprios métodos base que retornam `Result`.

use super::{Tensor, TensorError};
use std::ops::{Add, Div, Mul, Neg, Sub};

impl Tensor {
    /// Aplica uma função elementwise entre dois tensores de mesmo shape.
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

    /// Aplica uma função unária a cada elemento, preservando o shape.
    fn map<F>(&self, f: F) -> Tensor
    where
        F: Fn(f64) -> f64,
    {
        let data: Vec<f64> = self.data().iter().map(|&x| f(x)).collect();
        // Seguro: shape não muda e número de elementos é preservado.
        Tensor::from_vec(data, self.shape().to_vec())
            .expect("map preserva o shape original, não deveria falhar")
    }

    /// Soma elementwise. Requer que `self` e `other` tenham o mesmo shape.
    pub fn add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |a, b| a + b)
    }

    /// Subtração elementwise. Requer que `self` e `other` tenham o mesmo shape.
    pub fn sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |a, b| a - b)
    }

    /// Multiplicação elementwise (produto de Hadamard). Requer mesmo shape.
    pub fn mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        self.elementwise(other, |a, b| a * b)
    }

    /// Divisão elementwise. Requer mesmo shape. Retorna erro se algum
    /// divisor for zero.
    pub fn div(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if other.data().iter().any(|&v| v == 0.0) {
            return Err(TensorError::DivisionByZero);
        }
        self.elementwise(other, |a, b| a / b)
    }

    /// Soma um escalar a todos os elementos.
    pub fn add_scalar(&self, scalar: f64) -> Tensor {
        self.map(|x| x + scalar)
    }

    /// Subtrai um escalar de todos os elementos.
    pub fn sub_scalar(&self, scalar: f64) -> Tensor {
        self.map(|x| x - scalar)
    }

    /// Multiplica todos os elementos por um escalar.
    pub fn mul_scalar(&self, scalar: f64) -> Tensor {
        self.map(|x| x * scalar)
    }

    /// Divide todos os elementos por um escalar. Retorna erro se o
    /// escalar for zero.
    pub fn div_scalar(&self, scalar: f64) -> Result<Tensor, TensorError> {
        if scalar == 0.0 {
            return Err(TensorError::DivisionByZero);
        }
        Ok(self.map(|x| x / scalar))
    }

    /// Negação unária: multiplica todos os elementos por -1.
    pub fn negate(&self) -> Tensor {
        self.map(|x| -x)
    }

    /// Soma de todos os elementos do tensor (redução total).
    pub fn sum(&self) -> f64 {
        self.data().iter().sum()
    }

    /// Multiplicação de matrizes (produto matricial clássico) para
    /// tensores 2D. Não há broadcasting nem suporte a tensores com
    /// rank diferente de 2 nesta versão.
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
                    // self[i, k] * other[k, j]
                    acc += self.get(&[i, k]).unwrap() * other.get(&[k, j]).unwrap();
                }
                result[i * n + j] = acc;
            }
        }

        Tensor::from_vec(result, vec![m, n])
    }
}

// --- Operadores idiomáticos (&Tensor), delegando para os métodos acima ---
// Entram em pânico em caso de shapes incompatíveis, seguindo a convenção
// comum de operadores aritméticos em bibliotecas de tensores (ndarray,
// tch-rs, etc.). Para controle de erro explícito, use `Tensor::add`,
// `Tensor::sub`, `Tensor::mul`, `Tensor::div` diretamente.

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
        // A (2x3) x B (3x2) = C (2x2)
        let a = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = t(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]);
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape(), &[2, 2]);
        // linha0: [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
        // linha1: [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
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
