//! Testes de integração das operações matemáticas fundamentais (v0.1.0).
//! Testam apenas a API pública exposta pela crate `tensorust`.

use tensorust::Tensor;

#[test]
fn integration_elementwise_pipeline() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let b = Tensor::ones(vec![2, 2]);

    let sum = a.add(&b).unwrap();
    let scaled = sum.mul_scalar(2.0);
    let total: f64 = scaled.sum();

    assert_eq!(sum.data(), &[2.0, 3.0, 4.0, 5.0]);
    assert_eq!(scaled.data(), &[4.0, 6.0, 8.0, 10.0]);
    assert_eq!(total, 28.0);
}

#[test]
fn integration_matmul_identity() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
    let identity = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();

    let result = a.matmul(&identity).unwrap();
    assert_eq!(result.data(), a.data());
}

#[test]
fn integration_operators_combination() {
    let a = Tensor::from_vec(vec![2.0, 4.0, 6.0], vec![3]).unwrap();
    let b = Tensor::from_vec(vec![1.0, 2.0, 3.0], vec![3]).unwrap();

    let result = &(&a - &b) * &b;
    assert_eq!(result.data(), &[1.0, 4.0, 9.0]);
}
