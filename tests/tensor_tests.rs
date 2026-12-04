//! Testes de integração do Tensor Engine (Versão 1, Etapa 1).
//! Testam apenas a API pública exposta pela crate `tensorust`.

use tensorust::Tensor;

#[test]
fn integration_create_and_reshape() {
    let t = Tensor::from_vec((1..=12).map(|x| x as f64).collect(), vec![3, 4]).unwrap();
    assert_eq!(t.shape(), &[3, 4]);
    assert_eq!(t.size(), 12);

    let r = t.reshape(vec![2, 6]).unwrap();
    assert_eq!(r.shape(), &[2, 6]);
    // Os dados em row-major continuam na mesma ordem linear.
    assert_eq!(r.get(&[0, 0]).unwrap(), 1.0);
    assert_eq!(r.get(&[1, 5]).unwrap(), 12.0);
}

#[test]
fn integration_zeros_ones_scalar() {
    let z = Tensor::zeros(vec![4]);
    let o = Tensor::ones(vec![4]);
    let s = Tensor::scalar(3.5);

    assert_eq!(z.size(), 4);
    assert_eq!(o.size(), 4);
    assert_eq!(s.ndim(), 0);
    assert_eq!(s.get(&[]).unwrap(), 3.5);
}

#[test]
fn integration_get_set_roundtrip() {
    let mut t = Tensor::zeros(vec![2, 2, 2]);
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                t.set(&[i, j, k], (i * 4 + j * 2 + k) as f64).unwrap();
            }
        }
    }
    assert_eq!(t.get(&[1, 1, 1]).unwrap(), 7.0);
    assert_eq!(t.get(&[0, 1, 0]).unwrap(), 2.0);
}
