use tensorust::Tensor;

#[test]
fn integration_reductions_pipeline() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    assert_eq!(a.mean().unwrap(), 3.5);
    assert_eq!(a.max().unwrap(), 6.0);
    assert_eq!(a.min().unwrap(), 1.0);
    assert_eq!(a.sum(), 21.0);
}

#[test]
fn integration_transpose_then_matmul() {
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let a_t = a.transpose().unwrap();
    assert_eq!(a_t.shape(), &[3, 2]);

    let result = a.matmul(&a_t).unwrap();
    assert_eq!(result.shape(), &[2, 2]);
    assert_eq!(result.get(&[0, 1]).unwrap(), result.get(&[1, 0]).unwrap());
}

#[test]
fn integration_slice_and_reduce() {
    let a = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        vec![3, 3],
    )
    .unwrap();

    let last_row = a.slice(0, 2, 3).unwrap();
    assert_eq!(last_row.shape(), &[1, 3]);
    assert_eq!(last_row.mean().unwrap(), 8.0);

    let first_cols = a.slice(1, 0, 2).unwrap();
    assert_eq!(first_cols.shape(), &[3, 2]);
    assert_eq!(first_cols.data(), &[1.0, 2.0, 4.0, 5.0, 7.0, 8.0]);
}
