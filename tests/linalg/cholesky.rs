#![cfg(all(feature = "proptest-support", feature = "debug"))]

#[test]
// #[rustfmt::skip]
fn cholesky_with_substitute() {
    // Make a tiny covariance matrix with a small covariance value.
    let m = na::Matrix2::new(1.0, f64::NAN, 1.0, 1e-32);
    // Show that the cholesky fails for our matrix. We then try again with a substitute.
    assert!(na::Cholesky::new(m).is_none());
    // ...and show that we get some result this time around.
    assert!(na::Cholesky::new_with_substitute(m, 1e-8).is_some());
}

macro_rules! gen_tests(
    ($module: ident, $scalar: ty) => {
        mod $module {
            use na::debug::RandomSDP;
            use na::dimension::{Const, Dyn};
            use na::{DMatrix, DVector, Matrix4x3, Vector4};
            use rand::{random, distr::uniform::{UniformUsize, UniformSampler}};
            use simba::scalar::ComplexField;
            #[allow(unused_imports)]
            use crate::core::helper::{RandScalar, RandComplex};

            use crate::proptest::*;
            use proptest::{prop_assert, proptest};

            fn random_usize() -> usize {
                let sampler = UniformUsize::new(usize::MIN, usize::MAX).unwrap();
                sampler.sample(&mut rand::rng())
            }

            proptest! {
                #[test]
                fn cholesky(n in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Dyn(n), || random::<$scalar>().0).unwrap();
                    let l = m.clone().cholesky().unwrap().unpack();
                    prop_assert!(relative_eq!(m, &l * l.adjoint(), epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_static(_n in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Const::<4>, || random::<$scalar>().0).unwrap();
                    let chol = m.cholesky().unwrap();
                    let l    = chol.unpack();

                    prop_assert!(relative_eq!(m, &l * l.adjoint(), epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_solve(n in PROPTEST_MATRIX_DIM, nb in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Dyn(n), || random::<$scalar>().0).unwrap();

                    let chol = m.clone().cholesky().unwrap();
                    let b1 = DVector::<$scalar>::new_random(n).map(|e| e.0);
                    let b2 = DMatrix::<$scalar>::new_random(n, nb).map(|e| e.0);

                    let sol1 = chol.solve(&b1);
                    let sol2 = chol.solve(&b2);

                    prop_assert!(relative_eq!(&m * &sol1, b1, epsilon = 1.0e-7));
                    prop_assert!(relative_eq!(&m * &sol2, b2, epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_solve_static(_n in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Const::<4>, || random::<$scalar>().0).unwrap();
                    let chol = m.clone().cholesky().unwrap();
                    let b1 = Vector4::<$scalar>::new_random().map(|e| e.0);
                    let b2 = Matrix4x3::<$scalar>::new_random().map(|e| e.0);

                    let sol1 = chol.solve(&b1);
                    let sol2 = chol.solve(&b2);

                    prop_assert!(relative_eq!(m * sol1, b1, epsilon = 1.0e-7));
                    prop_assert!(relative_eq!(m * sol2, b2, epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_inverse(n in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Dyn(n), || random::<$scalar>().0).unwrap();
                    let m1 = m.clone().cholesky().unwrap().inverse();
                    let id1 = &m  * &m1;
                    let id2 = &m1 * &m;

                    prop_assert!(id1.is_identity(1.0e-7) && id2.is_identity(1.0e-7));
                }

                #[test]
                fn cholesky_inverse_static(_n in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Const::<4>, || random::<$scalar>().0).unwrap();
                    let m1 = m.clone().cholesky().unwrap().inverse();
                    let id1 = &m  * &m1;
                    let id2 = &m1 * &m;

                    prop_assert!(id1.is_identity(1.0e-7) && id2.is_identity(1.0e-7));
                }

                #[test]
                fn cholesky_determinant(n in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Dyn(n), || random::<$scalar>().0).unwrap();
                    let lu_det = m.clone().lu().determinant();
                    assert_relative_eq!(lu_det.imaginary(), 0., epsilon = 1.0e-7);
                    let chol_det = m.cholesky().unwrap().determinant();

                    prop_assert!(relative_eq!(lu_det.real(), chol_det, epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_determinant_static(_n in PROPTEST_MATRIX_DIM) {
                    let m = RandomSDP::new(Const::<4>, || random::<$scalar>().0).unwrap();
                    let lu_det = m.clone().lu().determinant();
                    assert_relative_eq!(lu_det.imaginary(), 0., epsilon = 1.0e-7);
                    let chol_det = m.cholesky().unwrap().determinant();

                    prop_assert!(relative_eq!(lu_det.real(), chol_det, epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_rank_one_update(_n in PROPTEST_MATRIX_DIM) {
                    let mut m = RandomSDP::new(Const::<4>, || random::<$scalar>().0).unwrap();
                    let x = Vector4::<$scalar>::new_random().map(|e| e.0);

                    // this is dirty but $scalar is not a scalar type (its a Rand) in this file
                    let zero = random::<$scalar>().0 * 0.;
                    let one = zero + 1.;
                    let sigma = random::<f64>(); // needs to be a real
                    let sigma_scalar = zero + sigma;

                    // updates cholesky decomposition and reconstructs m updated
                    let mut chol = m.clone().cholesky().unwrap();
                    chol.rank_one_update(&x, sigma);
                    let m_chol_updated = chol.l() * chol.l().adjoint();

                    // updates m manually
                    m.gerc(sigma_scalar, &x, &x, one); // m += sigma * x * x.adjoint()

                    prop_assert!(relative_eq!(m, m_chol_updated, epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_insert_column(n in PROPTEST_MATRIX_DIM) {
                    let n = n.max(1).min(10);

                    let j = random_usize() % n;
                    let m_updated = RandomSDP::new(Dyn(n), || random::<$scalar>().0).unwrap();

                    // build m and col from m_updated
                    let col = m_updated.column(j);
                    let m = m_updated.clone().remove_column(j).remove_row(j);

                    // remove column from cholesky decomposition and rebuild m
                    let chol = m.clone().cholesky().unwrap().insert_column(j, col);
                    let m_chol_updated = chol.l() * chol.l().adjoint();

                    prop_assert!(relative_eq!(m_updated, m_chol_updated, epsilon = 1.0e-7));
                }

                #[test]
                fn cholesky_remove_column(n in PROPTEST_MATRIX_DIM) {
                    let n = n.max(1).min(10);
                    let j = random_usize() % n;
                    let m = RandomSDP::new(Dyn(n), || random::<$scalar>().0).unwrap();

                    // remove column from cholesky decomposition and rebuild m
                    let chol = m.clone().cholesky().unwrap().remove_column(j);
                    let m_chol_updated = chol.l() * chol.l().adjoint();

                    // remove column from m
                    let m_updated = m.remove_column(j).remove_row(j);

                    prop_assert!(relative_eq!(m_updated, m_chol_updated, epsilon = 1.0e-7));
                }
            }
        }
    }
);

gen_tests!(complex, RandComplex<f64>);
gen_tests!(f64, RandScalar<f64>);

#[test]
fn cholesky_non_pd_complex_returns_none() {
    // Regression test for https://github.com/dimforge/nalgebra/issues/1536.
    // A non-positive-definite matrix with Complex<f64> entries must return None,
    // just as it does for f64 entries. The diagonal pivot elements during
    // Cholesky factorization must be real and strictly positive; for complex
    // types, try_sqrt always succeeds, so positivity must be checked explicitly.
    use na::DMatrix;
    use num_complex::Complex;

    // This 2x2 negative-definite matrix is not positive definite.
    let m = DMatrix::from_row_slice(
        2,
        2,
        &[
            Complex::new(-4.0_f64, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(-4.0_f64, 0.0),
        ],
    );
    assert!(na::Cholesky::new(m).is_none());

    // A matrix whose diagonal pivot has a non-positive real part (here a purely
    // imaginary entry, real part 0) is also not positive definite.
    let m2 = DMatrix::from_row_slice(
        2,
        2,
        &[
            Complex::new(0.0_f64, 1.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(1.0_f64, 0.0),
        ],
    );
    assert!(na::Cholesky::new(m2).is_none());
}

fn deterministic_spd_f64(n: usize) -> na::DMatrix<f64> {
    let mut a = na::DMatrix::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let v = if i == j {
                (n as f64) * 1.5 + 2.0 + ((i % 7) as f64) * 0.25
            } else {
                let s = ((i.wrapping_mul(17) ^ j.wrapping_mul(31)) % 19) as f64 - 9.0;
                s * 0.04
            };
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }
    a
}

#[test]
fn cholesky_blocked_sizes_upper_nan_and_unchecked() {
    for &n in &[24usize, 31, 32, 33, 49, 64, 97, 137] {
        let a_ref = deterministic_spd_f64(n);
        let mut a_poison = a_ref.clone();
        for j in 0..n {
            for i in 0..j {
                a_poison[(i, j)] = f64::NAN;
            }
        }

        let chol = na::Cholesky::new(a_poison.clone()).expect("SPD matrix must factor");
        // Strict upper triangle must remain untouched.
        let l_dirty = chol.l_dirty();
        for j in 0..n {
            for i in 0..j {
                assert!(
                    l_dirty[(i, j)].is_nan(),
                    "upper triangle overwritten at ({i}, {j}) for n={n}"
                );
            }
        }
        let l = chol.l();
        let diff = (&l * l.transpose() - &a_ref).abs().max();
        assert!(diff < 1.0e-10, "f64 reconstruction diff {diff} for n={n}");

        let b = na::DMatrix::from_fn(n, 19, |i, j| ((i + 3 * j) % 11) as f64 * 0.1 - 0.5);
        let x = chol.solve(&b);
        let res = (&a_ref * &x - &b).abs().max();
        assert!(res < 1.0e-11, "f64 solve residual {res} for n={n}");

        // Checked f32 path.
        let a32_ref = a_ref.map(|v| v as f32);
        let mut a32_poison = a32_ref.clone();
        for j in 0..n {
            for i in 0..j {
                a32_poison[(i, j)] = f32::NAN;
            }
        }
        let chol32 = na::Cholesky::new(a32_poison).expect("f32 SPD matrix must factor");
        let l32 = chol32.l();
        let diff32 = (&l32 * l32.transpose() - &a32_ref).abs().max();
        assert!(
            diff32 < 1.0e-3,
            "f32 reconstruction diff {diff32} for n={n}"
        );

        // Unchecked f64 and f32 paths.
        let chol_u = na::Cholesky::new_unchecked(a_poison);
        let lu = chol_u.l();
        assert!((&lu * lu.transpose() - &a_ref).abs().max() < 1.0e-10);

        let chol32_u = na::Cholesky::new_unchecked(a32_ref.clone());
        let l32_u = chol32_u.l();
        assert!((&l32_u * l32_u.transpose() - &a32_ref).abs().max() < 1.0e-3);
    }
}

#[test]
fn cholesky_blocked_non_pd_and_substitute() {
    for &bad_col in &[5usize, 35, 60] {
        let mut a = deterministic_spd_f64(64);
        a[(bad_col, bad_col)] = -1.0;
        assert!(
            na::Cholesky::new(a.clone()).is_none(),
            "f64 non-PD at col {bad_col} must return None"
        );
        assert!(
            na::Cholesky::new(a.map(|v| v as f32)).is_none(),
            "f32 non-PD at col {bad_col} must return None"
        );
    }

    // Substitute path on a blocked-size matrix with a zero pivot in the second half.
    let mut a = deterministic_spd_f64(48);
    for i in 0..48 {
        a[(36, i)] = 0.0;
        a[(i, 36)] = 0.0;
    }
    assert!(na::Cholesky::new(a.clone()).is_none());
    let chol = na::Cholesky::new_with_substitute(a, 1.0e-4)
        .expect("new_with_substitute must succeed on zero pivot");
    let l = chol.l();
    assert!((l[(36, 36)] - 1.0e-2).abs() < 1.0e-12);
}
