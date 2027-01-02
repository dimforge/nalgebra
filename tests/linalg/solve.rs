#![cfg(feature = "proptest-support")]

macro_rules! gen_tests(
    ($module: ident, $scalar: expr) => {
        mod $module {
            use na::{Matrix4, ComplexField};
            #[allow(unused_imports)]
            use crate::core::helper::{RandScalar, RandComplex};
            use crate::proptest::*;
            use proptest::{prop_assert, proptest};

            fn unzero_diagonal<T: ComplexField>(a: &mut Matrix4<T>) {
                for i in 0..4 {
                    if a[(i, i)].clone().norm1() < na::convert(1.0e-7) {
                        a[(i, i)] = T::one();
                    }
                }
            }

            proptest! {
                #[test]
                fn solve_lower_triangular(a in matrix4_($scalar), b in matrix4x5_($scalar)) {
                    let mut a = a;
                    unzero_diagonal(&mut a);
                    let tri = a.lower_triangle();
                    let x   = a.solve_lower_triangular(&b).unwrap();

                    prop_assert!(relative_eq!(tri * x, b, epsilon = 1.0e-7))
                }

                #[test]
                fn solve_upper_triangular(a in matrix4_($scalar), b in matrix4x5_($scalar)) {
                    let mut a = a;
                    unzero_diagonal(&mut a);
                    let tri = a.upper_triangle();
                    let x   = a.solve_upper_triangular(&b).unwrap();

                    prop_assert!(relative_eq!(tri * x, b, epsilon = 1.0e-7))
                }

                #[test]
                fn tr_solve_lower_triangular(a in matrix4_($scalar), b in matrix4x5_($scalar)) {
                    let mut a = a;
                    unzero_diagonal(&mut a);
                    let tri = a.lower_triangle();
                    let x   = a.tr_solve_lower_triangular(&b).unwrap();

                    prop_assert!(relative_eq!(tri.transpose() * x, b, epsilon = 1.0e-7))
                }

                #[test]
                fn tr_solve_upper_triangular(a in matrix4_($scalar), b in matrix4x5_($scalar)) {
                    let mut a = a;
                    unzero_diagonal(&mut a);
                    let tri = a.upper_triangle();
                    let x   = a.tr_solve_upper_triangular(&b).unwrap();

                    prop_assert!(relative_eq!(tri.transpose() * x, b, epsilon = 1.0e-7))
                }
            }
        }
    }
);

gen_tests!(complex, complex_f64());
gen_tests!(f64, PROPTEST_F64);

fn deterministic_lower_f64(n: usize) -> na::DMatrix<f64> {
    na::DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            2.5 + ((i % 5) as f64) * 0.3
        } else if i > j {
            let s = ((i.wrapping_mul(13) + j.wrapping_mul(29)) % 17) as f64 - 8.0;
            s * 0.02
        } else {
            f64::NAN
        }
    })
}

fn deterministic_upper_f64(n: usize) -> na::DMatrix<f64> {
    na::DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            2.5 + ((i % 5) as f64) * 0.3
        } else if i < j {
            let s = ((i.wrapping_mul(13) + j.wrapping_mul(29)) % 17) as f64 - 8.0;
            s * 0.02
        } else {
            f64::NAN
        }
    })
}

#[test]
fn solve_triangular_blocked_all_modes_f64_and_f32() {
    for &n in &[31usize, 32, 33, 65, 97] {
        let l_nan = deterministic_lower_f64(n);
        let l_clean = l_nan.lower_triangle();
        let u_nan = deterministic_upper_f64(n);
        let u_clean = u_nan.upper_triangle();

        for &nrhs in &[1usize, 5, 6, 7, 19] {
            let b =
                na::DMatrix::from_fn(n, nrhs, |i, j| ((i * 7 + j * 11) % 23) as f64 * 0.1 - 1.0);

            // Checked & unchecked lower no-trans
            let mut x = b.clone();
            assert!(l_nan.solve_lower_triangular_mut(&mut x));
            assert!((&l_clean * &x - &b).abs().max() < 1.0e-11);
            let mut xu = b.clone();
            l_nan.solve_lower_triangular_unchecked_mut(&mut xu);
            assert!((&l_clean * &xu - &b).abs().max() < 1.0e-11);

            // Unit-diagonal lower solve (diag = 1.0) and non-unit diagonal fallback (diag = 2.0)
            let mut l_unit = l_clean.clone();
            l_unit.fill_diagonal(1.0);
            let mut x_unit = b.clone();
            assert!(l_nan.solve_lower_triangular_with_diag_mut(&mut x_unit, 1.0));
            assert!((&l_unit * &x_unit - &b).abs().max() < 1.0e-11);
            let mut x_unit_u = b.clone();
            l_nan.solve_lower_triangular_with_diag_unchecked_mut(&mut x_unit_u, 1.0);
            assert!((&l_unit * &x_unit_u - &b).abs().max() < 1.0e-11);

            // Checked & unchecked upper no-trans
            let mut x = b.clone();
            assert!(u_nan.solve_upper_triangular_mut(&mut x));
            assert!((&u_clean * &x - &b).abs().max() < 1.0e-11);
            let mut xu = b.clone();
            u_nan.solve_upper_triangular_unchecked_mut(&mut xu);
            assert!((&u_clean * &xu - &b).abs().max() < 1.0e-11);

            // Checked & unchecked lower trans & adjoint
            let mut x = b.clone();
            assert!(l_nan.tr_solve_lower_triangular_mut(&mut x));
            assert!((l_clean.transpose() * &x - &b).abs().max() < 1.0e-11);
            let mut xu = b.clone();
            l_nan.tr_solve_lower_triangular_unchecked_mut(&mut xu);
            assert!((l_clean.transpose() * &xu - &b).abs().max() < 1.0e-11);

            let mut x = b.clone();
            assert!(l_nan.ad_solve_lower_triangular_mut(&mut x));
            assert!((l_clean.transpose() * &x - &b).abs().max() < 1.0e-11);
            let mut xu = b.clone();
            l_nan.ad_solve_lower_triangular_unchecked_mut(&mut xu);
            assert!((l_clean.transpose() * &xu - &b).abs().max() < 1.0e-11);

            // Checked & unchecked upper trans & adjoint
            let mut x = b.clone();
            assert!(u_nan.tr_solve_upper_triangular_mut(&mut x));
            assert!((u_clean.transpose() * &x - &b).abs().max() < 1.0e-11);
            let mut xu = b.clone();
            u_nan.tr_solve_upper_triangular_unchecked_mut(&mut xu);
            assert!((u_clean.transpose() * &xu - &b).abs().max() < 1.0e-11);

            let mut x = b.clone();
            assert!(u_nan.ad_solve_upper_triangular_mut(&mut x));
            assert!((u_clean.transpose() * &x - &b).abs().max() < 1.0e-11);
            let mut xu = b.clone();
            u_nan.ad_solve_upper_triangular_unchecked_mut(&mut xu);
            assert!((u_clean.transpose() * &xu - &b).abs().max() < 1.0e-11);
        }

        // f32 blocked check (nrhs = 12)
        let l32 = l_nan.map(|v| v as f32);
        let l32_c = l_clean.map(|v| v as f32);
        let u32 = u_nan.map(|v| v as f32);
        let u32_c = u_clean.map(|v| v as f32);
        let b32 = na::DMatrix::from_fn(n, 12, |i, j| ((i + 5 * j) % 13) as f32 * 0.1 - 0.5);

        let mut x32 = b32.clone();
        assert!(l32.solve_lower_triangular_mut(&mut x32));
        assert!((&l32_c * &x32 - &b32).abs().max() < 1.0e-4);

        let mut x32 = b32.clone();
        assert!(l32.tr_solve_lower_triangular_mut(&mut x32));
        assert!((l32_c.transpose() * &x32 - &b32).abs().max() < 1.0e-4);

        let mut x32 = b32.clone();
        assert!(u32.solve_upper_triangular_mut(&mut x32));
        assert!((&u32_c * &x32 - &b32).abs().max() < 1.0e-4);

        let mut x32 = b32.clone();
        assert!(u32.tr_solve_upper_triangular_mut(&mut x32));
        assert!((u32_c.transpose() * &x32 - &b32).abs().max() < 1.0e-4);
    }
}

#[test]
fn solve_triangular_blocked_zero_diag_strided_and_complex() {
    let n = 64;
    let b = na::DMatrix::from_fn(n, 12, |i, j| (i + j + 1) as f64 * 0.1);

    // Zero diagonal in first and second half must return false for all checked solvers.
    for &zero_idx in &[7usize, 55] {
        let mut l = deterministic_lower_f64(n);
        l[(zero_idx, zero_idx)] = 0.0;
        let mut u = deterministic_upper_f64(n);
        u[(zero_idx, zero_idx)] = 0.0;

        assert!(!l.solve_lower_triangular_mut(&mut b.clone()));
        assert!(!l.tr_solve_lower_triangular_mut(&mut b.clone()));
        assert!(!l.ad_solve_lower_triangular_mut(&mut b.clone()));
        assert!(!u.solve_upper_triangular_mut(&mut b.clone()));
        assert!(!u.tr_solve_upper_triangular_mut(&mut b.clone()));
        assert!(!u.ad_solve_upper_triangular_mut(&mut b.clone()));
    }

    // Non-unit row & column strides on both A and B views.
    let l_base = deterministic_lower_f64(n);
    let l_clean = l_base.lower_triangle();
    let u_base = deterministic_upper_f64(n);
    let u_clean = u_base.upper_triangle();
    let mut big_l = na::DMatrix::from_element(2 * n, 2 * n, f64::NAN);
    let mut big_u = na::DMatrix::from_element(2 * n, 2 * n, f64::NAN);
    big_l
        .view_with_steps_mut((0, 0), (n, n), (1, 1))
        .copy_from(&l_base);
    big_u
        .view_with_steps_mut((0, 0), (n, n), (1, 1))
        .copy_from(&u_base);
    let l_strided = big_l.view_with_steps((0, 0), (n, n), (1, 1));
    let u_strided = big_u.view_with_steps((0, 0), (n, n), (1, 1));

    let mut big_b = na::DMatrix::from_fn(2 * n, 24, |i, j| ((i * 3 + j * 5) % 19) as f64 * 0.1);
    let orig_sub = big_b.view_with_steps((0, 0), (n, 12), (1, 1)).clone_owned();
    {
        let mut sub_b = big_b.view_with_steps_mut((0, 0), (n, 12), (1, 1));
        assert!(l_strided.solve_lower_triangular_mut(&mut sub_b));
        assert!(l_strided.tr_solve_lower_triangular_mut(&mut sub_b));
    }
    let sol = big_b.view_with_steps((0, 0), (n, 12), (1, 1)).clone_owned();
    assert!(
        (&l_clean * l_clean.transpose() * &sol - &orig_sub)
            .abs()
            .max()
            < 1.0e-11
    );

    let mut big_b2 = na::DMatrix::from_fn(2 * n, 24, |i, j| ((i * 3 + j * 5) % 19) as f64 * 0.1);
    {
        let mut sub_b = big_b2.view_with_steps_mut((0, 0), (n, 12), (1, 1));
        assert!(u_strided.solve_upper_triangular_mut(&mut sub_b));
        assert!(u_strided.tr_solve_upper_triangular_mut(&mut sub_b));
    }
    let sol2 = big_b2
        .view_with_steps((0, 0), (n, 12), (1, 1))
        .clone_owned();
    assert!(
        (&u_clean * u_clean.transpose() * &sol2 - &orig_sub)
            .abs()
            .max()
            < 1.0e-11
    );

    // Complex<f64> large matrix (64x12) must take fallback and preserve conjugation.
    use num_complex::Complex;
    let lc = na::DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            Complex::new(3.0, 0.5)
        } else if i > j {
            Complex::new(((i + j) % 7) as f64 * 0.02, ((i * 3 + j) % 5) as f64 * 0.02)
        } else {
            Complex::new(0.0, 0.0)
        }
    });
    let bc = na::DMatrix::from_fn(n, 12, |i, j| {
        Complex::new(i as f64 * 0.05, j as f64 * -0.03)
    });
    let mut xc = bc.clone();
    assert!(lc.ad_solve_lower_triangular_mut(&mut xc));
    let err_c = (lc.adjoint() * &xc - &bc)
        .iter()
        .map(|z| z.norm())
        .fold(0.0_f64, f64::max);
    assert!(err_c < 1.0e-11, "complex ad_solve residual {err_c}");
}
