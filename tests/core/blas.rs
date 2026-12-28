use na::{Matrix2, Vector3, geometry::Quaternion};
use num_traits::{One, Zero};

#[test]
fn gemm_noncommutative() {
    type Qf64 = Quaternion<f64>;
    let i = Qf64::from_imag(Vector3::new(1.0, 0.0, 0.0));
    let j = Qf64::from_imag(Vector3::new(0.0, 1.0, 0.0));
    let k = Qf64::from_imag(Vector3::new(0.0, 0.0, 1.0));

    let m1 = Matrix2::new(k, Qf64::zero(), j, i);
    // this is the inverse of m1
    let m2 = Matrix2::new(-k, Qf64::zero(), Qf64::one(), -i);

    let mut res: Matrix2<Qf64> = Matrix2::zero();
    res.gemm(Qf64::one(), &m1, &m2, Qf64::zero());
    assert_eq!(res, Matrix2::identity());

    let mut res: Matrix2<Qf64> = Matrix2::identity();
    res.gemm(k, &m1, &m2, -k);
    assert_eq!(res, Matrix2::zero());
}

#[cfg(feature = "proptest-support")]
mod blas_proptest {
    use crate::proptest::{PROPTEST_F64, PROPTEST_MATRIX_DIM};
    use na::{DMatrix, DVector};
    use proptest::{prop_assert, proptest};

    proptest! {
        /*
         *
         * Symmetric operators.
         *
         */
        #[test]
        fn gemv_symm(n in PROPTEST_MATRIX_DIM, alpha in PROPTEST_F64, beta in PROPTEST_F64) {
            let a = DMatrix::<f64>::new_random(n, n);
            let a = &a * a.transpose();

            let x = DVector::new_random(n);
            let mut y1 = DVector::new_random(n);
            let mut y2 = y1.clone();

            y1.gemv(alpha, &a, &x, beta);
            y2.sygemv(alpha, &a.lower_triangle(), &x, beta);

            prop_assert!(relative_eq!(y1, y2, epsilon = 1.0e-10));

            y1.gemv(alpha, &a, &x, 0.0);
            y2.sygemv(alpha, &a.lower_triangle(), &x, 0.0);

            prop_assert!(relative_eq!(y1, y2, epsilon = 1.0e-10))
        }

        #[test]
        fn gemv_tr(n in PROPTEST_MATRIX_DIM, alpha in PROPTEST_F64, beta in PROPTEST_F64) {
            let a = DMatrix::<f64>::new_random(n, n);
            let x = DVector::new_random(n);
            let mut y1 = DVector::new_random(n);
            let mut y2 = y1.clone();

            y1.gemv(alpha, &a, &x, beta);
            y2.gemv_tr(alpha, &a.transpose(), &x, beta);

            prop_assert!(relative_eq!(y1, y2, epsilon = 1.0e-10));

            y1.gemv(alpha, &a, &x, 0.0);
            y2.gemv_tr(alpha, &a.transpose(), &x, 0.0);

            prop_assert!(relative_eq!(y1, y2, epsilon = 1.0e-10))
        }

        #[test]
        fn ger_symm(n in PROPTEST_MATRIX_DIM, alpha in PROPTEST_F64, beta in PROPTEST_F64) {
            let a = DMatrix::<f64>::new_random(n, n);
            let mut a1 = &a * a.transpose();
            let mut a2 = a1.lower_triangle();

            let x = DVector::new_random(n);
            let y = DVector::new_random(n);

            a1.ger(alpha, &x, &y, beta);
            a2.syger(alpha, &x, &y, beta);

            prop_assert!(relative_eq!(a1.lower_triangle(), a2));

            a1.ger(alpha, &x, &y, 0.0);
            a2.syger(alpha, &x, &y, 0.0);

            prop_assert!(relative_eq!(a1.lower_triangle(), a2))
        }

        #[test]
        fn quadform(n in PROPTEST_MATRIX_DIM, alpha in PROPTEST_F64, beta in PROPTEST_F64) {
            let rhs     = DMatrix::<f64>::new_random(6, n);
            let mid     = DMatrix::<f64>::new_random(6, 6);
            let mut res = DMatrix::new_random(n, n);

            let expected = &res * beta + rhs.transpose() * &mid * &rhs * alpha;

            res.quadform(alpha, &mid, &rhs, beta);

            prop_assert!(relative_eq!(res, expected, epsilon = 1.0e-7))
        }

        #[test]
        fn quadform_tr(n in PROPTEST_MATRIX_DIM, alpha in PROPTEST_F64, beta in PROPTEST_F64) {
            let lhs     = DMatrix::<f64>::new_random(6, n);
            let mid     = DMatrix::<f64>::new_random(n, n);
            let mut res = DMatrix::new_random(6, 6);

            let expected = &res * beta + &lhs * &mid * lhs.transpose() * alpha;

            res.quadform_tr(alpha, &lhs, &mid , beta);

            prop_assert!(relative_eq!(res, expected, epsilon = 1.0e-7))
        }

        // Regression test for #1616: axpy/axcpy on strided views must iterate over the
        // number of elements, not the length of the underlying slice.
        #[test]
        fn axpy_strided_views(
            n in 0usize..=8,
            (x_start, x_step) in (0usize..=3, 0usize..=3),
            (y_start, y_step) in (0usize..=3, 0usize..=3),
            a in PROPTEST_F64,
            b in PROPTEST_F64,
            zero_b in proptest::bool::ANY,
            c in PROPTEST_F64,
            x_vals in proptest::collection::vec(PROPTEST_F64, 64),
            y_vals in proptest::collection::vec(PROPTEST_F64, 64),
        ) {
            let span = |start: usize, step: usize| start + n * (step + 1) + 1;
            let x_data = DVector::from_vec(x_vals[..span(x_start, x_step)].to_vec());
            let y_data = DVector::from_vec(y_vals[..span(y_start, y_step)].to_vec());
            // b == 0 takes its own branch in axcpy_uninit (array_axc), which a random f64
            // would practically never hit, so force it half of the time.
            let b = if zero_b { 0.0 } else { b };

            let x = x_data.rows_with_step(x_start, n, x_step);
            let mut expected = y_data.clone();
            let mut expected_axpy = y_data.clone();
            for i in 0..n {
                let yi = y_start + i * (y_step + 1);
                let xi = x_start + i * (x_step + 1);
                expected[yi] = a * x_data[xi] * c + b * y_data[yi];
                expected_axpy[yi] = a * x_data[xi] + b * y_data[yi];
            }

            let mut y_axcpy = y_data.clone();
            {
                let mut y = y_axcpy.rows_with_step_mut(y_start, n, y_step);
                y.axcpy(a, &x, c, b);
            }
            let mut y_axpy = y_data;
            {
                let mut y = y_axpy.rows_with_step_mut(y_start, n, y_step);
                y.axpy(a, &x, b);
            }
            // also checks that the elements skipped by the strides are left untouched
            prop_assert!(y_axcpy == expected);
            prop_assert!(y_axpy == expected_axpy);
        }
    }
}
