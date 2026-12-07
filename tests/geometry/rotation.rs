use na::{
    Matrix3, Quaternion, RealField, Rotation3, UnitQuaternion, UnitVector3, Vector2, Vector3,
};
use std::f64::consts::PI;

#[test]
fn angle_2() {
    let a = Vector2::new(4.0, 0.0);
    let b = Vector2::new(9.0, 0.0);

    assert_eq!(a.angle(&b), 0.0);
}

#[test]
fn angle_3() {
    let a = Vector3::new(4.0, 0.0, 0.5);
    let b = Vector3::new(8.0, 0.0, 1.0);

    assert_eq!(a.angle(&b), 0.0);
}

#[test]
fn from_rotation_matrix() {
    // Test degenerate case when from_matrix gets stuck in Identity rotation
    let identity =
        Rotation3::from_matrix(&Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0));
    assert_relative_eq!(identity, &Rotation3::identity(), epsilon = 0.001);
    let rotated_z =
        Rotation3::from_matrix(&Matrix3::new(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0));
    assert_relative_eq!(
        rotated_z,
        &Rotation3::from_axis_angle(&UnitVector3::new_unchecked(Vector3::new(1.0, 0.0, 0.0)), PI),
        epsilon = 0.001
    );
    // Test that issue 627 is fixed
    let m_627 = Matrix3::<f64>::new(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0);
    assert_relative_ne!(identity, Rotation3::from_matrix(&m_627), epsilon = 0.01);
    assert_relative_eq!(
        Rotation3::from_matrix_unchecked(m_627.clone()),
        Rotation3::from_matrix(&m_627),
        epsilon = 0.001
    );
    // Test that issue 1078 is fixed
    let m_1078 = Matrix3::<f64>::new(0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0);
    assert_relative_ne!(identity, Rotation3::from_matrix(&m_1078), epsilon = 0.01);
    assert_relative_eq!(
        Rotation3::from_matrix_unchecked(m_1078.clone()),
        Rotation3::from_matrix(&m_1078),
        epsilon = 0.001
    );
    // Additional test cases for eps >= 1.0
    assert_relative_ne!(
        identity,
        Rotation3::from_matrix_eps(&m_627, 1.2, 0, Rotation3::identity()),
        epsilon = 0.6
    );
    assert_relative_eq!(
        Rotation3::from_matrix_unchecked(m_627.clone()),
        Rotation3::from_matrix_eps(&m_627, 1.2, 0, Rotation3::identity()),
        epsilon = 0.6
    );
    assert_relative_ne!(
        identity,
        Rotation3::from_matrix_eps(&m_1078, 1.0, 0, Rotation3::identity()),
        epsilon = 0.1
    );
    assert_relative_eq!(
        Rotation3::from_matrix_unchecked(m_1078.clone()),
        Rotation3::from_matrix_eps(&m_1078, 1.0, 0, Rotation3::identity()),
        epsilon = 0.1
    );
}

#[test]
fn quaternion_euler_angles_issue_494() {
    let quat = UnitQuaternion::from_quaternion(Quaternion::new(
        -0.10405792,
        -0.6993922f32,
        -0.10406871,
        0.69942284,
    ));
    let angs = quat.euler_angles();
    // This matrix has `r20 = -1.0000001` (so `asin` would give NaN) but `cos(pitch)` is about 4.6e-5,
    // well above the `f32` epsilon: the pitch is just under a quarter turn and the other two angles
    // are defined, so they are extracted instead of being reported as gimbal locked (roll 2.8461843,
    // yaw 0, max matrix-entry round-trip error 4.5e-5 on the base, 1.2e-7 now).
    assert!(angs.0.is_finite() && angs.2.is_finite());
    assert_relative_eq!(angs.1, f32::frac_pi_2(), epsilon = 1.0e-4);
    let err = euler_round_trip_error(&quat.to_rotation_matrix());
    assert!(err < 1.0e-6, "max matrix-entry error {err:e}");
}

#[test]
fn quaternion_euler_angles_issue_1624() {
    for pitch in [f64::frac_pi_2(), -f64::frac_pi_2(), 0.3] {
        for roll in [0.0, 0.4] {
            let mut quat = UnitQuaternion::from_euler_angles(roll, pitch, 1.0);
            quat.renormalize();
            let (roll, pitch, yaw) = quat.euler_angles();

            assert_relative_eq!(
                UnitQuaternion::from_euler_angles(roll, pitch, yaw).to_rotation_matrix(),
                quat.to_rotation_matrix(),
                epsilon = 1.0e-10
            );
        }
    }
}

/// Largest absolute matrix-entry difference between `rot` and the rotation rebuilt from its
/// extracted Euler angles.
fn euler_round_trip_error<T: RealField + Copy>(rot: &Rotation3<T>) -> T {
    let (roll, pitch, yaw) = rot.euler_angles();
    let rebuilt = Rotation3::from_euler_angles(roll, pitch, yaw);
    rot.matrix()
        .iter()
        .zip(rebuilt.matrix().iter())
        .map(|(a, b)| (*a - *b).abs())
        .fold(T::zero(), |max, err| if err > max { err } else { max })
}

#[test]
fn rotation_euler_angles_near_quarter_pitch_f32() {
    // `cos(pitch)` is about 3e-4 here: far from gimbal lock for `f32`, but below
    // `sqrt(f32::EPSILON)`. Measured max matrix-entry round-trip error: 4.17e-5 on the base, 2.76e-4
    // when `cos(pitch) < sqrt(epsilon)` counts as gimbal lock, 0 with the `atan2`/`hypot`
    // extraction. The 1e-6 bound is 4x the `f32` sweep maximum below (2.4e-7) and 40x under the base.
    let rot = Rotation3::from_euler_angles(0.4_f32, f32::frac_pi_2() - 3.0e-4, 1.0);
    let err = euler_round_trip_error(&rot);
    assert!(err < 1.0e-6, "max matrix-entry error {err:e}");
}

// Rotations near and away from gimbal lock, built from normalized quaternions, with both signs of
// the pitch.
fn euler_sweep_error<T: RealField + Copy>(offsets: &[f64]) -> T {
    let angle = |x: f64| na::convert::<f64, T>(x);
    let mut pitches = vec![0.0, 0.3, -0.3];
    for offset in offsets {
        pitches.push(f64::frac_pi_2() - offset);
        pitches.push(-f64::frac_pi_2() + offset);
    }

    let mut max = T::zero();
    for roll in [-2.5, -1.0, 0.0, 0.4, 1.3, 3.0] {
        for &pitch in &pitches {
            for yaw in [-3.0, -0.7, 0.0, 1.0, 2.9] {
                let mut quat =
                    UnitQuaternion::from_euler_angles(angle(roll), angle(pitch), angle(yaw));
                quat.renormalize();
                let err = euler_round_trip_error(&quat.to_rotation_matrix());
                if err > max {
                    max = err;
                }
            }
        }
    }
    max
}

#[test]
fn rotation_euler_angles_sweep_near_gimbal_lock() {
    // Offsets of the pitch from a quarter turn, from far away down to cos(pitch) of about 1e-5
    // (`f32`) and 1e-9 (`f64`).
    // Measured max error on this sweep: 2.4e-7 (`f32`, 1.46e-3 on the base) and 4.4e-16 (`f64`).
    // The bounds are about 4x and 20x above these, and 40x below the 4.17e-5 the base gives at a
    // single near-singular `f32` point.
    let err32 = euler_sweep_error::<f32>(&[0.5, 1.0e-1, 1.0e-2, 1.0e-3, 3.0e-4, 1.0e-4, 1.0e-5]);
    assert!(err32 < 1.0e-6, "f32 max matrix-entry error {err32:e}");

    let err64 = euler_sweep_error::<f64>(&[0.5, 1.0e-2, 1.0e-4, 3.0e-4, 1.0e-6, 1.0e-8, 1.0e-9]);
    assert!(err64 < 1.0e-14, "f64 max matrix-entry error {err64:e}");
}

#[cfg(feature = "proptest-support")]
mod proptest_tests {
    use approx::AbsDiffEq;
    use na::{self, Rotation2, Rotation3, Unit};
    use na::{UnitComplex, UnitQuaternion};
    use simba::scalar::RealField;
    use std::f64;

    use crate::proptest::*;
    use proptest::{prop_assert, prop_assert_eq, proptest};

    proptest! {
        /*
         *
         * Euler angles.
         *
         */
        #[test]
        fn from_euler_angles(r in PROPTEST_F64, p in PROPTEST_F64, y in PROPTEST_F64) {
            let roll  = Rotation3::from_euler_angles(r, 0.0, 0.0);
            let pitch = Rotation3::from_euler_angles(0.0, p, 0.0);
            let yaw   = Rotation3::from_euler_angles(0.0, 0.0, y);

            let rpy = Rotation3::from_euler_angles(r, p, y);

            prop_assert_eq!(roll[(0, 0)], 1.0); // rotation wrt. x axis.
            prop_assert_eq!(pitch[(1, 1)], 1.0); // rotation wrt. y axis.
            prop_assert_eq!(yaw[(2, 2)], 1.0); // rotation wrt. z axis.
            prop_assert_eq!(yaw * pitch * roll, rpy);
        }

        #[test]
        fn euler_angles(r in PROPTEST_F64, p in PROPTEST_F64, y in PROPTEST_F64) {
            let rpy = Rotation3::from_euler_angles(r, p, y);
            let (roll, pitch, yaw) = rpy.euler_angles();
            prop_assert!(relative_eq!(Rotation3::from_euler_angles(roll, pitch, yaw), rpy, epsilon = 1.0e-7));
        }

        #[test]
        fn euler_angles_gimble_lock(r in PROPTEST_F64, y in PROPTEST_F64) {
            let pos = Rotation3::from_euler_angles(r,  f64::frac_pi_2(), y);
            let neg = Rotation3::from_euler_angles(r, -f64::frac_pi_2(), y);
            let (pos_r, pos_p, pos_y) = pos.euler_angles();
            let (neg_r, neg_p, neg_y) = neg.euler_angles();
            prop_assert!(relative_eq!(Rotation3::from_euler_angles(pos_r, pos_p, pos_y), pos, epsilon = 1.0e-7));
            prop_assert!(relative_eq!(Rotation3::from_euler_angles(neg_r, neg_p, neg_y), neg, epsilon = 1.0e-7));
        }

        /*
         *
         * Inversion is transposition.
         *
         */
        #[test]
        fn rotation_inv_3(a in rotation3()) {
            let ta = a.transpose();
            let ia = a.inverse();

            prop_assert_eq!(ta, ia);
            prop_assert!(relative_eq!(&ta * &a,  Rotation3::identity(), epsilon = 1.0e-7));
            prop_assert!(relative_eq!(&ia *  a,  Rotation3::identity(), epsilon = 1.0e-7));
            prop_assert!(relative_eq!(  a * &ta, Rotation3::identity(), epsilon = 1.0e-7));
            prop_assert!(relative_eq!(  a *  ia, Rotation3::identity(), epsilon = 1.0e-7));
        }

        #[test]
        fn rotation_inv_2(a in rotation2()) {
            let ta = a.transpose();
            let ia = a.inverse();

            prop_assert_eq!(ta, ia);
            prop_assert!(relative_eq!(&ta * &a,  Rotation2::identity(), epsilon = 1.0e-7));
            prop_assert!(relative_eq!(&ia *  a,  Rotation2::identity(), epsilon = 1.0e-7));
            prop_assert!(relative_eq!(  a * &ta, Rotation2::identity(), epsilon = 1.0e-7));
            prop_assert!(relative_eq!(  a *  ia, Rotation2::identity(), epsilon = 1.0e-7));
        }

        /*
         *
         * Angle between vectors.
         *
         */
        #[test]
        fn angle_is_commutative_2(a in vector2(), b in vector2()) {
            prop_assert_eq!(a.angle(&b), b.angle(&a))
        }

        #[test]
        fn angle_is_commutative_3(a in vector3(), b in vector3()) {
            prop_assert_eq!(a.angle(&b), b.angle(&a))
        }

        /*
         *
         * Rotation matrix between vectors.
         *
         */
        #[test]
        fn rotation_between_is_anticommutative_2(a in vector2(), b in vector2()) {
            let rab = Rotation2::rotation_between(&a, &b);
            let rba = Rotation2::rotation_between(&b, &a);

            prop_assert!(relative_eq!(rab * rba, Rotation2::identity()));
        }

        #[test]
        fn rotation_between_is_anticommutative_3(a in vector3(), b in vector3()) {
            let rots = (Rotation3::rotation_between(&a, &b), Rotation3::rotation_between(&b, &a));
            if let (Some(rab), Some(rba)) = rots {
                prop_assert!(relative_eq!(rab * rba, Rotation3::identity(), epsilon = 1.0e-7));
            }
        }

        #[test]
        fn rotation_between_is_identity(v2 in vector2(), v3 in vector3()) {
            let vv2 = 3.42 * v2;
            let vv3 = 4.23 * v3;

            prop_assert!(relative_eq!(v2.angle(&vv2), 0.0, epsilon = 1.0e-7));
            prop_assert!(relative_eq!(v3.angle(&vv3), 0.0, epsilon = 1.0e-7));
            prop_assert!(relative_eq!(Rotation2::rotation_between(&v2, &vv2), Rotation2::identity(), epsilon = 1.0e-7));
            prop_assert!(relative_eq!(Rotation3::rotation_between(&v3, &vv3).unwrap(), Rotation3::identity(), epsilon = 1.0e-7));
        }

        #[test]
        fn rotation_between_2(a in vector2(), b in vector2()) {
            if !relative_eq!(a.angle(&b), 0.0, epsilon = 1.0e-7) {
                let r = Rotation2::rotation_between(&a, &b);
                prop_assert!(relative_eq!((r * a).angle(&b), 0.0, epsilon = 1.0e-7))
            }
        }

        #[test]
        fn rotation_between_3(a in vector3(), b in vector3()) {
            if !relative_eq!(a.angle(&b), 0.0, epsilon = 1.0e-7) {
                let r = Rotation3::rotation_between(&a, &b).unwrap();
                prop_assert!(relative_eq!((r * a).angle(&b), 0.0, epsilon = 1.0e-7))
            }
        }


        /*
         *
         * Rotation construction.
         *
         */
        #[test]
        fn new_rotation_2(angle in PROPTEST_F64) {
            let r = Rotation2::new(angle);

            let angle = na::wrap(angle, -f64::pi(), f64::pi());
            prop_assert!(relative_eq!(r.angle(), angle, epsilon = 1.0e-7))
        }

        #[test]
        fn new_rotation_3(axisangle in vector3()) {
            let r = Rotation3::new(axisangle);

            if let Some((axis, angle)) = Unit::try_new_and_get(axisangle, 0.0) {
                let angle = na::wrap(angle, -f64::pi(), f64::pi());
                prop_assert!((relative_eq!(r.angle(), angle, epsilon = 1.0e-7) &&
                 relative_eq!(r.axis().unwrap(), axis, epsilon = 1.0e-7)) ||
                (relative_eq!(r.angle(), -angle, epsilon = 1.0e-7) &&
                 relative_eq!(r.axis().unwrap(), -axis, epsilon = 1.0e-7)))
            }
            else {
                prop_assert_eq!(r, Rotation3::identity())
            }
        }

        /*
         *
         * Rotation pow.
         *
         */
        #[test]
        fn powf_rotation_2(angle in PROPTEST_F64, pow in PROPTEST_F64) {
            let r = Rotation2::new(angle).powf(pow);

            let angle  = na::wrap(angle, -f64::pi(), f64::pi());
            let pangle = na::wrap(angle * pow, -f64::pi(), f64::pi());
            prop_assert!(relative_eq!(r.angle(), pangle, epsilon = 1.0e-7));
        }

        #[test]
        fn powf_rotation_3(axisangle in vector3(), pow in PROPTEST_F64) {
            let r = Rotation3::new(axisangle).powf(pow);

            if let Some((axis, angle)) = Unit::try_new_and_get(axisangle, 0.0) {
                let angle = na::wrap(angle, -f64::pi(), f64::pi());
                let pangle = na::wrap(angle * pow, -f64::pi(), f64::pi());

                prop_assert!((relative_eq!(r.angle(), pangle, epsilon = 1.0e-7) &&
                 relative_eq!(r.axis().unwrap(), axis, epsilon = 1.0e-7)) ||
                (relative_eq!(r.angle(), -pangle, epsilon = 1.0e-7) &&
                 relative_eq!(r.axis().unwrap(), -axis, epsilon = 1.0e-7)));
            }
            else {
                prop_assert_eq!(r, Rotation3::identity())
            }
        }

        //
        //In general, `slerp(a,b,t)` should equal `(b/a)^t * a` even though in practice,
        //we may not use that formula directly for complex numbers or quaternions
        //

        #[test]
        fn slerp_powf_agree_2(a in unit_complex(), b in unit_complex(), t in PROPTEST_F64) {
            let z1 = a.slerp(&b, t);
            let z2 = (b/a).powf(t) * a;
            prop_assert!(relative_eq!(z1,z2,epsilon=1e-10));
        }

        #[test]
        fn slerp_powf_agree_3(a in unit_quaternion(), b in unit_quaternion(), t in PROPTEST_F64) {
            if let Some(z1) = a.try_slerp(&b, t, f64::default_epsilon()) {
                let z2 = (b/a).powf(t) * a;
                prop_assert!(relative_eq!(z1,z2,epsilon=1e-10));
            }
        }

        //
        //when not antipodal, slerp should always take the shortest path between two orientations
        //

        #[test]
        fn slerp_takes_shortest_path_2(
            z in unit_complex(), dtheta in -f64::pi()..f64::pi(), t in 0.0..1.0f64
        ) {

            //ambiguous when at ends of angle range, so we don't really care here
            if dtheta.abs() != f64::pi() {

                //make two complex numbers separated by an angle between -pi and pi
                let (z1, z2) = (z, z * UnitComplex::new(dtheta));
                let z3 = z1.slerp(&z2, t);

                //since the angle is no larger than a half-turn, and t is between 0 and 1,
                //the shortest path just corresponds to adding the scaled angle
                let a1 = z3.angle();
                let a2 = na::wrap(z1.angle() + dtheta*t, -f64::pi(), f64::pi());

                prop_assert!(relative_eq!(a1, a2, epsilon=1e-10));
            }

        }

        #[test]
        fn slerp_takes_shortest_path_3(
            q in unit_quaternion(), dtheta in -f64::pi()..f64::pi(), t in 0.0..1.0f64
        ) {

            //ambiguous when at ends of angle range, so we don't really care here
            if let Some(axis) = q.axis() {

                //make two quaternions separated by an angle between -pi and pi
                let (q1, q2) = (q, q * UnitQuaternion::from_axis_angle(&axis, dtheta));
                let q3 = q1.slerp(&q2, t);

                //since the angle is no larger than a half-turn, and t is between 0 and 1,
                //the shortest path just corresponds to adding the scaled angle
                let q4 = q1 * UnitQuaternion::from_axis_angle(&axis, dtheta*t);
                prop_assert!(relative_eq!(q3, q4, epsilon=1e-10));

            }

        }


    }
}
