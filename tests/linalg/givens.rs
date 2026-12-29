use na::linalg::givens::GivensRotation;
use na::{Complex, Vector2};

// The squares of these components underflow or overflow, but their norm is representable.
#[test]
fn givens_rotation_of_tiny_and_huge_vectors() {
    for scale in [1.0e-30f32, 1.0e-22, 1.0, 1.0e30] {
        for (x, y) in [(3.0, 4.0), (-3.0, 4.0), (3.0, -4.0), (0.0, 5.0)] {
            let v = Vector2::new(x, y) * scale;

            let (rot, norm) = GivensRotation::cancel_y(&v).unwrap();
            let mut rotated = v;
            rot.rotate(&mut rotated);
            assert_relative_eq!(rot.c().hypot(rot.s()), 1.0, epsilon = 1.0e-6);
            assert_relative_eq!(norm.abs() / scale, 5.0, epsilon = 1.0e-5);
            assert_relative_eq!(
                rotated / scale,
                Vector2::new(norm / scale, 0.0),
                epsilon = 1.0e-5
            );

            let v = v.yx();
            let (rot, norm) = GivensRotation::cancel_x(&v).unwrap();
            let mut rotated = v;
            rot.rotate(&mut rotated);
            assert_relative_eq!(rot.c().hypot(rot.s()), 1.0, epsilon = 1.0e-6);
            assert_relative_eq!(
                rotated / scale,
                Vector2::new(0.0, norm / scale),
                epsilon = 1.0e-5
            );

            let (rot, norm) = GivensRotation::new(v.y, v.x);
            assert_relative_eq!(rot.c().hypot(rot.s()), 1.0, epsilon = 1.0e-6);
            assert_relative_eq!(norm.abs() / scale, 5.0, epsilon = 1.0e-5);
        }
    }
}

#[test]
fn givens_rotation_of_tiny_complex_vector() {
    let v = Vector2::new(
        Complex::new(1.0e-30f32, 2.0e-30),
        Complex::new(-2.0e-30, 4.0e-30),
    );
    let (rot, norm) = GivensRotation::cancel_y(&v).unwrap();
    assert_relative_eq!(rot.c().hypot(rot.s().norm()), 1.0, epsilon = 1.0e-6);
    assert_relative_eq!(norm.norm() / 1.0e-30, 5.0, epsilon = 1.0e-5);
}
