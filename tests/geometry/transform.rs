use na::{
    Affine2, Affine3, Isometry3, Matrix2x3, Matrix3, Matrix3x4, Matrix4, Point3, Projective2,
    Projective3, Transform2, Transform3, Vector3,
};

#[test]
fn try_from_matrix_checks_the_category() {
    let affine = Matrix3::new(2.0, 1.0, 5.0, 0.0, 3.0, 6.0, 0.0, 0.0, 1.0);
    let projective = Matrix3::new(2.0, 1.0, 5.0, 0.0, 3.0, 6.0, 1.0, 0.0, 1.0);
    let singular = Matrix3::new(1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 1.0);

    assert_eq!(
        Affine2::try_from_matrix(affine).unwrap().into_inner(),
        affine
    );
    assert!(Affine2::try_from_matrix(projective).is_none());
    assert!(Affine2::try_from_matrix(singular).is_none());

    assert!(Projective2::try_from_matrix(affine).is_some());
    assert!(Projective2::try_from_matrix(projective).is_some());
    assert!(Projective2::try_from_matrix(singular).is_none());

    assert!(Transform2::try_from_matrix(singular).is_some());
    assert!(Transform2::try_from_matrix(Matrix3::<f64>::zeros()).is_some());
}

#[test]
fn try_from_matrix_rejects_affine_with_wrong_bottom_right() {
    // invertible, bottom row is 0 0 0 2
    let m = Matrix4::identity() * 2.0;
    assert!(Affine3::try_from_matrix(m).is_none());
    assert!(Projective3::try_from_matrix(m).is_some());
    assert!(Transform3::try_from_matrix(m).is_some());
}

#[test]
fn try_from_affine_matrix_appends_bottom_row() {
    let m = Matrix3x4::new(
        1.0, 2.0, 0.0, 4.0, //
        0.0, 1.0, 0.0, 5.0, //
        0.0, 0.0, 2.0, 6.0,
    );
    let aff = Affine3::try_from_affine_matrix(m).unwrap();
    assert_eq!(
        aff.into_inner(),
        Matrix4::new(
            1.0, 2.0, 0.0, 4.0, //
            0.0, 1.0, 0.0, 5.0, //
            0.0, 0.0, 2.0, 6.0, //
            0.0, 0.0, 0.0, 1.0,
        )
    );
    assert_eq!(aff * Point3::origin(), Point3::new(4.0, 5.0, 6.0));
}

#[test]
fn try_from_affine_matrix_rejects_singular_linear_part() {
    // translation is non-zero but the 2x2 linear part has rank 1
    let m = Matrix2x3::new(1.0, 2.0, 7.0, 2.0, 4.0, 8.0);
    assert!(Affine2::try_from_affine_matrix(m).is_none());
    assert!(Affine2::<f32>::try_from_affine_matrix(Matrix2x3::zeros()).is_none());
}

#[test]
fn try_from_affine_matrix_matches_convert() {
    let iso = Isometry3::new(Vector3::new(1.0, 2.0, 3.0), Vector3::new(0.1, 0.2, 0.3));
    let h = iso.to_homogeneous();
    let top = h.fixed_rows::<3>(0).into_owned();
    let expected: Affine3<f64> = na::convert(iso);
    assert_eq!(Affine3::try_from_affine_matrix(top).unwrap(), expected);
}
