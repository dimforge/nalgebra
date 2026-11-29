use num::One;

use simba::scalar::RealField;

use crate::base::allocator::Allocator;
use crate::base::dimension::{DimName, DimNameAdd, DimNameSum, U1};
use crate::base::{Const, DefaultAllocator, OMatrix};

use crate::geometry::{TAffine, TCategory, Transform};

impl<T: RealField, C: TCategory, const D: usize> Default for Transform<T, C, D>
where
    Const<D>: DimNameAdd<U1>,
    DefaultAllocator: Allocator<DimNameSum<Const<D>, U1>, DimNameSum<Const<D>, U1>>,
{
    fn default() -> Self {
        Self::identity()
    }
}

impl<T: RealField, C: TCategory, const D: usize> Transform<T, C, D>
where
    Const<D>: DimNameAdd<U1>,
    DefaultAllocator: Allocator<DimNameSum<Const<D>, U1>, DimNameSum<Const<D>, U1>>,
{
    /// Creates a new identity transform.
    ///
    /// # Example
    ///
    /// ```
    /// # use nalgebra::{Transform2, Projective2, Affine2, Transform3, Projective3, Affine3, Point2, Point3};
    ///
    /// let pt = Point2::new(1.0, 2.0);
    /// let t = Projective2::identity();
    /// assert_eq!(t * pt, pt);
    ///
    /// let aff = Affine2::identity();
    /// assert_eq!(aff * pt, pt);
    ///
    /// let aff = Transform2::identity();
    /// assert_eq!(aff * pt, pt);
    ///
    /// // Also works in 3D.
    /// let pt = Point3::new(1.0, 2.0, 3.0);
    /// let t = Projective3::identity();
    /// assert_eq!(t * pt, pt);
    ///
    /// let aff = Affine3::identity();
    /// assert_eq!(aff * pt, pt);
    ///
    /// let aff = Transform3::identity();
    /// assert_eq!(aff * pt, pt);
    /// ```
    #[inline]
    pub fn identity() -> Self {
        Self::from_matrix_unchecked(OMatrix::<
            _,
            DimNameSum<Const<D>, U1>,
            DimNameSum<Const<D>, U1>,
        >::identity())
    }
}

impl<T: RealField, C: TCategory, const D: usize> Transform<T, C, D>
where
    Const<D>: DimNameAdd<U1>,
    DefaultAllocator: Allocator<DimNameSum<Const<D>, U1>, DimNameSum<Const<D>, U1>>,
    T::Epsilon: Clone,
{
    /// Creates a new transformation from the given homogeneous matrix, or returns `None` if the
    /// matrix isn't a valid element of the transformation category `C`.
    ///
    /// This is the checked version of [`Transform::from_matrix_unchecked`]:
    /// * [`Transform2`](crate::Transform2)/[`Transform3`](crate::Transform3) accept any matrix.
    /// * [`Projective2`](crate::Projective2)/[`Projective3`](crate::Projective3) require it to be invertible.
    /// * [`Affine2`](crate::Affine2)/[`Affine3`](crate::Affine3) require it to be invertible,
    ///   with a bottom row of `0 .. 0 1`.
    ///
    /// # Example
    ///
    /// ```
    /// # use nalgebra::{Affine2, Matrix3, Projective2};
    /// let m = Matrix3::new(2.0, 0.0, 1.0,
    ///                      0.0, 3.0, 2.0,
    ///                      0.0, 0.0, 1.0);
    /// assert!(Affine2::try_from_matrix(m).is_some());
    ///
    /// // Invertible, but not affine: the bottom row isn't `0 0 1`.
    /// let m = Matrix3::new(2.0, 0.0, 1.0,
    ///                      0.0, 3.0, 2.0,
    ///                      1.0, 0.0, 1.0);
    /// assert!(Affine2::try_from_matrix(m).is_none());
    /// assert!(Projective2::try_from_matrix(m).is_some());
    ///
    /// // Not invertible.
    /// let m = Matrix3::new(1.0, 2.0, 0.0,
    ///                      2.0, 4.0, 0.0,
    ///                      0.0, 0.0, 1.0);
    /// assert!(Projective2::try_from_matrix(m).is_none());
    /// ```
    #[inline]
    pub fn try_from_matrix(
        matrix: OMatrix<T, DimNameSum<Const<D>, U1>, DimNameSum<Const<D>, U1>>,
    ) -> Option<Self> {
        if C::check_homogeneous_invariants(&matrix) {
            Some(Self::from_matrix_unchecked(matrix))
        } else {
            None
        }
    }
}

impl<T: RealField, const D: usize> Transform<T, TAffine, D>
where
    Const<D>: DimNameAdd<U1>,
    DefaultAllocator: Allocator<DimNameSum<Const<D>, U1>, DimNameSum<Const<D>, U1>>
        + Allocator<Const<D>, DimNameSum<Const<D>, U1>>,
    T::Epsilon: Clone,
{
    /// Creates a new affine transformation from the top `D` rows of its homogeneous matrix,
    /// i.e. the `D × (D + 1)` matrix `[A | t]` where `A` is the linear part and `t` the
    /// translation. The bottom row `0 .. 0 1` is added automatically.
    ///
    /// Returns `None` if `A` is not invertible.
    ///
    /// # Example
    ///
    /// ```
    /// # use nalgebra::{Affine2, Affine3, Matrix2x3, Matrix3, Matrix3x4, Point2, Point3};
    /// let m = Matrix2x3::new(2.0, 0.0, 1.0,
    ///                        0.0, 3.0, 2.0);
    /// let aff = Affine2::try_from_affine_matrix(m).unwrap();
    /// assert_eq!(aff.matrix(), &Matrix3::new(2.0, 0.0, 1.0,
    ///                                        0.0, 3.0, 2.0,
    ///                                        0.0, 0.0, 1.0));
    /// assert_eq!(aff * Point2::new(1.0, 1.0), Point2::new(3.0, 5.0));
    ///
    /// // Also works in 3D.
    /// let m = Matrix3x4::new(1.0, 0.0, 0.0, 1.0,
    ///                        0.0, 2.0, 0.0, 2.0,
    ///                        0.0, 0.0, 3.0, 3.0);
    /// let aff = Affine3::try_from_affine_matrix(m).unwrap();
    /// assert_eq!(aff * Point3::new(1.0, 1.0, 1.0), Point3::new(2.0, 4.0, 6.0));
    ///
    /// // The linear part isn't invertible.
    /// let m = Matrix2x3::new(1.0, 2.0, 5.0,
    ///                        2.0, 4.0, 6.0);
    /// assert!(Affine2::try_from_affine_matrix(m).is_none());
    /// ```
    #[inline]
    pub fn try_from_affine_matrix(
        matrix: OMatrix<T, Const<D>, DimNameSum<Const<D>, U1>>,
    ) -> Option<Self> {
        let mut homogeneous =
            OMatrix::<T, DimNameSum<Const<D>, U1>, DimNameSum<Const<D>, U1>>::identity();
        homogeneous
            .generic_view_mut((0, 0), (Const::<D>, DimNameSum::<Const<D>, U1>::name()))
            .copy_from(&matrix);
        Self::try_from_matrix(homogeneous)
    }
}

impl<T: RealField, C: TCategory, const D: usize> One for Transform<T, C, D>
where
    Const<D>: DimNameAdd<U1>,
    DefaultAllocator: Allocator<DimNameSum<Const<D>, U1>, DimNameSum<Const<D>, U1>>,
{
    /// Creates a new identity transform.
    #[inline]
    fn one() -> Self {
        Self::identity()
    }
}
