#[cfg(feature = "std")]
use core::any::TypeId;
#[cfg(feature = "serde-serialize-no-std")]
use serde::{Deserialize, Serialize};

use num::{One, Zero};
use simba::scalar::ComplexField;
use simba::simd::SimdComplexField;

use crate::allocator::Allocator;
use crate::base::{Const, DefaultAllocator, Matrix, OMatrix, Vector};
use crate::constraint::{SameNumberOfRows, ShapeConstraint};
use crate::dimension::{Dim, DimAdd, DimDiff, DimSub, DimSum, U1};
use crate::storage::{Storage, StorageMut};

/// The Cholesky decomposition of a symmetric-definite-positive matrix.
#[cfg_attr(feature = "serde-serialize-no-std", derive(Serialize, Deserialize))]
#[cfg_attr(
    feature = "serde-serialize-no-std",
    serde(bound(serialize = "DefaultAllocator: Allocator<D>,
         OMatrix<T, D, D>: Serialize"))
)]
#[cfg_attr(
    feature = "serde-serialize-no-std",
    serde(bound(deserialize = "DefaultAllocator: Allocator<D>,
         OMatrix<T, D, D>: Deserialize<'de>"))
)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[derive(Clone, Debug)]
pub struct Cholesky<T: SimdComplexField, D: Dim>
where
    DefaultAllocator: Allocator<D, D>,
{
    chol: OMatrix<T, D, D>,
}

impl<T: SimdComplexField, D: Dim> Copy for Cholesky<T, D>
where
    DefaultAllocator: Allocator<D, D>,
    OMatrix<T, D, D>: Copy,
{
}

impl<T: SimdComplexField, D: Dim> Cholesky<T, D>
where
    DefaultAllocator: Allocator<D, D>,
{
    /// Computes the Cholesky decomposition of `matrix` without checking that the matrix is definite-positive.
    ///
    /// If the input matrix is not definite-positive, the decomposition may contain trash values (Inf, NaN, etc.)
    pub fn new_unchecked(mut matrix: OMatrix<T, D, D>) -> Self {
        assert!(matrix.is_square(), "The input matrix must be square.");

        let n = matrix.nrows();

        #[cfg(feature = "std")]
        if n >= CHOLESKY_BLOCK_THRESHOLD {
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                // SAFETY: `T` is `f64` and `OMatrix` storage is contiguous column-major of length `n * n`.
                let data = unsafe {
                    core::slice::from_raw_parts_mut(matrix.as_mut_ptr() as *mut f64, n * n)
                };
                let _ = cholesky_blocked_real(data, n, None, false);
                return Cholesky { chol: matrix };
            } else if TypeId::of::<T>() == TypeId::of::<f32>() {
                // SAFETY: `T` is `f32` and `OMatrix` storage is contiguous column-major of length `n * n`.
                let data = unsafe {
                    core::slice::from_raw_parts_mut(matrix.as_mut_ptr() as *mut f32, n * n)
                };
                let _ = cholesky_blocked_real(data, n, None, false);
                return Cholesky { chol: matrix };
            }
        }

        for j in 0..n {
            for k in 0..j {
                let factor = unsafe { -matrix.get_unchecked((j, k)).clone() };

                let (mut col_j, col_k) = matrix.columns_range_pair_mut(j, k);
                let mut col_j = col_j.rows_range_mut(j..);
                let col_k = col_k.rows_range(j..);
                col_j.axpy(factor.simd_conjugate(), &col_k, T::one());
            }

            let diag = unsafe { matrix.get_unchecked((j, j)).clone() };
            let denom = diag.simd_sqrt();

            unsafe {
                *matrix.get_unchecked_mut((j, j)) = denom.clone();
            }

            let mut col = matrix.view_range_mut(j + 1.., j);
            col /= denom;
        }

        Cholesky { chol: matrix }
    }

    /// Uses the given matrix as-is without any checks or modifications as the
    /// Cholesky decomposition.
    ///
    /// It is up to the user to ensure all invariants hold.
    pub const fn pack_dirty(matrix: OMatrix<T, D, D>) -> Self {
        Cholesky { chol: matrix }
    }

    /// Retrieves the lower-triangular factor of the Cholesky decomposition with its strictly
    /// upper-triangular part filled with zeros.
    pub fn unpack(mut self) -> OMatrix<T, D, D> {
        self.chol.fill_upper_triangle(T::zero(), 1);
        self.chol
    }

    /// Retrieves the lower-triangular factor of the Cholesky decomposition, without zeroing-out
    /// its strict upper-triangular part.
    ///
    /// The values of the strict upper-triangular part are garbage and should be ignored by further
    /// computations.
    pub fn unpack_dirty(self) -> OMatrix<T, D, D> {
        self.chol
    }

    /// Retrieves the lower-triangular factor of the Cholesky decomposition with its strictly
    /// uppen-triangular part filled with zeros.
    #[must_use]
    pub fn l(&self) -> OMatrix<T, D, D> {
        self.chol.lower_triangle()
    }

    /// Retrieves the lower-triangular factor of the Cholesky decomposition, without zeroing-out
    /// its strict upper-triangular part.
    ///
    /// This is an allocation-less version of `self.l()`. The values of the strict upper-triangular
    /// part are garbage and should be ignored by further computations.
    #[must_use]
    pub const fn l_dirty(&self) -> &OMatrix<T, D, D> {
        &self.chol
    }

    /// Solves the system `self * x = b` where `self` is the decomposed matrix and `x` the unknown.
    ///
    /// The result is stored on `b`.
    pub fn solve_mut<R2: Dim, C2: Dim, S2>(&self, b: &mut Matrix<T, R2, C2, S2>)
    where
        S2: StorageMut<T, R2, C2>,
        ShapeConstraint: SameNumberOfRows<R2, D>,
    {
        self.chol.solve_lower_triangular_unchecked_mut(b);
        self.chol.ad_solve_lower_triangular_unchecked_mut(b);
    }

    /// Returns the solution of the system `self * x = b` where `self` is the decomposed matrix and
    /// `x` the unknown.
    #[must_use = "Did you mean to use solve_mut()?"]
    pub fn solve<R2: Dim, C2: Dim, S2>(&self, b: &Matrix<T, R2, C2, S2>) -> OMatrix<T, R2, C2>
    where
        S2: Storage<T, R2, C2>,
        DefaultAllocator: Allocator<R2, C2>,
        ShapeConstraint: SameNumberOfRows<R2, D>,
    {
        let mut res = b.clone_owned();
        self.solve_mut(&mut res);
        res
    }

    /// Computes the inverse of the decomposed matrix.
    #[must_use]
    pub fn inverse(&self) -> OMatrix<T, D, D> {
        let shape = self.chol.shape_generic();
        let mut res = OMatrix::identity_generic(shape.0, shape.1);

        self.solve_mut(&mut res);
        res
    }

    /// Computes the determinant of the decomposed matrix.
    #[must_use]
    pub fn determinant(&self) -> T::SimdRealField {
        let dim = self.chol.nrows();
        let mut prod_diag = T::one();
        for i in 0..dim {
            prod_diag *= unsafe { self.chol.get_unchecked((i, i)).clone() };
        }
        prod_diag.simd_modulus_squared()
    }

    /// Computes the natural logarithm of determinant of the decomposed matrix.
    ///
    /// This method is more robust than `.determinant()` to very small or very
    /// large determinants since it returns the natural logarithm of the
    /// determinant rather than the determinant itself.
    #[must_use]
    pub fn ln_determinant(&self) -> T::SimdRealField {
        let dim = self.chol.nrows();
        let mut sum_diag = T::SimdRealField::zero();
        for i in 0..dim {
            sum_diag += unsafe {
                self.chol
                    .get_unchecked((i, i))
                    .clone()
                    .simd_modulus_squared()
                    .simd_ln()
            };
        }
        sum_diag
    }
}

impl<T: ComplexField, D: Dim> Cholesky<T, D>
where
    DefaultAllocator: Allocator<D, D>,
{
    /// Attempts to compute the Cholesky decomposition of `matrix`.
    ///
    /// Returns `None` if the input matrix is not definite-positive. The input matrix is assumed
    /// to be symmetric and only the lower-triangular part is read.
    pub fn new(matrix: OMatrix<T, D, D>) -> Option<Self> {
        Self::new_internal(matrix, None)
    }

    /// Attempts to approximate the Cholesky decomposition of `matrix` by
    /// replacing non-positive values on the diagonals during the decomposition
    /// with the given `substitute`.
    ///
    /// [`try_sqrt`](ComplexField::try_sqrt) will be applied to the `substitute`
    /// when it has to be used.
    ///
    /// If your input matrix results only in positive values on the diagonals
    /// during the decomposition, `substitute` is unused and the result is just
    /// the same as if you used [`new`](Cholesky::new).
    ///
    /// This method allows to compensate for matrices with very small or even
    /// negative values due to numerical errors but necessarily results in only
    /// an approximation: it is basically a hack. If you don't specifically need
    /// Cholesky, it may be better to consider alternatives like the
    /// [`LU`](crate::linalg::LU) decomposition/factorization.
    pub fn new_with_substitute(matrix: OMatrix<T, D, D>, substitute: T) -> Option<Self> {
        Self::new_internal(matrix, Some(substitute))
    }

    /// Common implementation for `new` and `new_with_substitute`.
    fn new_internal(mut matrix: OMatrix<T, D, D>, substitute: Option<T>) -> Option<Self> {
        assert!(matrix.is_square(), "The input matrix must be square.");

        let n = matrix.nrows();

        #[cfg(feature = "std")]
        if n >= CHOLESKY_BLOCK_THRESHOLD {
            if TypeId::of::<T>() == TypeId::of::<f64>() {
                // SAFETY: `T` is `f64` and `OMatrix` storage is contiguous column-major of length `n * n`.
                let sub = substitute.map(|s| unsafe { core::mem::transmute_copy::<T, f64>(&s) });
                let data = unsafe {
                    core::slice::from_raw_parts_mut(matrix.as_mut_ptr() as *mut f64, n * n)
                };
                return if cholesky_blocked_real(data, n, sub, true) {
                    Some(Cholesky { chol: matrix })
                } else {
                    None
                };
            } else if TypeId::of::<T>() == TypeId::of::<f32>() {
                // SAFETY: `T` is `f32` and `OMatrix` storage is contiguous column-major of length `n * n`.
                let sub = substitute.map(|s| unsafe { core::mem::transmute_copy::<T, f32>(&s) });
                let data = unsafe {
                    core::slice::from_raw_parts_mut(matrix.as_mut_ptr() as *mut f32, n * n)
                };
                return if cholesky_blocked_real(data, n, sub, true) {
                    Some(Cholesky { chol: matrix })
                } else {
                    None
                };
            }
        }

        for j in 0..n {
            for k in 0..j {
                let factor = unsafe { -matrix.get_unchecked((j, k)).clone() };

                let (mut col_j, col_k) = matrix.columns_range_pair_mut(j, k);
                let mut col_j = col_j.rows_range_mut(j..);
                let col_k = col_k.rows_range(j..);

                col_j.axpy(factor.conjugate(), &col_k, T::one());
            }

            let sqrt_denom = |v: T| {
                // The diagonal pivots of a Hermitian positive-definite matrix
                // are real and strictly positive. For complex scalars `try_sqrt`
                // always succeeds, so we explicitly take the real part (the
                // imaginary part is a roundoff artifact) and require it to be
                // positive — otherwise the matrix is not positive-definite.
                let re = v.real();

                if re <= T::RealField::zero() {
                    return None;
                }

                re.try_sqrt().map(T::from_real)
            };

            let diag = unsafe { matrix.get_unchecked((j, j)).clone() };

            if let Some(denom) =
                sqrt_denom(diag).or_else(|| substitute.clone().and_then(sqrt_denom))
            {
                unsafe {
                    *matrix.get_unchecked_mut((j, j)) = denom.clone();
                }

                let mut col = matrix.view_range_mut(j + 1.., j);
                col /= denom;
                continue;
            }

            // The diagonal element is either zero or its square root could not
            // be taken (e.g. for negative real numbers).
            return None;
        }

        Some(Cholesky { chol: matrix })
    }

    /// Given the Cholesky decomposition of a matrix `M`, a scalar `sigma` and a vector `v`,
    /// performs a rank one update such that we end up with the decomposition of `M + sigma * (v * v.adjoint())`.
    #[inline]
    pub fn rank_one_update<R2: Dim, S2>(&mut self, x: &Vector<T, R2, S2>, sigma: T::RealField)
    where
        S2: Storage<T, R2, U1>,
        DefaultAllocator: Allocator<R2, U1>,
        ShapeConstraint: SameNumberOfRows<R2, D>,
    {
        Self::xx_rank_one_update(&mut self.chol, &mut x.clone_owned(), sigma)
    }

    /// Updates the decomposition such that we get the decomposition of a matrix with the given column `col` in the `j`th position.
    /// Since the matrix is square, an identical row will be added in the `j`th row.
    pub fn insert_column<R2, S2>(
        &self,
        j: usize,
        col: Vector<T, R2, S2>,
    ) -> Cholesky<T, DimSum<D, U1>>
    where
        D: DimAdd<U1>,
        R2: Dim,
        S2: Storage<T, R2, U1>,
        DefaultAllocator: Allocator<DimSum<D, U1>, DimSum<D, U1>> + Allocator<R2>,
        ShapeConstraint: SameNumberOfRows<R2, DimSum<D, U1>>,
    {
        let mut col = col.into_owned();
        // for an explanation of the formulas, see https://en.wikipedia.org/wiki/Cholesky_decomposition#Updating_the_decomposition
        let n = col.nrows();
        assert_eq!(
            n,
            self.chol.nrows() + 1,
            "The new column must have the size of the factored matrix plus one."
        );
        assert!(j < n, "j needs to be within the bound of the new matrix.");

        // loads the data into a new matrix with an additional jth row/column
        // TODO: would it be worth it to avoid the zero-initialization?
        let mut chol = Matrix::zeros_generic(
            self.chol.shape_generic().0.add(Const::<1>),
            self.chol.shape_generic().1.add(Const::<1>),
        );
        chol.view_range_mut(..j, ..j)
            .copy_from(&self.chol.view_range(..j, ..j));
        chol.view_range_mut(..j, j + 1..)
            .copy_from(&self.chol.view_range(..j, j..));
        chol.view_range_mut(j + 1.., ..j)
            .copy_from(&self.chol.view_range(j.., ..j));
        chol.view_range_mut(j + 1.., j + 1..)
            .copy_from(&self.chol.view_range(j.., j..));

        // update the jth row
        let top_left_corner = self.chol.view_range(..j, ..j);

        let col_j = col[j].clone();
        let (mut new_rowj_adjoint, mut new_colj) = col.rows_range_pair_mut(..j, j + 1..);
        assert!(
            top_left_corner.solve_lower_triangular_mut(&mut new_rowj_adjoint),
            "Cholesky::insert_column : Unable to solve lower triangular system!"
        );

        new_rowj_adjoint.adjoint_to(&mut chol.view_range_mut(j, ..j));

        // update the center element
        let center_element = T::sqrt(col_j - T::from_real(new_rowj_adjoint.norm_squared()));
        chol[(j, j)] = center_element.clone();

        // update the jth column
        let bottom_left_corner = self.chol.view_range(j.., ..j);
        // new_colj = (col_jplus - bottom_left_corner * new_rowj.adjoint()) / center_element;
        new_colj.gemm(
            -T::one() / center_element.clone(),
            &bottom_left_corner,
            &new_rowj_adjoint,
            T::one() / center_element,
        );
        chol.view_range_mut(j + 1.., j).copy_from(&new_colj);

        // update the bottom right corner
        let mut bottom_right_corner = chol.view_range_mut(j + 1.., j + 1..);
        Self::xx_rank_one_update(
            &mut bottom_right_corner,
            &mut new_colj,
            -T::RealField::one(),
        );

        Cholesky { chol }
    }

    /// Updates the decomposition such that we get the decomposition of the factored matrix with its `j`th column removed.
    /// Since the matrix is square, the `j`th row will also be removed.
    #[must_use]
    pub fn remove_column(&self, j: usize) -> Cholesky<T, DimDiff<D, U1>>
    where
        D: DimSub<U1>,
        DefaultAllocator: Allocator<DimDiff<D, U1>, DimDiff<D, U1>> + Allocator<D>,
    {
        let n = self.chol.nrows();
        assert!(n > 0, "The matrix needs at least one column.");
        assert!(j < n, "j needs to be within the bound of the matrix.");

        // loads the data into a new matrix except for the jth row/column
        // TODO: would it be worth it to avoid this zero initialization?
        let mut chol = Matrix::zeros_generic(
            self.chol.shape_generic().0.sub(Const::<1>),
            self.chol.shape_generic().1.sub(Const::<1>),
        );
        chol.view_range_mut(..j, ..j)
            .copy_from(&self.chol.view_range(..j, ..j));
        chol.view_range_mut(..j, j..)
            .copy_from(&self.chol.view_range(..j, j + 1..));
        chol.view_range_mut(j.., ..j)
            .copy_from(&self.chol.view_range(j + 1.., ..j));
        chol.view_range_mut(j.., j..)
            .copy_from(&self.chol.view_range(j + 1.., j + 1..));

        // updates the bottom right corner
        let mut bottom_right_corner = chol.view_range_mut(j.., j..);
        let mut workspace = self.chol.column(j).clone_owned();
        let mut old_colj = workspace.rows_range_mut(j + 1..);
        Self::xx_rank_one_update(&mut bottom_right_corner, &mut old_colj, T::RealField::one());

        Cholesky { chol }
    }

    /// Given the Cholesky decomposition of a matrix `M`, a scalar `sigma` and a vector `x`,
    /// performs a rank one update such that we end up with the decomposition of `M + sigma * (x * x.adjoint())`.
    ///
    /// This helper method is called by `rank_one_update` but also `insert_column` and `remove_column`
    /// where it is used on a square view of the decomposition
    fn xx_rank_one_update<Dm, Sm, Rx, Sx>(
        chol: &mut Matrix<T, Dm, Dm, Sm>,
        x: &mut Vector<T, Rx, Sx>,
        sigma: T::RealField,
    ) where
        //T: ComplexField,
        Dm: Dim,
        Rx: Dim,
        Sm: StorageMut<T, Dm, Dm>,
        Sx: StorageMut<T, Rx, U1>,
    {
        // heavily inspired by Eigen's `llt_rank_update_lower` implementation https://eigen.tuxfamily.org/dox/LLT_8h_source.html
        let n = x.nrows();
        assert_eq!(
            n,
            chol.nrows(),
            "The input vector must be of the same size as the factorized matrix."
        );

        let mut beta = crate::one::<T::RealField>();

        for j in 0..n {
            // updates the diagonal
            let diag = T::real(unsafe { chol.get_unchecked((j, j)).clone() });
            let diag2 = diag.clone() * diag.clone();
            let xj = unsafe { x.get_unchecked(j).clone() };
            let sigma_xj2 = sigma.clone() * T::modulus_squared(xj.clone());
            let gamma = diag2.clone() * beta.clone() + sigma_xj2.clone();
            let new_diag = (diag2.clone() + sigma_xj2.clone() / beta.clone()).sqrt();
            unsafe { *chol.get_unchecked_mut((j, j)) = T::from_real(new_diag.clone()) };
            beta += sigma_xj2 / diag2;
            // updates the terms of L
            let mut xjplus = x.rows_range_mut(j + 1..);
            let mut col_j = chol.view_range_mut(j + 1.., j);
            // temp_jplus -= (wj / T::from_real(diag)) * col_j;
            xjplus.axpy(-xj.clone() / T::from_real(diag.clone()), &col_j, T::one());
            if gamma != crate::zero::<T::RealField>() {
                // col_j = T::from_real(nljj / diag) * col_j  + (T::from_real(nljj * sigma / gamma) * T::conjugate(wj)) * temp_jplus;
                col_j.axpy(
                    T::from_real(new_diag.clone() * sigma.clone() / gamma) * T::conjugate(xj),
                    &xjplus,
                    T::from_real(new_diag / diag),
                );
            }
        }
    }
}

#[cfg(feature = "std")]
const CHOLESKY_BLOCK_THRESHOLD: usize = 32;
#[cfg(feature = "std")]
const CHOLESKY_REC_BASE: usize = 24;
#[cfg(feature = "std")]
const CHOLESKY_TRSM_BASE: usize = 16;
#[cfg(feature = "std")]
const CHOLESKY_SYRK_BASE: usize = 16;

#[cfg(feature = "std")]
trait CholeskyRealScalar:
    Copy
    + core::ops::Add<Output = Self>
    + core::ops::AddAssign
    + core::ops::SubAssign
    + core::ops::Mul<Output = Self>
    + core::ops::MulAssign
    + core::ops::Div<Output = Self>
    + core::ops::DivAssign
    + core::ops::Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    fn checked_sqrt(self) -> Option<Self>;
    fn unchecked_sqrt(self) -> Self;
    /// Computes `C -= A * B^T` where `A` (`m x k`), `B` (`n x k`), and `C` (`m x n`)
    /// are column-major views into storage with leading dimension `lda`.
    ///
    /// # Safety
    /// All pointers must be valid for their respective dimensions and stride `lda`, and `C` must
    /// not alias `A` or `B`.
    unsafe fn gemm_sub_nt(
        m: usize,
        k: usize,
        n: usize,
        a: *const Self,
        b: *const Self,
        c: *mut Self,
        lda: usize,
    );
}

#[cfg(feature = "std")]
impl CholeskyRealScalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn checked_sqrt(self) -> Option<Self> {
        if self > 0.0 { Some(self.sqrt()) } else { None }
    }

    #[inline]
    fn unchecked_sqrt(self) -> Self {
        self.sqrt()
    }

    #[inline]
    unsafe fn gemm_sub_nt(
        m: usize,
        k: usize,
        n: usize,
        a: *const Self,
        b: *const Self,
        c: *mut Self,
        lda: usize,
    ) {
        unsafe {
            matrixmultiply::dgemm(
                m,
                k,
                n,
                -1.0,
                a,
                1,
                lda as isize,
                b,
                lda as isize,
                1,
                1.0,
                c,
                1,
                lda as isize,
            );
        }
    }
}

#[cfg(feature = "std")]
impl CholeskyRealScalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn checked_sqrt(self) -> Option<Self> {
        if self > 0.0 { Some(self.sqrt()) } else { None }
    }

    #[inline]
    fn unchecked_sqrt(self) -> Self {
        self.sqrt()
    }

    #[inline]
    unsafe fn gemm_sub_nt(
        m: usize,
        k: usize,
        n: usize,
        a: *const Self,
        b: *const Self,
        c: *mut Self,
        lda: usize,
    ) {
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                n,
                -1.0,
                a,
                1,
                lda as isize,
                b,
                lda as isize,
                1,
                1.0,
                c,
                1,
                lda as isize,
            );
        }
    }
}

/// Unblocked left-looking Cholesky factorization on `m x m` lower triangle at `(j, j)`.
/// Never reads or writes any strictly upper-triangular entry.
#[cfg(feature = "std")]
fn cholesky_unblocked_real<F: CholeskyRealScalar>(
    data: &mut [F],
    lda: usize,
    j: usize,
    m: usize,
    substitute: Option<F>,
    checked: bool,
) -> bool {
    for col in 0..m {
        let c_abs = j + col;
        let (left, right) = data.split_at_mut(c_abs * lda);
        let col_c = &mut right[c_abs..j + m];
        let mut prev = 0;
        while prev + 4 <= col {
            let p0 = j + prev;
            let p1 = p0 + 1;
            let p2 = p0 + 2;
            let p3 = p0 + 3;
            let f0 = -left[p0 * lda + c_abs];
            let f1 = -left[p1 * lda + c_abs];
            let f2 = -left[p2 * lda + c_abs];
            let f3 = -left[p3 * lda + c_abs];
            let s0 = &left[p0 * lda + c_abs..p0 * lda + j + m];
            let s1 = &left[p1 * lda + c_abs..p1 * lda + j + m];
            let s2 = &left[p2 * lda + c_abs..p2 * lda + j + m];
            let s3 = &left[p3 * lda + c_abs..p3 * lda + j + m];
            for r in 0..col_c.len() {
                col_c[r] += f0 * s0[r] + f1 * s1[r] + f2 * s2[r] + f3 * s3[r];
            }
            prev += 4;
        }
        while prev < col {
            let p_abs = j + prev;
            let factor = -left[p_abs * lda + c_abs];
            let col_p = &left[p_abs * lda + c_abs..p_abs * lda + j + m];
            for (dst, &src) in col_c.iter_mut().zip(col_p) {
                *dst += factor * src;
            }
            prev += 1;
        }

        let diag = col_c[0];
        let denom = if checked {
            match F::checked_sqrt(diag).or_else(|| substitute.and_then(F::checked_sqrt)) {
                Some(d) => d,
                None => return false,
            }
        } else {
            diag.unchecked_sqrt()
        };

        col_c[0] = denom;
        let inv_denom = F::ONE / denom;
        for v in &mut col_c[1..] {
            *v *= inv_denom;
        }
    }
    true
}

/// Solves `X * L^T = B` in place, where `L` is `k x k` lower triangular at `(j, j)` and
/// `B` is `rows x k` at `(row0, j)` with `row0 >= j + k`.
#[cfg(feature = "std")]
fn trsm_right_lower_t_real<F: CholeskyRealScalar>(
    data: &mut [F],
    lda: usize,
    j: usize,
    row0: usize,
    rows: usize,
    k: usize,
) {
    if rows == 0 || k == 0 {
        return;
    }
    if k <= CHOLESKY_TRSM_BASE || rows <= 5 {
        for col in 0..k {
            let c_abs = j + col;
            let (left, right) = data.split_at_mut(c_abs * lda);
            let inv_denom = F::ONE / right[c_abs];
            let col_c = &mut right[row0..row0 + rows];
            let mut prev = 0;
            while prev + 4 <= col {
                let p0 = j + prev;
                let p1 = p0 + 1;
                let p2 = p0 + 2;
                let p3 = p0 + 3;
                let f0 = -left[p0 * lda + c_abs];
                let f1 = -left[p1 * lda + c_abs];
                let f2 = -left[p2 * lda + c_abs];
                let f3 = -left[p3 * lda + c_abs];
                let s0 = &left[p0 * lda + row0..p0 * lda + row0 + rows];
                let s1 = &left[p1 * lda + row0..p1 * lda + row0 + rows];
                let s2 = &left[p2 * lda + row0..p2 * lda + row0 + rows];
                let s3 = &left[p3 * lda + row0..p3 * lda + row0 + rows];
                for r in 0..rows {
                    col_c[r] += f0 * s0[r] + f1 * s1[r] + f2 * s2[r] + f3 * s3[r];
                }
                prev += 4;
            }
            while prev < col {
                let p_abs = j + prev;
                let factor = -left[p_abs * lda + c_abs];
                let col_p = &left[p_abs * lda + row0..p_abs * lda + row0 + rows];
                for (dst, &src) in col_c.iter_mut().zip(col_p) {
                    *dst += factor * src;
                }
                prev += 1;
            }
            for v in col_c.iter_mut() {
                *v *= inv_denom;
            }
        }
        return;
    }

    let k1 = k / 2;
    let k2 = k - k1;
    // 1. Solve left half: X_1 * L_11^T = B_1.
    trsm_right_lower_t_real(data, lda, j, row0, rows, k1);

    // 2. Update right half via GEMM: B_2 -= X_1 * L_21^T.
    //    X_1 is rows x k1 at (row0, j); L_21 is k2 x k1 at (j + k1, j); B_2 is rows x k2 at (row0, j + k1).
    //    Columns [j .. j+k1) and [j+k1 .. j+k) are disjoint.
    unsafe {
        let ptr = data.as_mut_ptr();
        F::gemm_sub_nt(
            rows,
            k1,
            k2,
            ptr.add(row0 + j * lda),
            ptr.add((j + k1) + j * lda),
            ptr.add(row0 + (j + k1) * lda),
            lda,
        );
    }

    // 3. Solve right half: X_2 * L_22^T = B_2.
    trsm_right_lower_t_real(data, lda, j + k1, row0, rows, k2);
}

/// Updates the lower triangle of `C` (`m x m` at `(c0, c0)`) in place:
/// `C_lower -= A * A^T` where `A` is `m x k` at `(c0, a_col)` with `a_col + k <= c0`.
/// Never reads or writes any strictly upper-triangular entry.
#[cfg(feature = "std")]
fn syrk_lower_sub<F: CholeskyRealScalar>(
    data: &mut [F],
    lda: usize,
    c0: usize,
    a_col: usize,
    m: usize,
    k: usize,
) {
    if m == 0 || k == 0 {
        return;
    }
    if m <= CHOLESKY_SYRK_BASE || k <= 5 {
        let mut buf = [F::ZERO; CHOLESKY_SYRK_BASE];
        if m <= CHOLESKY_SYRK_BASE {
            for p in 0..k {
                let col_p = &data[(a_col + p) * lda + c0..(a_col + p) * lda + c0 + m];
                buf[..m].copy_from_slice(col_p);
                for col in 0..m {
                    let factor = buf[col];
                    let col_start = (c0 + col) * lda + c0;
                    let dst = &mut data[col_start + col..col_start + m];
                    for (d, &v) in dst.iter_mut().zip(&buf[col..m]) {
                        *d -= v * factor;
                    }
                }
            }
        } else {
            for col in 0..m {
                let c_abs = c0 + col;
                let (left, right) = data.split_at_mut(c_abs * lda);
                let dst = &mut right[c_abs..c0 + m];
                for p in 0..k {
                    let src_col = (a_col + p) * lda;
                    let factor = left[src_col + c_abs];
                    let src = &left[src_col + c_abs..src_col + c0 + m];
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d -= v * factor;
                    }
                }
            }
        }
        return;
    }

    let mid = m / 2;
    syrk_lower_sub(data, lda, c0, a_col, mid, k);

    // Strictly lower rectangular block: rows [c0 + mid .. c0 + m), cols [c0 .. c0 + mid).
    // Reads columns [a_col .. a_col + k) with a_col + k <= c0 — disjoint from [c0 .. c0 + mid).
    unsafe {
        let ptr = data.as_mut_ptr();
        F::gemm_sub_nt(
            m - mid,
            k,
            mid,
            ptr.add((c0 + mid) + a_col * lda),
            ptr.add(c0 + a_col * lda),
            ptr.add((c0 + mid) + c0 * lda),
            lda,
        );
    }

    syrk_lower_sub(data, lda, c0 + mid, a_col, m - mid, k);
}

/// Recursive cache-oblivious Cholesky factorization (`A = L * L^T`) on contiguous column-major
/// `f32`/`f64` storage. Only reads and writes the lower triangle (including the diagonal).
#[cfg(feature = "std")]
fn cholesky_recursive_real<F: CholeskyRealScalar>(
    data: &mut [F],
    lda: usize,
    j: usize,
    m: usize,
    substitute: Option<F>,
    checked: bool,
) -> bool {
    if m <= CHOLESKY_REC_BASE {
        return cholesky_unblocked_real(data, lda, j, m, substitute, checked);
    }

    let m1 = m / 2;
    let m2 = m - m1;

    // 1. Factor top-left m1 x m1 block.
    if !cholesky_recursive_real(data, lda, j, m1, substitute, checked) {
        return false;
    }

    // 2. Solve sub-diagonal block L_21 * L_11^T = A_21 in place.
    trsm_right_lower_t_real(data, lda, j, j + m1, m2, m1);

    // 3. Update trailing lower triangle: A_22 -= L_21 * L_21^T.
    syrk_lower_sub(data, lda, j + m1, j, m2, m1);

    // 4. Factor bottom-right m2 x m2 block.
    cholesky_recursive_real(data, lda, j + m1, m2, substitute, checked)
}

#[cfg(feature = "std")]
fn cholesky_blocked_real<F: CholeskyRealScalar>(
    data: &mut [F],
    n: usize,
    substitute: Option<F>,
    checked: bool,
) -> bool {
    cholesky_recursive_real(data, n, 0, n, substitute, checked)
}
