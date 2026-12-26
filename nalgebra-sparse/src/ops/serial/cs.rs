use crate::SparseEntryMut;
use crate::cs::CsMatrix;
use crate::ops::Op;
use crate::ops::serial::{OperationError, OperationErrorKind};
use nalgebra::{ClosedAddAssign, ClosedMulAssign, DMatrixView, DMatrixViewMut, Scalar};
use num_traits::{One, Zero};

fn spmm_cs_unexpected_entry() -> OperationError {
    OperationError::from_kind_and_message(
        OperationErrorKind::InvalidPattern,
        String::from("Found unexpected entry that is not present in `c`."),
    )
}

/// Helper functionality for implementing CSR/CSC SPMM.
///
/// Since CSR/CSC matrices are basically transpositions of each other, which lets us use the same
/// algorithm for the SPMM implementation. The implementation here is written in a CSR-centric
/// manner. This means that when using it for CSC, the order of the matrices needs to be
/// reversed (since transpose(AB) = transpose(B) * transpose(A) and CSC(A) = transpose(CSR(A)).
///
/// We assume here that the matrices have already been verified to be dimensionally compatible.
pub fn spmm_cs_prealloc_unchecked<T>(
    beta: T,
    c: &mut CsMatrix<T>,
    alpha: T,
    a: &CsMatrix<T>,
    b: &CsMatrix<T>,
) -> Result<(), OperationError>
where
    T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One,
{
    assert_eq!(c.pattern().major_dim(), a.pattern().major_dim());
    assert_eq!(c.pattern().minor_dim(), b.pattern().minor_dim());
    let some_val = Zero::zero();
    let mut scratchpad_values: Vec<T> = vec![some_val; b.pattern().minor_dim()];
    for i in 0..c.pattern().major_dim() {
        let a_lane_i = a.get_lane(i).unwrap();

        let mut c_lane_i = c.get_lane_mut(i).unwrap();

        for (&k, a_ik) in a_lane_i.minor_indices().iter().zip(a_lane_i.values()) {
            let b_lane_k = b.get_lane(k).unwrap();
            let alpha_aik = alpha.clone() * a_ik.clone();
            for (j, b_kj) in b_lane_k.minor_indices().iter().zip(b_lane_k.values()) {
                // use a dense scatter vector to accumulate non-zeros quickly
                unsafe {
                    *scratchpad_values.get_unchecked_mut(*j) += alpha_aik.clone() * b_kj.clone();
                }
            }
        }

        //Get indices from C pattern and gather from the dense scratchpad_values
        let (indices, values) = c_lane_i.indices_and_values_mut();
        values
            .iter_mut()
            .zip(indices)
            .for_each(|(output_ref, index)| unsafe {
                *output_ref = beta.clone() * output_ref.clone()
                    + scratchpad_values.get_unchecked(*index).clone();
                *scratchpad_values.get_unchecked_mut(*index) = Zero::zero();
            });
    }

    Ok(())
}

pub fn spmm_cs_prealloc<T>(
    beta: T,
    c: &mut CsMatrix<T>,
    alpha: T,
    a: &CsMatrix<T>,
    b: &CsMatrix<T>,
) -> Result<(), OperationError>
where
    T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One,
{
    for i in 0..c.pattern().major_dim() {
        let a_lane_i = a.get_lane(i).unwrap();
        let mut c_lane_i = c.get_lane_mut(i).unwrap();
        for c_ij in c_lane_i.values_mut() {
            *c_ij = beta.clone() * c_ij.clone();
        }

        for (&k, a_ik) in a_lane_i.minor_indices().iter().zip(a_lane_i.values()) {
            let b_lane_k = b.get_lane(k).unwrap();
            let (mut c_lane_i_cols, mut c_lane_i_values) = c_lane_i.indices_and_values_mut();
            let alpha_aik = alpha.clone() * a_ik.clone();
            for (j, b_kj) in b_lane_k.minor_indices().iter().zip(b_lane_k.values()) {
                // Determine the location in C to append the value
                let (c_local_idx, _) = c_lane_i_cols
                    .iter()
                    .enumerate()
                    .find(|(_, c_col)| *c_col == j)
                    .ok_or_else(spmm_cs_unexpected_entry)?;

                c_lane_i_values[c_local_idx] += alpha_aik.clone() * b_kj.clone();
                c_lane_i_cols = &c_lane_i_cols[c_local_idx..];
                c_lane_i_values = &mut c_lane_i_values[c_local_idx..];
            }
        }
    }

    Ok(())
}

fn spadd_cs_unexpected_entry() -> OperationError {
    OperationError::from_kind_and_message(
        OperationErrorKind::InvalidPattern,
        String::from("Found entry in `op(a)` that is not present in `c`."),
    )
}

/// Helper functionality for implementing CSR/CSC SPADD.
pub fn spadd_cs_prealloc<T>(
    beta: T,
    c: &mut CsMatrix<T>,
    alpha: T,
    a: Op<&CsMatrix<T>>,
) -> Result<(), OperationError>
where
    T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One,
{
    match a {
        Op::NoOp(a) => {
            for (mut c_lane_i, a_lane_i) in c.lane_iter_mut().zip(a.lane_iter()) {
                if beta != T::one() {
                    for c_ij in c_lane_i.values_mut() {
                        *c_ij *= beta.clone();
                    }
                }

                let (mut c_minors, mut c_vals) = c_lane_i.indices_and_values_mut();
                let (a_minors, a_vals) = (a_lane_i.minor_indices(), a_lane_i.values());

                for (a_col, a_val) in a_minors.iter().zip(a_vals) {
                    // TODO: Use exponential search instead of linear search.
                    // If C has substantially more entries in the row than A, then a line search
                    // will needlessly visit many entries in C.
                    let (c_idx, _) = c_minors
                        .iter()
                        .enumerate()
                        .find(|(_, c_col)| *c_col == a_col)
                        .ok_or_else(spadd_cs_unexpected_entry)?;
                    c_vals[c_idx] += alpha.clone() * a_val.clone();
                    c_minors = &c_minors[c_idx..];
                    c_vals = &mut c_vals[c_idx..];
                }
            }
        }
        Op::Transpose(a) => {
            if beta != T::one() {
                for c_ij in c.values_mut() {
                    *c_ij *= beta.clone();
                }
            }

            for (i, a_lane_i) in a.lane_iter().enumerate() {
                for (&j, a_val) in a_lane_i.minor_indices().iter().zip(a_lane_i.values()) {
                    let a_val = a_val.clone();
                    let alpha = alpha.clone();
                    match c.get_entry_mut(j, i).unwrap() {
                        SparseEntryMut::NonZero(c_ji) => *c_ji += alpha * a_val,
                        SparseEntryMut::Zero => return Err(spadd_cs_unexpected_entry()),
                    }
                }
            }
        }
    }
    Ok(())
}

/// 4-way unrolled sparse-row dot product against a contiguous dense slice.
#[inline]
fn cs_row_dot_slice<T>(row_cols: &[usize], row_vals: &[T], b_col: &[T]) -> T
where
    T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One,
{
    let mut acc0 = T::zero();
    let mut acc1 = T::zero();
    let mut acc2 = T::zero();
    let mut acc3 = T::zero();

    let (col_chunks, col_rem) = row_cols.as_chunks::<4>();
    let (val_chunks, val_rem) = row_vals.as_chunks::<4>();
    for (cc, vc) in col_chunks.iter().zip(val_chunks) {
        acc0 += vc[0].clone() * b_col[cc[0]].clone();
        acc1 += vc[1].clone() * b_col[cc[1]].clone();
        acc2 += vc[2].clone() * b_col[cc[2]].clone();
        acc3 += vc[3].clone() * b_col[cc[3]].clone();
    }

    let mut dot = (acc0 + acc1) + (acc2 + acc3);
    for (&k, a_ik) in col_rem.iter().zip(val_rem) {
        dot += a_ik.clone() * b_col[k].clone();
    }
    dot
}

/// Helper functionality for implementing CSR/CSC SPMM.
///
/// The implementation essentially assumes that `a` is a CSR matrix. To use it with CSC matrices,
/// the transposed operation must be specified for the CSC matrix.
pub fn spmm_cs_dense<T>(
    beta: T,
    mut c: DMatrixViewMut<'_, T>,
    alpha: T,
    a: Op<&CsMatrix<T>>,
    b: Op<DMatrixView<'_, T>>,
) where
    T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One,
{
    match (a, b) {
        (Op::NoOp(a), Op::NoOp(b)) => {
            let nrows = a.pattern().major_dim();
            let b_nrows = a.pattern().minor_dim();
            let ncols = c.ncols();
            assert_eq!(c.nrows(), nrows);
            assert_eq!(ncols, b.ncols());
            assert_eq!(b_nrows, b.nrows());

            let (major_offsets, minor_indices, values) = a.cs_data();
            let mut c_cols = c.column_iter_mut();
            let mut j = 0;

            // Block 4 columns at a time so each CSR row's indices and values are read once
            // and reused across 4 dense columns of B and C.
            while j + 4 <= ncols {
                let b0 = &b.column(j).data.into_slice()[..b_nrows];
                let b1 = &b.column(j + 1).data.into_slice()[..b_nrows];
                let b2 = &b.column(j + 2).data.into_slice()[..b_nrows];
                let b3 = &b.column(j + 3).data.into_slice()[..b_nrows];

                let c0 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];
                let c1 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];
                let c2 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];
                let c3 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];

                for ((((c0_i, c1_i), c2_i), c3_i), w) in c0
                    .iter_mut()
                    .zip(c1.iter_mut())
                    .zip(c2.iter_mut())
                    .zip(c3.iter_mut())
                    .zip(major_offsets.windows(2))
                {
                    let row_cols = &minor_indices[w[0]..w[1]];
                    let row_vals = &values[w[0]..w[1]];

                    let mut dot0 = T::zero();
                    let mut dot1 = T::zero();
                    let mut dot2 = T::zero();
                    let mut dot3 = T::zero();

                    for (&k, a_ik) in row_cols.iter().zip(row_vals) {
                        assert!(k < b_nrows);
                        dot0 += a_ik.clone() * b0[k].clone();
                        dot1 += a_ik.clone() * b1[k].clone();
                        dot2 += a_ik.clone() * b2[k].clone();
                        dot3 += a_ik.clone() * b3[k].clone();
                    }

                    *c0_i = beta.clone() * c0_i.clone() + alpha.clone() * dot0;
                    *c1_i = beta.clone() * c1_i.clone() + alpha.clone() * dot1;
                    *c2_i = beta.clone() * c2_i.clone() + alpha.clone() * dot2;
                    *c3_i = beta.clone() * c3_i.clone() + alpha.clone() * dot3;
                }
                j += 4;
            }

            while j < ncols {
                let b_col = &b.column(j).data.into_slice()[..b_nrows];
                let c_col = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];

                for (c_ij, w) in c_col.iter_mut().zip(major_offsets.windows(2)) {
                    let row_cols = &minor_indices[w[0]..w[1]];
                    let row_vals = &values[w[0]..w[1]];
                    let dot_ij = cs_row_dot_slice(row_cols, row_vals, b_col);
                    *c_ij = beta.clone() * c_ij.clone() + alpha.clone() * dot_ij;
                }
                j += 1;
            }
        }
        (Op::NoOp(a), Op::Transpose(b)) => {
            let nrows = a.pattern().major_dim();
            let b_ncols = a.pattern().minor_dim();
            let ncols = c.ncols();
            assert_eq!(c.nrows(), nrows);
            assert_eq!(ncols, b.nrows());
            assert_eq!(b_ncols, b.ncols());

            let (major_offsets, minor_indices, values) = a.cs_data();
            let mut c_cols = c.column_iter_mut();
            let mut j = 0;

            // Since `b` is column-major (`RStride = U1`), `b_block.column(k)` is a contiguous
            // 4-element slice for each `k`.
            while j + 4 <= ncols {
                let b_block = b.fixed_rows::<4>(j);
                let c0 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];
                let c1 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];
                let c2 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];
                let c3 = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];

                for ((((c0_i, c1_i), c2_i), c3_i), w) in c0
                    .iter_mut()
                    .zip(c1.iter_mut())
                    .zip(c2.iter_mut())
                    .zip(c3.iter_mut())
                    .zip(major_offsets.windows(2))
                {
                    let row_cols = &minor_indices[w[0]..w[1]];
                    let row_vals = &values[w[0]..w[1]];

                    let mut dot0 = T::zero();
                    let mut dot1 = T::zero();
                    let mut dot2 = T::zero();
                    let mut dot3 = T::zero();

                    for (&k, a_ik) in row_cols.iter().zip(row_vals) {
                        let b4 = b_block.column(k).data.into_slice();
                        dot0 += a_ik.clone() * b4[0].clone();
                        dot1 += a_ik.clone() * b4[1].clone();
                        dot2 += a_ik.clone() * b4[2].clone();
                        dot3 += a_ik.clone() * b4[3].clone();
                    }

                    *c0_i = beta.clone() * c0_i.clone() + alpha.clone() * dot0;
                    *c1_i = beta.clone() * c1_i.clone() + alpha.clone() * dot1;
                    *c2_i = beta.clone() * c2_i.clone() + alpha.clone() * dot2;
                    *c3_i = beta.clone() * c3_i.clone() + alpha.clone() * dot3;
                }
                j += 4;
            }

            while j < ncols {
                let c_col = &mut c_cols.next().unwrap().data.into_slice_mut()[..nrows];
                for (c_ij, w) in c_col.iter_mut().zip(major_offsets.windows(2)) {
                    let row_cols = &minor_indices[w[0]..w[1]];
                    let row_vals = &values[w[0]..w[1]];

                    let mut acc0 = T::zero();
                    let mut acc1 = T::zero();
                    let mut acc2 = T::zero();
                    let mut acc3 = T::zero();
                    let (col_chunks, col_rem) = row_cols.as_chunks::<4>();
                    let (val_chunks, val_rem) = row_vals.as_chunks::<4>();
                    for (cc, vc) in col_chunks.iter().zip(val_chunks) {
                        acc0 += vc[0].clone() * b.column(cc[0]).data.into_slice()[j].clone();
                        acc1 += vc[1].clone() * b.column(cc[1]).data.into_slice()[j].clone();
                        acc2 += vc[2].clone() * b.column(cc[2]).data.into_slice()[j].clone();
                        acc3 += vc[3].clone() * b.column(cc[3]).data.into_slice()[j].clone();
                    }
                    let mut dot_ij = (acc0 + acc1) + (acc2 + acc3);
                    for (&k, a_ik) in col_rem.iter().zip(val_rem) {
                        dot_ij += a_ik.clone() * b.column(k).data.into_slice()[j].clone();
                    }
                    *c_ij = beta.clone() * c_ij.clone() + alpha.clone() * dot_ij;
                }
                j += 1;
            }
        }
        (Op::Transpose(a), Op::NoOp(b)) => {
            let c_nrows = a.pattern().minor_dim();
            let a_major = a.pattern().major_dim();
            assert_eq!(c.nrows(), c_nrows);
            assert_eq!(c.ncols(), b.ncols());
            assert_eq!(a_major, b.nrows());

            let (major_offsets, minor_indices, values) = a.cs_data();
            for j in 0..c.ncols() {
                let b_col = &b.column(j).data.into_slice()[..a_major];
                let c_col = &mut c.column_mut(j).data.into_slice_mut()[..c_nrows];
                for c_ij in c_col.iter_mut() {
                    *c_ij *= beta.clone();
                }

                for (b_kj, w) in b_col.iter().zip(major_offsets.windows(2)) {
                    let gamma_kj = alpha.clone() * b_kj.clone();
                    let lane_indices = &minor_indices[w[0]..w[1]];
                    let lane_values = &values[w[0]..w[1]];
                    for (&i, a_ki) in lane_indices.iter().zip(lane_values) {
                        c_col[i] += a_ki.clone() * gamma_kj.clone();
                    }
                }
            }
        }
        (Op::Transpose(a), Op::Transpose(b)) => {
            let c_nrows = a.pattern().minor_dim();
            let a_major = a.pattern().major_dim();
            assert_eq!(c.nrows(), c_nrows);
            assert_eq!(c.ncols(), b.nrows());
            assert_eq!(a_major, b.ncols());

            let (major_offsets, minor_indices, values) = a.cs_data();
            for j in 0..c.ncols() {
                let c_col = &mut c.column_mut(j).data.into_slice_mut()[..c_nrows];
                for c_ij in c_col.iter_mut() {
                    *c_ij *= beta.clone();
                }

                for (k, w) in major_offsets.windows(2).enumerate() {
                    let gamma_kj = alpha.clone() * b.column(k).data.into_slice()[j].clone();
                    let lane_indices = &minor_indices[w[0]..w[1]];
                    let lane_values = &values[w[0]..w[1]];
                    for (&i, a_ki) in lane_indices.iter().zip(lane_values) {
                        c_col[i] += a_ki.clone() * gamma_kj.clone();
                    }
                }
            }
        }
    }
}
