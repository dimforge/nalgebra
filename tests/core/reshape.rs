use na::{
    Const, DMatrix, DMatrixView, DMatrixViewMut, Dyn, Matrix, MatrixView, MatrixViewMut, SMatrix,
    SMatrixView, SMatrixViewMut, U3, U4, VecStorage,
};
use nalgebra_macros::matrix;
use simba::scalar::SupersetOf;

const MATRIX: SMatrix<i32, 4, 3> = matrix![
     1,  2,  3;
     4,  5,  6;
     7,  8,  9;
    10, 11, 12
];

const RESHAPED_MATRIX: SMatrix<i32, 3, 4> = matrix![
    1, 10,  8,  6;
    4,  2, 11,  9;
    7,  5,  3, 12
];

// Helper alias for making it easier to specify dynamically allocated matrices with
// different dimension types (unlike DMatrix)
type GenericDMatrix<T, R, C> = Matrix<T, R, C, VecStorage<T, R, C>>;

#[test]
fn reshape_owned() {
    macro_rules! test_reshape {
        ($in_matrix:ty => $out_matrix:ty, $rows:expr, $cols:expr) => {{
            // This is a pretty weird way to convert, but Matrix implements SubsetOf
            let matrix: $in_matrix = MATRIX.to_subset().unwrap();
            let reshaped: $out_matrix = matrix.reshape_generic($rows, $cols);
            assert_eq!(reshaped, RESHAPED_MATRIX);
        }};
    }

    test_reshape!(SMatrix<_, 4, 3> => SMatrix<_, 3, 4>, U3, U4);
    test_reshape!(GenericDMatrix<_, U4, Dyn> => GenericDMatrix<_, Dyn, Dyn>, Dyn(3), Dyn(4));
    test_reshape!(GenericDMatrix<_, U4, Dyn> => GenericDMatrix<_, U3, Dyn>, U3, Dyn(4));
    test_reshape!(GenericDMatrix<_, U4, Dyn> => GenericDMatrix<_, Dyn, U4>, Dyn(3), U4);
    test_reshape!(DMatrix<_> => DMatrix<_>, Dyn(3), Dyn(4));
}

#[test]
fn reshape_slice() {
    macro_rules! test_reshape {
        ($in_slice:ty => $out_slice:ty, $rows:expr, $cols:expr) => {
            // We test both that types check out by being explicit about types
            // and the actual contents of the matrix
            {
                // By constructing the slice from a mutable reference we can obtain *either*
                // an immutable slice or a mutable slice, which simplifies the testing of both
                // types of mutability
                let mut source_matrix = MATRIX.clone();
                let slice: $in_slice = Matrix::from(&mut source_matrix);
                let reshaped: $out_slice = slice.reshape_generic($rows, $cols);
                assert_eq!(reshaped, RESHAPED_MATRIX);
            }
        };
    }

    // Static "source slice"
    test_reshape!(SMatrixView<_, 4, 3> => SMatrixView<_, 3, 4>, U3, U4);
    test_reshape!(SMatrixView<_, 4, 3> => DMatrixView<_>, Dyn(3), Dyn(4));
    test_reshape!(SMatrixView<_, 4, 3> => MatrixView<_, Const<3>, Dyn>, U3, Dyn(4));
    test_reshape!(SMatrixView<_, 4, 3> => MatrixView<_, Dyn, Const<4>>, Dyn(3), U4);
    test_reshape!(SMatrixViewMut<_, 4, 3> => SMatrixViewMut<_, 3, 4>, U3, U4);
    test_reshape!(SMatrixViewMut<_, 4, 3> => DMatrixViewMut<_>, Dyn(3), Dyn(4));
    test_reshape!(SMatrixViewMut<_, 4, 3> => MatrixViewMut<_, Const<3>, Dyn>, U3, Dyn(4));
    test_reshape!(SMatrixViewMut<_, 4, 3> => MatrixViewMut<_, Dyn, Const<4>>, Dyn(3), U4);

    // Dyn "source slice"
    test_reshape!(DMatrixView<_> => SMatrixView<_, 3, 4>, U3, U4);
    test_reshape!(DMatrixView<_> => DMatrixView<_>, Dyn(3), Dyn(4));
    test_reshape!(DMatrixView<_> => MatrixView<_, Const<3>, Dyn>, U3, Dyn(4));
    test_reshape!(DMatrixView<_> => MatrixView<_, Dyn, Const<4>>, Dyn(3), U4);
    test_reshape!(DMatrixViewMut<_> => SMatrixViewMut<_, 3, 4>, U3, U4);
    test_reshape!(DMatrixViewMut<_> => DMatrixViewMut<_>, Dyn(3), Dyn(4));
    test_reshape!(DMatrixViewMut<_> => MatrixViewMut<_, Const<3>, Dyn>, U3, Dyn(4));
    test_reshape!(DMatrixViewMut<_> => MatrixViewMut<_, Dyn, Const<4>>, Dyn(3), U4);
}

// A view with fewer rows than its parent matrix keeps the column stride of the parent.
// See https://github.com/dimforge/nalgebra/issues/1203
fn parent_3x4() -> DMatrix<i32> {
    DMatrix::from_row_slice(3, 4, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
}

#[test]
#[should_panic(expected = "columns are not adjacent in memory")]
fn reshape_view_with_fewer_rows_than_parent_panics() {
    let parent = parent_3x4();
    let view = parent.view((0, 0), (2, 3));
    let _ = view.reshape_generic(Dyn(6), Dyn(1));
}

#[test]
#[should_panic(expected = "columns are not adjacent in memory")]
fn reshape_mut_view_with_fewer_rows_than_parent_panics() {
    let mut parent = parent_3x4();
    let view = parent.view_mut((0, 0), (2, 3));
    // Without the check this view would alias elements outside the 2x3 block.
    let _ = view.reshape_generic(Dyn(3), Dyn(2));
}

#[test]
#[should_panic(expected = "columns are not adjacent in memory")]
fn reshape_view_with_fewer_rows_to_same_shape_panics() {
    // The output stride is typed as the output row count, so even an unchanged shape
    // cannot describe this view.
    let parent = parent_3x4();
    let view = parent.view((1, 1), (2, 2));
    let _ = view.reshape_generic(Dyn(2), Dyn(2));
}

#[test]
fn reshape_view_spanning_all_rows_of_parent() {
    let parent = parent_3x4();

    // Columns 1 and 2 are adjacent in memory because the view spans every row.
    let view = parent.view((0, 1), (3, 2));
    let reshaped = view.reshape_generic(Dyn(2), Dyn(3));
    assert_eq!(
        reshaped,
        DMatrix::from_column_slice(2, 3, &[2, 6, 10, 3, 7, 11])
    );

    let mut parent = parent;
    let view = parent.view_mut((0, 1), (3, 2));
    let mut reshaped = view.reshape_generic(Dyn(6), Dyn(1));
    reshaped[(5, 0)] = -1;
    assert_eq!(parent[(2, 2)], -1);
}

#[test]
fn reshape_single_column_view_with_fewer_rows_than_parent() {
    let parent = parent_3x4();

    // One column is always contiguous, whatever the column stride is.
    let view = parent.view((1, 2), (2, 1));
    let reshaped = view.reshape_generic(Dyn(1), Dyn(2));
    assert_eq!(reshaped, DMatrix::from_column_slice(1, 2, &[7, 11]));

    let empty = parent.view((0, 0), (0, 3));
    let reshaped = empty.reshape_generic(Dyn(0), Dyn(5));
    assert_eq!(reshaped.shape(), (0, 5));
}
