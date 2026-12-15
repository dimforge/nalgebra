use std::fs;
use std::path::Path;

use crate::RealField;
use crate::sparse::CsMatrix;
use pest::Parser;

#[derive(Parser)]
#[grammar = "io/matrix_market.pest"]
struct MatrixMarketParser;

// TODO: return an Error instead of an Option.
/// Parses a Matrix Market file at the given path, and returns the corresponding sparse matrix.
pub fn cs_matrix_from_matrix_market<T: RealField, P: AsRef<Path>>(path: P) -> Option<CsMatrix<T>> {
    let file = fs::read_to_string(path).ok()?;
    cs_matrix_from_matrix_market_str(&file)
}

// TODO: return an Error instead of an Option.
/// Parses a Matrix Market file described by the given string, and returns the corresponding sparse matrix.
pub fn cs_matrix_from_matrix_market_str<T: RealField>(data: &str) -> Option<CsMatrix<T>> {
    let file = MatrixMarketParser::parse(Rule::Document, data)
        .ok()?
        .next()?;
    let mut shape = (0, 0, 0);
    let mut rows: Vec<usize> = Vec::new();
    let mut cols: Vec<usize> = Vec::new();
    let mut data: Vec<T> = Vec::new();

    for line in file.into_inner() {
        match line.as_rule() {
            Rule::Header => {}
            Rule::Shape => {
                let mut inner = line.into_inner();
                shape.0 = inner.next()?.as_str().parse::<usize>().ok()?;
                shape.1 = inner.next()?.as_str().parse::<usize>().ok()?;
                shape.2 = inner.next()?.as_str().parse::<usize>().ok()?;
            }
            Rule::Entry => {
                let mut inner = line.into_inner();
                // NOTE: indices are 1-based and must lie within the shape.
                let row = inner
                    .next()?
                    .as_str()
                    .parse::<usize>()
                    .ok()?
                    .checked_sub(1)?;
                let col = inner
                    .next()?
                    .as_str()
                    .parse::<usize>()
                    .ok()?
                    .checked_sub(1)?;
                if row >= shape.0 || col >= shape.1 {
                    return None;
                }
                rows.push(row);
                cols.push(col);
                data.push(crate::convert(inner.next()?.as_str().parse::<f64>().ok()?));
            }
            _ => return None, // TODO: return an Err instead.
        }
    }

    Some(CsMatrix::from_triplet(
        shape.0, shape.1, &rows, &cols, &data,
    ))
}

#[cfg(test)]
mod tests {
    use super::cs_matrix_from_matrix_market_str;
    use crate::DMatrix;

    #[test]
    fn parses_tab_separated_entries() {
        let data = "%%MatrixMarket matrix coordinate real general\n\
                    2\t2\t2\n\
                    1\t1\t.45\n\
                    2\t2\t-3.0\n";
        let mat: DMatrix<f64> = cs_matrix_from_matrix_market_str(data)
            .expect("tab-separated Matrix Market data should parse")
            .into();
        assert_eq!(mat, DMatrix::from_row_slice(2, 2, &[0.45, 0.0, 0.0, -3.0]));
    }

    #[test]
    fn rejects_malformed_input_instead_of_panicking() {
        // Not Matrix Market data at all.
        assert!(cs_matrix_from_matrix_market_str::<f64>("not a matrix\n").is_none());
        // Indices are 1-based, so 0 is invalid.
        assert!(
            cs_matrix_from_matrix_market_str::<f64>(
                "%%MatrixMarket matrix coordinate real general\n2 2 1\n0 1 3.0\n"
            )
            .is_none()
        );
        // Index past the declared shape.
        assert!(
            cs_matrix_from_matrix_market_str::<f64>(
                "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 3.0\n"
            )
            .is_none()
        );
        assert!(
            cs_matrix_from_matrix_market_str::<f64>(
                "%%MatrixMarket matrix coordinate real general\n2 2 1\n1 3 3.0\n"
            )
            .is_none()
        );
        // Trailing garbage after the last entry.
        assert!(
            cs_matrix_from_matrix_market_str::<f64>(
                "%%MatrixMarket matrix coordinate real general\n2 2 1\n1 1 3.0\ngarbage\n"
            )
            .is_none()
        );
    }

    #[test]
    fn parses_crlf_and_space_separated_entries() {
        let data = "%%MatrixMarket matrix coordinate real general\r\n2 2 1\r\n1 2 3.0\r\n";
        let mat: DMatrix<f64> = cs_matrix_from_matrix_market_str(data)
            .expect("CRLF Matrix Market data should parse")
            .into();
        assert_eq!(mat, DMatrix::from_row_slice(2, 2, &[0.0, 3.0, 0.0, 0.0]));
    }
}
