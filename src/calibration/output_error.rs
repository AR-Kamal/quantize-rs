//! How far the outputs of a quantized model are from those of its FP32 source.

use super::inference::{decode_tract_model, Source};
use super::CalibrationDataset;
use crate::errors::{QuantizeError, Result};
use rayon::prelude::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use tract_onnx::prelude::*;

/// Samples used for the comparison, evenly spread over the dataset.
const MAX_SAMPLES: usize = 32;

/// The FP32 model and the samples on which quantized versions are compared with it.
pub(super) struct Reference<'a> {
    model: TypedSimplePlan<TypedModel>,
    samples: Vec<&'a [f32]>,
    shape: Vec<usize>,
}

impl<'a> Reference<'a> {
    pub(super) fn new(source: &Source, dataset: &'a CalibrationDataset) -> Result<Self> {
        let count = dataset.len().min(MAX_SAMPLES);
        let samples = (0..count).map(|i| &dataset.samples[i * dataset.len() / count][..]);
        let reference = Self {
            model: guard("FP32", || source.load().and_then(prepare))?,
            samples: samples.collect(),
            shape: [&[1], &dataset.shape[..]].concat(),
        };
        // Until now, only the operators up to the last Conv had to run. If tract panics at a later
        // one, this reports it once and not for every method and sample.
        reference.expected(reference.samples[0])?;
        Ok(reference)
    }

    /// Mean of `|actual - expected| / |expected|` (L2 norms, at most 1) over all samples and FP32
    /// outputs of an encoded model.
    pub(super) fn output_error(&self, model: Vec<u8>) -> Result<f64> {
        let load = || decode_tract_model(model, &self.shape).and_then(prepare);
        let model = guard("quantized", load)?;
        let compare = |sample: &&[f32]| {
            let expected = self.expected(sample)?;
            let differences = guard("quantized", || {
                let actual = model.run(tvec!(self.input(sample)?))?;
                relative_differences(&expected, &actual)
            })?;
            Ok((expected.iter().any(has_values), differences))
        };
        let samples = self.samples.par_iter().map(compare);
        let samples: Vec<(bool, Vec<f64>)> = samples.collect::<Result<_>>()?;
        if !samples.iter().any(|(has_values, _)| *has_values) {
            return Err(QuantizeError::Calibration {
                reason: "the FP32 model has no nonzero FP32 output to compare with".into(),
            });
        }
        let differences: Vec<f64> = samples.into_iter().flat_map(|(_, d)| d).collect();
        let error = differences.iter().sum::<f64>() / differences.len() as f64;
        if !error.is_finite() {
            return Err(QuantizeError::Calibration {
                reason: "the model outputs are not finite".into(),
            });
        }
        Ok(error)
    }

    fn input(&self, sample: &[f32]) -> TractResult<TValue> {
        Ok(Tensor::from_shape(&self.shape, sample)?.into_tvalue())
    }

    /// Outputs of the FP32 model.
    fn expected(&self, sample: &[f32]) -> Result<TVec<TValue>> {
        guard("FP32", || self.model.run(tvec!(self.input(sample)?)))
    }
}

fn prepare(model: InferenceModel) -> TractResult<TypedSimplePlan<TypedModel>> {
    model.into_optimized()?.into_runnable()
}

/// Name the model in an error, and turn a panic into one. tract 0.21 panics at some operators that
/// it cannot compute.
fn guard<T>(model: &str, run: impl FnOnce() -> TractResult<T>) -> Result<T> {
    let result = catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|panic| {
        let text = panic.downcast_ref::<String>().map(String::as_str);
        let text = text.or_else(|| panic.downcast_ref::<&str>().copied());
        Err(TractError::msg(text.unwrap_or("panic").to_string()))
    });
    result.map_err(|error| QuantizeError::Calibration {
        reason: format!("tract could not run the {model} model: {error:#}"),
    })
}

/// Whether this is an FP32 output with a value other than zero.
fn has_values(output: &TValue) -> bool {
    let values = output.to_array_view::<f32>();
    values.is_ok_and(|values| values.iter().any(|value| *value != 0.0))
}

/// `|actual - expected| / |expected|`, but at most 1, for each FP32 output that is not zero
/// everywhere.
///
/// Without the limit, an output that should be almost empty, such as a mask without an object,
/// could outweigh all others.
///
/// The number of rows can depend on the values, as in a detector that returns the boxes it found.
/// A value that only one of the models returns then counts as zero in the other. If only the
/// quantized model finds something, the difference is 1.
fn relative_differences(expected: &[TValue], actual: &[TValue]) -> TractResult<Vec<f64>> {
    let mut differences = Vec::new();
    for (expected, actual) in expected.iter().zip(actual) {
        if expected.datum_type() != f32::datum_type() {
            continue;
        }
        let (expected, actual) = (
            expected.to_array_view::<f32>()?,
            actual.to_array_view::<f32>()?,
        );
        let same_shape = expected.shape() == actual.shape();
        let distance = |e: &f32, a: &f32| (f64::from(*a) - f64::from(*e)).powi(2);
        let norm: f64 = expected.iter().map(|e| f64::from(*e).powi(2)).sum();
        let difference: f64 = if same_shape {
            let pairs = expected.iter().zip(&actual);
            pairs.map(|(e, a)| distance(e, a)).sum()
        } else if expected.ndim() == actual.ndim() {
            let values = expected.indexed_iter();
            let lost_or_changed = values.map(|(at, e)| distance(e, actual.get(at).unwrap_or(&0.0)));
            let values = actual.indexed_iter();
            let added = values.filter(|(at, _)| expected.get(at.clone()).is_none());
            lost_or_changed.sum::<f64>() + added.map(|(_, a)| distance(&0.0, a)).sum::<f64>()
        } else {
            norm
        };
        if norm > 0.0 {
            let error = (difference / norm).sqrt();
            // Unlike `min`, this keeps NaN, which rules the method out.
            differences.push(if error > 1.0 { 1.0 } else { error });
        } else if !same_shape {
            differences.push(1.0);
        }
    }
    Ok(differences)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_nonzero_fp32_output_counts_once() {
        let expected = [
            tensor1(&[3.0f32, 4.0]).into_tvalue(),
            tensor1(&[300.0f32, 400.0]).into_tvalue(),
            tensor1(&[0.0f32, 0.0]).into_tvalue(),
            tensor1(&[7i64]).into_tvalue(),
        ];
        let actual = [
            tensor1(&[3.0f32, 5.0]).into_tvalue(),
            tensor1(&[300.0f32, 350.0]).into_tvalue(),
            tensor1(&[1.0f32, 0.0]).into_tvalue(),
            tensor1(&[8i64]).into_tvalue(),
        ];
        assert_eq!(
            relative_differences(&expected, &actual).unwrap(),
            [0.2, 0.1]
        );
    }

    #[test]
    fn rows_that_only_one_model_returns_are_errors() {
        let boxes = |rows: &[[f32; 2]]| tensor2(rows).into_tvalue();
        let error = |expected: TValue, actual: TValue| {
            relative_differences(&[expected], &[actual]).unwrap()
        };
        let one = boxes(&[[3.0, 4.0]]);
        let lost = error(boxes(&[[3.0, 4.0], [0.0, 12.0]]), one.clone());
        assert_eq!(lost, [12.0 / 13.0]);
        let added = error(one.clone(), boxes(&[[3.0, 4.0], [1.0, 0.0]]));
        assert_eq!(added, [0.2]);
        // Values are compared by position, not in the order in which they are stored.
        let first_column = tensor2(&[[3.0f32], [4.0]]).into_tvalue();
        assert_eq!(error(boxes(&[[3.0, 0.0], [4.0, 0.0]]), first_column), [0.0]);
        let none = Tensor::zero::<f32>(&[0, 2]).unwrap().into_tvalue();
        assert_eq!(error(one.clone(), none.clone()), [1.0]);
        assert_eq!(error(none.clone(), one.clone()), [1.0]);
        assert_eq!(error(none.clone(), none), [0.0; 0]);
        assert_eq!(error(one, tensor1(&[3.0f32, 4.0]).into_tvalue()), [1.0]);
    }

    #[test]
    fn an_output_counts_at_most_once_its_own_size() {
        // The first one should be almost empty. NaN must not look like a comparison.
        let expected = [&[1e-6f32, 0.0], &[3.0, 4.0]].map(|v| tensor1(v).into_tvalue());
        let actual = [&[1e-3f32, 0.0], &[f32::NAN, 4.0]].map(|v| tensor1(v).into_tvalue());
        let differences = relative_differences(&expected, &actual).unwrap();
        assert_eq!(differences[0], 1.0);
        assert!(differences[1].is_nan());
    }
}
