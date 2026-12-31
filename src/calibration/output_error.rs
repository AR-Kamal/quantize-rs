//! How far the outputs of a quantized model are from those of its FP32 source.

use super::inference::{decode_tract_model, load_tract_model};
use super::CalibrationDataset;
use crate::errors::{QuantizeError, Result};
use rayon::prelude::*;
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
    pub(super) fn new(path: &str, dataset: &'a CalibrationDataset) -> Result<Self> {
        let count = dataset.len().min(MAX_SAMPLES);
        let samples = (0..count).map(|i| &dataset.samples[i * dataset.len() / count][..]);
        Ok(Self {
            model: load_tract_model(path).and_then(prepare).map_err(failure)?,
            samples: samples.collect(),
            shape: [&[1], &dataset.shape[..]].concat(),
        })
    }

    /// Mean of `|actual - expected| / |expected|` (L2 norms) over all samples and FP32 outputs
    /// of an encoded model.
    pub(super) fn output_error(&self, model: Vec<u8>) -> Result<f64> {
        let model = decode_tract_model(model)
            .and_then(prepare)
            .map_err(failure)?;
        let differences: Vec<Vec<f64>> = self
            .samples
            .par_iter()
            .map(|sample| {
                let input = Tensor::from_shape(&self.shape, sample)?.into_tvalue();
                let expected = self.model.run(tvec!(input.clone()))?;
                relative_differences(&expected, &model.run(tvec!(input))?)
            })
            .collect::<TractResult<_>>()
            .map_err(failure)?;
        let differences = differences.concat();
        if differences.is_empty() {
            return Err(QuantizeError::Calibration {
                reason: "the FP32 model has no nonzero FP32 output to compare with".into(),
            });
        }
        Ok(differences.iter().sum::<f64>() / differences.len() as f64)
    }
}

fn prepare(model: InferenceModel) -> TractResult<TypedSimplePlan<TypedModel>> {
    model.into_optimized()?.into_runnable()
}

fn failure(error: TractError) -> QuantizeError {
    QuantizeError::Calibration {
        reason: format!("tract could not compare the outputs: {error:#}"),
    }
}

/// `|actual - expected| / |expected|` for each FP32 output that is not zero everywhere.
fn relative_differences(expected: &[TValue], actual: &[TValue]) -> TractResult<Vec<f64>> {
    let mut differences = Vec::new();
    for (expected, actual) in expected.iter().zip(actual) {
        if expected.datum_type() != f32::datum_type() {
            continue;
        }
        let (expected, actual) = (expected.to_array_view()?, actual.to_array_view()?);
        let (mut difference, mut norm) = (0.0, 0.0);
        for (e, a) in expected.iter().zip(&actual) {
            let (e, a): (&f32, &f32) = (e, a);
            difference += (f64::from(*a) - f64::from(*e)).powi(2);
            norm += f64::from(*e).powi(2);
        }
        if norm > 0.0 {
            differences.push((difference / norm).sqrt());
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
}
