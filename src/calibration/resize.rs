//! `Resize` with linear interpolation or `nearest_mode=ceil`, computed as in ONNX Runtime.
//!
//! With linear interpolation, tract 0.21 extrapolates at the top and left border instead of
//! repeating the outermost value. That makes the activation ranges of segmentation models too
//! wide. It also rejects `pytorch_half_pixel`, which PyTorch writes for older opsets.
//!
//! With `ceil`, tract always takes the next pixel, even if a position is exact. Models at opset 10
//! that shrink an image have that mode after their conversion.

use tract_onnx::model::{optional_inputs, OnnxOpRegister, ParsingContext};
use tract_onnx::pb::NodeProto;
use tract_onnx::tract_hir::internal::*;

/// Name under which tract's own operator stays registered.
const ORIGINAL: &str = "quantize_rs.OriginalResize";

/// Use this operator for `Resize` from opset 11. All other modes stay with tract.
pub(super) fn register(operators: &mut OnnxOpRegister) {
    let original = operators.0["Resize"];
    operators.insert(ORIGINAL, original);
    operators.insert("Resize", build);
}

fn build(
    ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let original = ctx.framework.op_register.0[ORIGINAL];
    let text = |name: &str| {
        let attribute = node.attribute.iter().find(|a| a.name == name);
        attribute.map(|a| &a.s[..])
    };
    let linear = text("mode") == Some(b"linear");
    let ceil =
        matches!(text("mode"), None | Some(b"nearest")) && text("nearest_mode") == Some(b"ceil");
    if !(linear || ceil) || ctx.onnx_operator_set_version < 11 {
        return original(ctx, node);
    }
    let mut node = node.clone();
    let coordinates = match text("coordinate_transformation_mode") {
        Some(b"align_corners") => Coordinates::AlignCorners,
        Some(b"asymmetric") => Coordinates::Asymmetric,
        Some(b"pytorch_half_pixel") => {
            let mut attributes = node.attribute.iter_mut();
            if let Some(a) = attributes.find(|a| a.s == b"pytorch_half_pixel") {
                a.s = b"half_pixel".to_vec();
            }
            Coordinates::PytorchHalfPixel
        }
        // tract returns an error for the others.
        _ => Coordinates::HalfPixel,
    };
    let mut inputs = optional_inputs(&node).skip(2);
    let (scales, sizes) = (inputs.next().flatten(), inputs.next().flatten());
    let (shapes, _) = original(ctx, &node)?;
    let operator = Resize {
        shapes,
        ceil,
        coordinates,
        scales,
        sizes,
    };
    Ok((Box::new(operator), vec![]))
}

#[derive(Clone, Copy, Debug)]
enum Coordinates {
    HalfPixel,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
}

impl Coordinates {
    /// Where the output positions of one axis lie in the input.
    fn positions(self, old: usize, new: usize, scale: f32) -> Vec<f32> {
        let last = old as f32 - 1.0;
        let position = |i: usize| match self {
            Self::AlignCorners | Self::PytorchHalfPixel if new == 1 => 0.0,
            Self::AlignCorners => i as f32 * last / (new as f32 - 1.0),
            Self::Asymmetric => i as f32 / scale,
            Self::HalfPixel | Self::PytorchHalfPixel => (i as f32 + 0.5) / scale - 0.5,
        };
        (0..new).map(|i| position(i).clamp(0.0, last)).collect()
    }
}

#[derive(Clone, Debug)]
struct Resize {
    /// tract's operator, which works out the shapes.
    shapes: Box<dyn InferenceOp>,
    /// Take the next pixel if a position lies between two, instead of interpolating.
    ceil: bool,
    coordinates: Coordinates,
    /// Index of each optional input among the inputs that are present.
    scales: Option<usize>,
    sizes: Option<usize>,
}

impl Op for Resize {
    fn name(&self) -> Cow<'_, str> {
        "Resize".into()
    }

    op_as_typed_op!();
}

impl EvalOp for Resize {
    fn is_stateless(&self) -> bool {
        true
    }

    fn eval(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let mut shape: TVec<usize> = inputs[0].shape().into();
        // PyTorch writes empty scales next to the sizes up to opset 12.
        let given = self.scales.filter(|&scales| inputs[scales].len() > 0);
        let scales: Vec<f32> = match (given, self.sizes) {
            (Some(scales), _) => inputs[scales].as_slice::<f32>()?.to_vec(),
            (None, Some(sizes)) => {
                let sizes = inputs[sizes].cast_to::<i64>()?;
                let sizes = sizes.as_slice::<i64>()?;
                sizes
                    .iter()
                    .zip(&shape)
                    .map(|(&s, &n)| s as f32 / n as f32)
                    .collect()
            }
            (None, None) => bail!("Resize needs scales or sizes"),
        };
        ensure!(scales.len() == shape.len(), "Resize must cover every axis");
        let mut data = inputs[0].as_slice::<f32>()?.to_vec();
        for (axis, &scale) in scales.iter().enumerate().filter(|(_, &s)| s != 1.0) {
            let old = shape[axis];
            // Sizes are whole numbers, so they survive the way through the scale.
            let new = match given {
                Some(_) => (old as f32 * scale) as usize,
                None => (old as f32 * scale).round() as usize,
            };
            let mut positions = self.coordinates.positions(old, new, scale);
            if self.ceil {
                positions.iter_mut().for_each(|p| *p = p.ceil());
            }
            let inner = shape[axis + 1..].iter().product();
            data = interpolate(&data, old, inner, &positions);
            shape[axis] = new;
        }
        Ok(tvec!(Tensor::from_shape(&shape, &data)?.into_tvalue()))
    }
}

/// Interpolate along an axis with `old` elements, each a row of `inner` values.
fn interpolate(data: &[f32], old: usize, inner: usize, positions: &[f32]) -> Vec<f32> {
    if data.is_empty() {
        return vec![]; // One of the sizes is zero.
    }
    let mut result = Vec::with_capacity(data.len() / old * positions.len());
    for block in data.chunks_exact(old * inner) {
        for &position in positions {
            let first = position as usize;
            let second = (first + 1).min(old - 1);
            let weight = position - first as f32;
            let row = |i: usize| &block[i * inner..][..inner];
            let pairs = row(first).iter().zip(row(second));
            result.extend(pairs.map(|(a, b)| a * (1.0 - weight) + b * weight));
        }
    }
    result
}

impl InferenceOp for Resize {
    fn infer_facts(
        &mut self,
        inputs: TVec<&InferenceFact>,
        outputs: TVec<&InferenceFact>,
        observed: TVec<&InferenceFact>,
    ) -> TractResult<(
        TVec<InferenceFact>,
        TVec<InferenceFact>,
        TVec<InferenceFact>,
    )> {
        self.shapes.infer_facts(inputs, outputs, observed)
    }

    as_op!();
    to_typed!();
}

impl TypedOp for Resize {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let shapes = self.shapes.as_typed();
        shapes
            .context("Resize has no typed form")?
            .output_facts(inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::inference::tests::run_node;
    use tract_onnx::pb::{
        attribute_proto::AttributeType, tensor_proto::DataType, AttributeProto, TensorProto,
    };

    /// Resize a 2x2 image. The result must have two equal rows.
    fn resize(mode: &str, coordinates: &str, inputs: &[&str], size: (i64, f32)) -> Vec<f32> {
        let mode = (mode, coordinates, "floor");
        resize_image(13, mode, inputs, size, &[10.0, 20.0, 10.0, 20.0])
    }

    /// Resize an image with two equal rows. `mode` also has the coordinates and the nearest mode.
    fn resize_image(
        opset: i64,
        (mode, coordinates, nearest): (&str, &str, &str),
        inputs: &[&str],
        size: (i64, f32),
        image: &[f32],
    ) -> Vec<f32> {
        let text = |name: &str, s: &str| AttributeProto {
            name: name.into(),
            r#type: AttributeType::String as i32,
            s: s.into(),
            ..Default::default()
        };
        let tensor = |name: &str, dims: Vec<i64>, kind: DataType| TensorProto {
            name: name.into(),
            dims,
            data_type: kind as i32,
            ..Default::default()
        };
        let mut sizes = tensor("sizes", vec![4], DataType::Int64);
        sizes.int64_data = vec![1, 1, 2, size.0];
        let mut scales = tensor("scales", vec![4], DataType::Float);
        scales.float_data = vec![1.0, 1.0, 1.0, size.1];
        let y = run_node(
            opset,
            "Resize",
            inputs,
            vec![
                text("mode", mode),
                text("coordinate_transformation_mode", coordinates),
                text("nearest_mode", nearest),
            ],
            vec![sizes, scales, tensor("empty", vec![0], DataType::Float)],
            Tensor::from_shape(&[1, 1, 2, image.len() / 2], image).unwrap(),
        );
        assert_eq!(y.shape(), [1, 1, 2, size.0 as usize]);
        let (first, second) = y.as_slice::<f32>().unwrap().split_at(size.0 as usize);
        assert_eq!(first, second);
        first.to_vec()
    }

    #[test]
    fn linear_resize_matches_onnx_runtime() {
        let (scales, sizes) = (&["x", "", "scales"], &["x", "", "", "sizes"]);
        for (coordinates, size, expected) in [
            // The outer values are repeated, not extrapolated to 7.5.
            ("half_pixel", (4, 2.0), vec![10.0, 12.5, 17.5, 20.0]),
            ("half_pixel", (1, 0.5), vec![15.0]),
            ("pytorch_half_pixel", (4, 2.0), vec![10.0, 12.5, 17.5, 20.0]),
            ("pytorch_half_pixel", (1, 0.5), vec![10.0]),
            ("align_corners", (3, 1.5), vec![10.0, 15.0, 20.0]),
            ("align_corners", (1, 0.5), vec![10.0]),
            ("asymmetric", (4, 2.0), vec![10.0, 15.0, 20.0, 20.0]),
        ] {
            assert_eq!(resize("linear", coordinates, scales, size), expected);
            let with_sizes = resize("linear", coordinates, sizes, size);
            assert_eq!(with_sizes, expected, "{coordinates}");
        }
    }

    #[test]
    fn an_empty_image_stays_empty() {
        for shape in [[1, 1, 0, 2], [1, 1, 2, 0]] {
            let scales = TensorProto {
                name: "scales".into(),
                dims: vec![4],
                data_type: DataType::Float as i32,
                float_data: vec![1.0, 1.0, 2.0, 2.0],
                ..Default::default()
            };
            let mode = AttributeProto {
                name: "mode".into(),
                r#type: AttributeType::String as i32,
                s: "linear".into(),
                ..Default::default()
            };
            let x = Tensor::zero::<f32>(&shape).unwrap();
            let y = run_node(
                13,
                "Resize",
                &["x", "", "scales"],
                vec![mode],
                vec![scales],
                x,
            );
            assert_eq!(y.shape(), shape.map(|n| if n == 2 { 4 } else { n }));
        }
    }

    #[test]
    fn empty_scales_leave_the_size_to_the_sizes() {
        let inputs = &["x", "empty", "empty", "sizes"];
        let expected = [10.0, 10.0, 20.0, 20.0];
        assert_eq!(resize("nearest", "asymmetric", inputs, (4, 0.0)), expected);
        let expected = [10.0, 12.5, 17.5, 20.0];
        assert_eq!(resize("linear", "half_pixel", inputs, (4, 0.0)), expected);
        // Until opset 12, these inputs could not be omitted.
        for opset in [11, 12] {
            let mode = ("linear", "half_pixel", "floor");
            let image = [10.0, 20.0, 10.0, 20.0];
            let y = resize_image(opset, mode, inputs, (4, 0.0), &image);
            assert_eq!(y, expected, "opset {opset}");
        }
    }

    #[test]
    fn nearest_with_ceil_takes_the_next_pixel_only_between_two() {
        let inputs = &["x", "", "scales"];
        let row = [1.0, 2.0, 3.0, 4.0, 5.0];
        let image = [row, row].concat();
        for (coordinates, size, expected) in [
            // Opset 10 shrinks images like this. Positions 0, 2 and 0, 1.67, 3.33.
            ("asymmetric", (2, 0.5), vec![1.0, 3.0]),
            ("asymmetric", (3, 0.6), vec![1.0, 3.0, 5.0]),
            // Positions 0.5, 2.5 and, when it grows, -0.25, 0.25, 0.75 to 4.25.
            ("half_pixel", (2, 0.5), vec![2.0, 4.0]),
            (
                "half_pixel",
                (10, 2.0),
                vec![1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0],
            ),
        ] {
            let mode = ("nearest", coordinates, "ceil");
            let y = resize_image(13, mode, inputs, size, &image);
            assert_eq!(y, expected, "{coordinates} {size:?}");
        }
    }
}
