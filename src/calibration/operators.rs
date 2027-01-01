//! Operators besides `Resize` that tract 0.21 gets wrong.

use tract_onnx::model::{OnnxOpRegister, ParsingContext};
use tract_onnx::pb::NodeProto;
use tract_onnx::tract_hir::internal::*;
use tract_onnx::tract_hir::ops::array::GatherNd;
use tract_onnx::tract_hir::ops::quant::DequantizeLinearF32;

/// Name under which tract's own operator stays registered.
const ORIGINAL: &str = "quantize_rs.OriginalDequantizeLinear";

pub(super) fn register(operators: &mut OnnxOpRegister) {
    let original = operators.0["DequantizeLinear"];
    operators.insert(ORIGINAL, original);
    operators.insert("DequantizeLinear", dequantize_linear);
    operators.insert("GatherND", gather_nd);
}

fn dequantize_linear(
    ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let (original, inputs) = ctx.framework.op_register.0[ORIGINAL](ctx, node)?;
    Ok((Box::new(DequantizeLinear(original)), inputs))
}

fn gather_nd(
    _: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let batch_dims = node.attribute.iter().find(|a| a.name == "batch_dims");
    let batch_dims = batch_dims.map_or(0, |a| a.i as usize);
    Ok((Box::new(GatherNdRules(GatherNd::new(batch_dims))), vec![]))
}

/// tract's operator, which becomes a [`Dequantize`].
#[derive(Clone, Debug)]
struct DequantizeLinear(Box<dyn InferenceOp>);

impl Op for DequantizeLinear {
    fn name(&self) -> Cow<'_, str> {
        self.0.name()
    }

    not_a_typed_op!();
}

impl EvalOp for DequantizeLinear {
    fn is_stateless(&self) -> bool {
        self.0.is_stateless()
    }

    fn eval(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.0.eval(inputs)
    }
}

impl InferenceOp for DequantizeLinear {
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
        self.0.infer_facts(inputs, outputs, observed)
    }

    fn to_typed(
        &self,
        source: &InferenceModel,
        node: &InferenceNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
    ) -> TractResult<TVec<OutletId>> {
        let outputs = self.0.to_typed(source, node, target, mapping)?;
        let node = target.node_mut(outputs[0].node);
        if let Some(operator) = node.op_as::<DequantizeLinearF32>().cloned() {
            node.op = Box::new(Dequantize(operator));
        }
        Ok(outputs)
    }

    as_op!();
}

/// `DequantizeLinear` that stays a separate step.
///
/// tract replaces the operators from here to the next QuantizeLinear by a table with one entry
/// for each integer if it considers all of them element-wise. That is wrong for Softmax, whose
/// result for a single value is always 1.
#[derive(Clone, Debug)]
struct Dequantize(DequantizeLinearF32);

impl Op for Dequantize {
    fn name(&self) -> Cow<'_, str> {
        "Dequantize".into()
    }

    op_as_typed_op!();
}

impl EvalOp for Dequantize {
    fn is_stateless(&self) -> bool {
        true
    }

    fn eval(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.0.eval(inputs)
    }
}

impl TypedOp for Dequantize {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        self.0.output_facts(inputs)
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        self.0.axes_mapping(inputs, outputs)
    }

    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        self.0.change_axes(model, node, io, change)
    }

    as_op!();
}

/// tract's `GatherND` with another shape rule.
///
/// The original confuses the two inputs. If an index has more entries than the indices have
/// dimensions, it counts down from zero and fills the memory.
#[derive(Clone, Debug)]
struct GatherNdRules(GatherNd);

impl Op for GatherNdRules {
    fn name(&self) -> Cow<'_, str> {
        self.0.name()
    }

    not_a_typed_op!();
}

impl EvalOp for GatherNdRules {
    fn is_stateless(&self) -> bool {
        true
    }

    fn eval(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.0.eval(inputs)
    }
}

impl InferenceRulesOp for GatherNdRules {
    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, 2)?;
        check_output_arity(outputs, 1)?;
        let (data, indices, output) = (&inputs[0], &inputs[1], &outputs[0]);
        s.equals(&output.datum_type, &data.datum_type)?;
        s.given_2(&data.rank, &indices.rank, move |s, data_rank, rank| {
            // The last axis of the indices holds the position of one entry in the data.
            let last = rank as usize - 1;
            for axis in 0..last {
                s.equals(&output.shape[axis], &indices.shape[axis])?;
            }
            s.given(&indices.shape[last], move |s, length| {
                let Ok(length) = length.to_usize() else {
                    return Ok(());
                };
                let rest = self.0.batch_dims + length..data_rank as usize;
                s.equals(&output.rank, (last + rest.len()) as i64)?;
                for (axis, from) in rest.enumerate() {
                    s.equals(&output.shape[last + axis], &data.shape[from])?;
                }
                Ok(())
            })
        })
    }

    fn to_typed(
        &self,
        _source: &InferenceModel,
        node: &InferenceNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
    ) -> TractResult<TVec<OutletId>> {
        let inputs: TVec<_> = node.inputs.iter().map(|input| mapping[input]).collect();
        target.wire_node(&node.name, self.0.clone(), &inputs)
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use crate::calibration::inference::tests::{int, node, run_node, run_nodes};
    use tract_onnx::pb::{tensor_proto::DataType, TensorProto};
    use tract_onnx::prelude::*;

    #[test]
    fn softmax_between_quantized_tensors_compares_all_channels() {
        let float = |name: &str, value: f32| TensorProto {
            name: name.into(),
            data_type: DataType::Float as i32,
            float_data: vec![value],
            ..Default::default()
        };
        let zero = TensorProto {
            name: "zero".into(),
            data_type: DataType::Uint8 as i32,
            int32_data: vec![0],
            ..Default::default()
        };
        // The second value is ln 3.
        let x = Tensor::from_shape(&[1, 2, 1, 1], &[0f32, 1.0986]).unwrap();
        for (operator, expected) in [("Softmax", [0.25, 0.75]), ("Sigmoid", [0.5, 0.75])] {
            let attributes = match operator {
                "Softmax" => vec![int("axis", 1)],
                _ => vec![],
            };
            let nodes = vec![
                node("QuantizeLinear", &["x", "step", "zero"], "q", vec![]),
                node("DequantizeLinear", &["q", "step", "zero"], "d", vec![]),
                node(operator, &["d"], "s", attributes),
                node("QuantizeLinear", &["s", "step", "zero"], "r", vec![]),
                node("DequantizeLinear", &["r", "step", "zero"], "y", vec![]),
            ];
            let y = run_nodes(
                13,
                nodes,
                vec![float("step", 0.005), zero.clone()],
                x.clone(),
            );
            for (y, expected) in y.as_slice::<f32>().unwrap().iter().zip(expected) {
                assert!(
                    (y - expected).abs() < 0.005,
                    "{operator}: {y}, not {expected}"
                );
            }
        }
    }

    #[test]
    fn gather_nd_accepts_indices_with_more_entries_than_dimensions() {
        let x = Tensor::from_shape(&[1, 2, 1, 2], &[1f32, 2.0, 3.0, 4.0]).unwrap();
        for (batch_dims, dims, values, shape, expected) in [
            (
                0,
                vec![2, 4],
                vec![0, 0, 0, 1, 0, 1, 0, 0],
                vec![2],
                vec![2.0, 3.0],
            ),
            (
                0,
                vec![1, 1, 2],
                vec![0, 1],
                vec![1, 1, 1, 2],
                vec![3.0, 4.0],
            ),
            (1, vec![1, 1, 3], vec![1, 0, 1], vec![1, 1], vec![4.0]),
        ] {
            let indices = TensorProto {
                name: "indices".into(),
                dims,
                data_type: DataType::Int64 as i32,
                int64_data: values,
                ..Default::default()
            };
            let attributes = vec![int("batch_dims", batch_dims)];
            let y = run_node(
                13,
                "GatherND",
                &["x", "indices"],
                attributes,
                vec![indices],
                x.clone(),
            );
            assert_eq!(
                (y.shape(), y.as_slice::<f32>().unwrap()),
                (&shape[..], &expected[..])
            );
        }
    }
}
