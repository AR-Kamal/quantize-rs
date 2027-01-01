use anyhow::Result;
use clap::{Parser, Subcommand};
use colored::*;
use std::collections::HashMap;

mod cli;

use cli::commands;

/// Minimal stderr logger for the CLI.  Library code emits warnings through the
/// `log` facade (so library / Python embedders can route or suppress them); the
/// binary installs this so those warnings still reach the terminal as
/// `warning: …` / `error: …` lines, matching the previous behaviour.
///
/// Warnings of tract itself are left out: calibration loads the model several times, and
/// quantize-rs reports once what matters.
struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        let from_tract = metadata.target().starts_with("tract");
        metadata.level()
            <= if from_tract {
                log::Level::Error
            } else {
                log::Level::Warn
            }
    }
    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            let label = if record.level() == log::Level::Error {
                "error"
            } else {
                "warning"
            };
            eprintln!("{label}: {}", record.args());
        }
    }
    fn flush(&self) {}
}

static LOGGER: StderrLogger = StderrLogger;

fn parse_bits(s: &str) -> Result<u8, String> {
    let bits: u8 = s
        .parse()
        .map_err(|_| format!("'{}' is not a valid number", s))?;
    if bits == 4 || bits == 8 {
        Ok(bits)
    } else {
        Err(format!("bits must be 4 or 8, got {}", bits))
    }
}

/// Validate the calibration method at parse time.
///
/// Delegates to the library's [`CalibrationMethod`] parser so the CLI accepts
/// exactly what the calibration pipeline does — including the documented
/// `percentile:NN` form (e.g. `percentile:95`) — and the two can never drift
/// apart.  The original string is passed through on success; `commands::calibrate`
/// re-parses it into a `CalibrationMethod`.
#[cfg(feature = "calibration")]
fn parse_calibration_method(s: &str) -> Result<String, String> {
    use quantize_rs::calibration::methods::CalibrationMethod;
    use std::str::FromStr;
    CalibrationMethod::from_str(s)
        .map(|_| s.to_string())
        .map_err(|e| e.to_string())
}

/// [`parse_calibration_method`] for Conv calibration, which can also choose the method itself.
#[cfg(feature = "calibration")]
fn parse_conv_calibration_method(s: &str) -> Result<String, String> {
    if s.eq_ignore_ascii_case("auto") {
        Ok("auto".into())
    } else {
        parse_calibration_method(s)
    }
}

/// Parse the `--format` flag value.  Case-insensitive accepts `human` or `json`.
fn parse_output_format(s: &str) -> Result<String, String> {
    match s.to_lowercase().as_str() {
        "human" | "json" => Ok(s.to_lowercase()),
        _ => Err(format!("format must be 'human' or 'json', got '{}'", s)),
    }
}

/// Parse a single `NAME=BITS` layer-bits override (e.g. `conv1.weight=4`).
fn parse_layer_bits(s: &str) -> Result<(String, u8), String> {
    let (name, bits_str) = s
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=BITS (e.g. conv1.weight=4), got '{}'", s))?;
    if name.is_empty() {
        return Err("layer name must not be empty".into());
    }
    let bits: u8 = bits_str
        .parse()
        .map_err(|_| format!("'{}' is not a valid bit width", bits_str))?;
    if bits != 4 && bits != 8 {
        return Err(format!("bits must be 4 or 8, got {}", bits));
    }
    Ok((name.to_string(), bits))
}

/// Collect `--layer-bits NAME=BITS` pairs into a map, warning on stderr when the
/// same layer is given conflicting bit widths (the last value wins).
fn collect_layer_bits(pairs: Vec<(String, u8)>) -> HashMap<String, u8> {
    let mut map = HashMap::new();
    for (name, bits) in pairs {
        if let Some(prev) = map.insert(name.clone(), bits) {
            if prev != bits {
                log::warn!(
                    "--layer-bits '{}' given more than once with different widths; \
                     using {} (ignoring {})",
                    name,
                    bits,
                    prev
                );
            }
        }
    }
    map
}

#[derive(Parser)]
#[command(
    name = "quantize-rs",
    version,
    about = "Neural network quantization toolkit",
    long_about = "Convert ONNX weights to INT8/INT4 QDQ. Restricted Conv and experimental matrix \
                  calibration commands also insert activation QDQ. Model size, accuracy and runtime \
                  acceleration depend on the model and deployment runtime."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Quantize {
        #[arg(value_name = "MODEL")]
        input: String,

        #[arg(short, long, default_value = "model_quantized.onnx")]
        output: String,

        #[arg(short, long, default_value = "8", value_parser = parse_bits)]
        bits: u8,

        /// Per-channel weights: Conv axis 0, MatMul last weight dimension,
        /// Gemm axis 1 (axis 0 when transB=1).
        #[arg(long)]
        per_channel: bool,

        /// Layer names to exclude from quantization (may be specified multiple times).
        #[arg(long = "exclude", value_name = "LAYER")]
        excluded_layers: Vec<String>,

        /// Skip tensors with fewer than this many elements (leave them in FP32).
        #[arg(long, default_value = "0")]
        min_elements: usize,

        /// Per-layer bit-width override (may be specified multiple times).
        /// Format: LAYER=BITS, e.g. --layer-bits conv1.weight=4
        #[arg(long = "layer-bits", value_name = "LAYER=BITS", value_parser = parse_layer_bits)]
        layer_bits: Vec<(String, u8)>,

        /// Store INT4 weights as native ONNX `DataType::Int4` (opset 21)
        /// instead of widening to INT8.  Gives true 8× compression but
        /// requires an ONNX runtime with opset 21 support.  Has no effect
        /// on INT8-only models.
        #[arg(long = "native-int4")]
        native_int4: bool,

        /// Use symmetric quantization (zero_point == 0).  Required by most
        /// ONNX Runtime / TensorRT INT8 matmul kernels for per-channel
        /// weight quantization.
        #[arg(long = "symmetric")]
        symmetric: bool,
    },

    Batch {
        #[arg(value_name = "MODELS", required = true)]
        inputs: Vec<String>,

        #[arg(short, long, required = true)]
        output: String,

        #[arg(short, long, default_value = "8", value_parser = parse_bits)]
        bits: u8,

        /// Per-channel weights: Conv axis 0, MatMul last weight dimension,
        /// Gemm axis 1 (axis 0 when transB=1).
        #[arg(long)]
        per_channel: bool,

        #[arg(long)]
        skip_existing: bool,

        #[arg(long)]
        continue_on_error: bool,

        /// Layer names to exclude from quantization (may be specified multiple times).
        #[arg(long = "exclude", value_name = "LAYER")]
        excluded_layers: Vec<String>,

        /// Skip tensors with fewer than this many elements (leave them in FP32).
        #[arg(long, default_value = "0")]
        min_elements: usize,

        /// Per-layer bit-width override (may be specified multiple times).
        /// Format: LAYER=BITS, e.g. --layer-bits conv1.weight=4
        #[arg(long = "layer-bits", value_name = "LAYER=BITS", value_parser = parse_layer_bits)]
        layer_bits: Vec<(String, u8)>,

        /// Store INT4 weights as native ONNX `DataType::Int4` (opset 21).
        #[arg(long = "native-int4")]
        native_int4: bool,

        /// Use symmetric quantization (zero_point == 0).
        #[arg(long = "symmetric")]
        symmetric: bool,

        /// Number of models to quantize in parallel.  `1` (default) preserves
        /// the current serial behaviour; higher values run multiple files
        /// concurrently at the cost of interleaved progress output.
        #[arg(long, default_value = "1")]
        jobs: usize,
    },

    Validate {
        #[arg(value_name = "ORIGINAL")]
        original: String,

        #[arg(value_name = "QUANTIZED")]
        quantized: String,

        #[arg(long)]
        detailed: bool,

        /// Output format: `human` (default) or `json`.
        #[arg(long, default_value = "human", value_parser = parse_output_format)]
        format: String,
    },

    Info {
        #[arg(value_name = "MODEL")]
        input: String,

        /// Output format: `human` (default) or `json`.
        #[arg(long, default_value = "human", value_parser = parse_output_format)]
        format: String,
    },

    Benchmark {
        #[arg(value_name = "ORIGINAL")]
        original: String,

        #[arg(value_name = "QUANTIZED")]
        quantized: String,

        /// Output format: `human` (default) or `json`.
        #[arg(long, default_value = "human", value_parser = parse_output_format)]
        format: String,
    },

    Config {
        #[arg(value_name = "CONFIG")]
        config_file: String,

        #[arg(long)]
        dry_run: bool,
    },

    /// Experimental MatMul/Gemm activation QDQ for one fixed FP32 [1, K] input.
    #[cfg(feature = "calibration")]
    CalibrateMatrix {
        #[arg(value_name = "MODEL")]
        input: String,
        /// Representative FP32 samples, NPY shape [samples, K].
        #[arg(long)]
        data: String,
        #[arg(short, long, default_value = "matrix_calibrated.onnx")]
        output: String,
        #[arg(long, default_value = "minmax", value_parser = parse_calibration_method)]
        method: String,
        #[arg(long = "exclude", value_name = "WEIGHT")]
        excluded_layers: Vec<String>,
        #[arg(long, default_value = "0")]
        min_elements: usize,
    },

    #[cfg(feature = "calibration")]
    /// Static INT8 Conv activation QDQ; requires representative data and one FP32 NCHW input.
    Calibrate {
        #[arg(value_name = "MODEL")]
        input: String,

        #[arg(long, value_name = "DATA")]
        data: String,

        #[arg(short, long, default_value = "model_calibrated.onnx")]
        output: String,

        #[arg(short, long, default_value = "8", value_parser = parse_bits)]
        bits: u8,

        /// Use one weight scale per Conv output channel (default; kept for existing scripts).
        #[arg(long, conflicts_with = "per_tensor")]
        per_channel: bool,

        /// Use one scale per Conv weight tensor; usually slower. Keeps BatchNormalization nodes.
        #[arg(long)]
        per_tensor: bool,

        /// Activation range: auto, minmax, percentile[:NN] (99.9 if omitted), entropy or mse.
        /// auto compares several methods and keeps the one whose outputs are closest to FP32.
        #[arg(long, default_value = "auto", value_parser = parse_conv_calibration_method)]
        method: String,

        /// Integer type of activations; uint8 is usually faster on x64 CPUs.
        #[arg(long, default_value = "uint8", value_parser = ["uint8", "int8"])]
        activation_type: String,

        /// Keep BatchNormalization nodes instead of merging them into Conv.
        #[arg(long)]
        no_fold_batch_norm: bool,

        /// Layer names to exclude from quantization (may be specified multiple times).
        #[arg(long = "exclude", value_name = "LAYER")]
        excluded_layers: Vec<String>,

        /// Skip tensors with fewer than this many elements (leave them in FP32).
        #[arg(long, default_value = "0")]
        min_elements: usize,

        /// Per-layer bit-width override (may be specified multiple times).
        /// Only LAYER=8 is supported by static calibration.
        #[arg(long = "layer-bits", value_name = "LAYER=BITS", value_parser = parse_layer_bits)]
        layer_bits: Vec<(String, u8)>,

        /// Retained for compatibility; rejected by static INT8 calibration.
        #[arg(long = "native-int4")]
        native_int4: bool,

        /// Use symmetric weights (zero_point == 0). Only changes --per-tensor; per-channel
        /// weights are always symmetric.
        #[arg(long = "symmetric")]
        symmetric: bool,
    },
}

fn main() -> Result<()> {
    // Route library `log` warnings to stderr (Err only if a logger is already
    // installed, which won't happen for the CLI binary).
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Warn));

    let cli = Cli::parse();

    // Suppress the startup banner when a subcommand emits JSON so the caller
    // gets only parseable output on stdout.
    let json_mode = matches!(
        &cli.command,
        Commands::Validate { format, .. }
        | Commands::Info { format, .. }
        | Commands::Benchmark { format, .. }
        if format == "json"
    );

    if !json_mode {
        println!(
            "{}",
            format!("quantize-rs v{}", env!("CARGO_PKG_VERSION"))
                .bold()
                .cyan()
        );
        println!();
    }

    match cli.command {
        Commands::Quantize {
            input,
            output,
            bits,
            per_channel,
            excluded_layers,
            min_elements,
            layer_bits,
            native_int4,
            symmetric,
        } => {
            let layer_bits_map = collect_layer_bits(layer_bits);
            commands::quantize(
                &input,
                &output,
                bits,
                per_channel,
                &excluded_layers,
                min_elements,
                &layer_bits_map,
                native_int4,
                symmetric,
            )?;
        }
        Commands::Batch {
            inputs,
            output,
            bits,
            per_channel,
            skip_existing,
            continue_on_error,
            excluded_layers,
            min_elements,
            layer_bits,
            native_int4,
            symmetric,
            jobs,
        } => {
            let layer_bits_map = collect_layer_bits(layer_bits);
            commands::batch(
                &inputs,
                &output,
                bits,
                per_channel,
                skip_existing,
                continue_on_error,
                &excluded_layers,
                min_elements,
                &layer_bits_map,
                native_int4,
                symmetric,
                jobs,
            )?;
        }
        Commands::Validate {
            original,
            quantized,
            detailed,
            format,
        } => {
            commands::validate(&original, &quantized, detailed, &format)?;
        }
        Commands::Info { input, format } => {
            commands::info(&input, &format)?;
        }
        Commands::Benchmark {
            original,
            quantized,
            format,
        } => {
            commands::benchmark(&original, &quantized, &format)?;
        }
        Commands::Config {
            config_file,
            dry_run,
        } => {
            commands::run_config(&config_file, dry_run)?;
        }

        #[cfg(feature = "calibration")]
        Commands::CalibrateMatrix {
            input,
            data,
            output,
            method,
            excluded_layers,
            min_elements,
        } => {
            commands::calibrate_matrix(
                &input,
                &data,
                &output,
                &method,
                &excluded_layers,
                min_elements,
            )?;
        }
        #[cfg(feature = "calibration")]
        Commands::Calibrate {
            input,
            data,
            output,
            bits,
            per_channel: _,
            per_tensor,
            method,
            activation_type,
            no_fold_batch_norm,
            excluded_layers,
            min_elements,
            layer_bits,
            native_int4,
            symmetric,
        } => {
            let layer_bits_map = collect_layer_bits(layer_bits);
            commands::calibrate(
                &input,
                &data,
                &output,
                bits,
                !per_tensor,
                &method,
                &activation_type,
                !no_fold_batch_norm,
                &excluded_layers,
                min_elements,
                &layer_bits_map,
                native_int4,
                symmetric,
            )?;
        }
    }

    Ok(())
}

#[cfg(all(test, feature = "calibration"))]
mod tests {
    use super::*;

    #[test]
    fn parse_calibration_method_accepts_percentile_nn() {
        // Regression: the CLI validator used to reject the documented
        // `percentile:NN` form even though the library parser (and the Python
        // bindings) accept it.  See README.md `calibrate --method`.
        assert_eq!(
            parse_calibration_method("percentile:95").unwrap(),
            "percentile:95"
        );
        assert_eq!(
            parse_calibration_method("percentile:99.9").unwrap(),
            "percentile:99.9"
        );
    }

    #[test]
    fn parse_calibration_method_accepts_bare_keywords() {
        for m in ["minmax", "percentile", "entropy", "mse"] {
            assert_eq!(parse_calibration_method(m).unwrap(), m);
        }
    }

    #[test]
    fn calibration_command_defaults() {
        let method = |args: &[&str]| match Cli::try_parse_from(args).unwrap().command {
            Commands::Calibrate { method, .. } | Commands::CalibrateMatrix { method, .. } => method,
            _ => unreachable!(),
        };
        assert_eq!(
            method(&["quantize-rs", "calibrate", "m.onnx", "--data", "d.npy"]),
            "auto"
        );
        assert!(matches!(
            Cli::try_parse_from(["quantize-rs", "calibrate", "m.onnx", "--data", "d.npy"])
                .unwrap()
                .command,
            Commands::Calibrate { activation_type, .. }
                if activation_type
                    == quantize_rs::calibration::methods::ActivationType::default().to_string()
        ));
        assert_eq!(
            method(&[
                "quantize-rs",
                "calibrate-matrix",
                "m.onnx",
                "--data",
                "d.npy"
            ]),
            "minmax"
        );
    }

    #[test]
    fn only_conv_calibration_can_choose_the_method_itself() {
        let parse = |command, method| {
            let args = ["quantize-rs", command, "m.onnx", "--data", "d.npy"];
            Cli::try_parse_from(args.iter().chain(&["--method", method]))
        };
        for method in ["auto", "AUTO", "minmax", "percentile:99.99"] {
            assert!(parse("calibrate", method).is_ok(), "{method}");
        }
        assert!(parse("calibrate", "bogus").is_err());
        assert!(parse("calibrate-matrix", "auto").is_err());
    }

    #[test]
    fn calibrate_accepts_only_one_weight_granularity() {
        let parse = |flags: &[&str]| {
            let args = ["quantize-rs", "calibrate", "m.onnx", "--data", "d.npy"];
            Cli::try_parse_from(args.iter().chain(flags))
        };
        assert!(parse(&[]).is_ok());
        assert!(parse(&["--per-channel"]).is_ok());
        assert!(parse(&["--per-tensor"]).is_ok());
        assert!(parse(&["--per-channel", "--per-tensor"]).is_err());
    }

    #[test]
    fn parse_calibration_method_rejects_unknown_and_out_of_range() {
        // Unknown keyword.
        assert!(parse_calibration_method("bogus").is_err());
        // Percentile outside [0, 100] is rejected by the library parser, so
        // the CLI rejects it too (no longer silently accepted or mislabeled).
        assert!(parse_calibration_method("percentile:200").is_err());
        assert!(parse_calibration_method("percentile:-1").is_err());
    }

    #[test]
    fn collect_layer_bits_last_value_wins_on_conflict() {
        let map = collect_layer_bits(vec![
            ("a".to_string(), 4),
            ("b".to_string(), 8),
            ("a".to_string(), 8),
        ]);
        assert_eq!(map.get("a"), Some(&8), "last value should win");
        assert_eq!(map.get("b"), Some(&8));
        assert_eq!(map.len(), 2);
    }
}
