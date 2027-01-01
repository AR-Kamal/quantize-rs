//! Calibration methods for quantization range optimization.

use std::fmt;
use std::str::FromStr;

/// Strategy for choosing the quantization range from observed activations.
///
/// Marked `#[non_exhaustive]` so future calibration methods can be added
/// without a breaking change.
///
/// When no method is configured, `quantize_static` compares several and picks the best one.
/// If that is not possible, it uses the default, `Percentile(99.99)`: a few extreme activations
/// do not widen the range for every other value. `quantize_static_matrix` uses `MinMax`.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum CalibrationMethod {
    /// Use the full observed min/max range.
    MinMax,

    /// Clip outliers at the given percentile, on both sides (e.g. 99.99).
    Percentile(f32),

    /// Minimize KL divergence between the original and quantized distributions.
    Entropy,

    /// Use the percentile range (99, 99.5, 99.9, 99.95 or 99.99) with the lowest
    /// estimated mean squared error. The full range is not a candidate.
    MSE,
}

impl Default for CalibrationMethod {
    fn default() -> Self {
        CalibrationMethod::Percentile(99.99)
    }
}

impl fmt::Display for CalibrationMethod {
    /// Renders the method in a form that round-trips through
    /// [`FromStr`].  `Percentile(p)` is rendered as `"percentile:{p}"` so
    /// the parameter survives the trip; the other variants render as their
    /// lowercase keyword.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CalibrationMethod::MinMax => write!(f, "minmax"),
            CalibrationMethod::Percentile(p) => write!(f, "percentile:{}", p),
            CalibrationMethod::Entropy => write!(f, "entropy"),
            CalibrationMethod::MSE => write!(f, "mse"),
        }
    }
}

impl FromStr for CalibrationMethod {
    type Err = crate::errors::QuantizeError;

    /// Parse a calibration method name.  Accepts:
    ///   - `"minmax"`, `"entropy"`, `"mse"` (case-insensitive)
    ///   - `"percentile"` (defaults to the 99.9th percentile)
    ///   - `"percentile:NN"` for an explicit percentile, e.g. `"percentile:95"`
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.to_lowercase();
        if let Some(rest) = lower.strip_prefix("percentile:") {
            let p: f32 = rest
                .parse()
                .map_err(|_| crate::errors::QuantizeError::Config {
                    reason: format!(
                        "Invalid percentile '{}'; expected a number like 'percentile:99.9'",
                        rest
                    ),
                })?;
            if !(0.0..=100.0).contains(&p) {
                return Err(crate::errors::QuantizeError::Config {
                    reason: format!("Percentile must be in [0, 100], got {}", p),
                });
            }
            return Ok(CalibrationMethod::Percentile(p));
        }
        match lower.as_str() {
            "minmax" => Ok(CalibrationMethod::MinMax),
            "percentile" => Ok(CalibrationMethod::Percentile(99.9)),
            "entropy" => Ok(CalibrationMethod::Entropy),
            "mse" => Ok(CalibrationMethod::MSE),
            _ => Err(crate::errors::QuantizeError::Config {
                reason: format!(
                    "Unknown calibration method: '{}'. Valid: minmax, percentile, percentile:N, entropy, mse. Conv calibration also accepts auto",
                    s
                ),
            }),
        }
    }
}

/// Integer type of quantized Conv activations.
///
/// Both types use the same ranges and represent the same real values. ONNX Runtime
/// on x64 CPUs left many Conv nodes in FP32 with signed activations, so
/// `UInt8` is the default. `Int8` is what 0.10.0 wrote.
///
/// Parses from and displays as `uint8` or `int8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ActivationType {
    /// Unsigned 8-bit activations (default).
    #[default]
    UInt8,
    /// Signed 8-bit activations.
    Int8,
}

impl std::fmt::Display for ActivationType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ActivationType::UInt8 => "uint8",
            ActivationType::Int8 => "int8",
        })
    }
}

impl std::str::FromStr for ActivationType {
    type Err = crate::errors::QuantizeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "uint8" => Ok(ActivationType::UInt8),
            "int8" => Ok(ActivationType::Int8),
            _ => Err(crate::errors::QuantizeError::Config {
                reason: format!("Unknown activation type: '{s}'. Valid: uint8, int8"),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percentile_roundtrip() {
        // Display → FromStr → Display preserves the percentile value.
        let p1 = CalibrationMethod::Percentile(95.5);
        let s = format!("{}", p1);
        assert_eq!(s, "percentile:95.5");
        let p2: CalibrationMethod = s.parse().unwrap();
        assert!(matches!(p2, CalibrationMethod::Percentile(p) if (p - 95.5).abs() < 1e-6));
    }

    #[test]
    fn test_bare_percentile_default() {
        // "percentile" with no value falls back to 99.9 for back-compat.
        let m: CalibrationMethod = "percentile".parse().unwrap();
        assert!(matches!(m, CalibrationMethod::Percentile(p) if (p - 99.9).abs() < 1e-6));
    }

    #[test]
    fn test_activation_type_parsing_and_default() {
        assert_eq!(ActivationType::default(), ActivationType::UInt8);
        for kind in [ActivationType::UInt8, ActivationType::Int8] {
            assert_eq!(kind.to_string().parse::<ActivationType>().unwrap(), kind);
        }
        assert!("int4".parse::<ActivationType>().is_err());
    }

    #[test]
    fn test_default_method_is_percentile_99_99() {
        assert_eq!(CalibrationMethod::default().to_string(), "percentile:99.99");
    }

    #[test]
    fn test_invalid_percentile_rejected() {
        assert!("percentile:NaN_oops".parse::<CalibrationMethod>().is_err());
        assert!("percentile:-1".parse::<CalibrationMethod>().is_err());
        assert!("percentile:101".parse::<CalibrationMethod>().is_err());
    }

    #[test]
    fn test_all_keywords_roundtrip() {
        for method in [
            CalibrationMethod::MinMax,
            CalibrationMethod::Entropy,
            CalibrationMethod::MSE,
        ] {
            let s = format!("{}", method);
            let parsed: CalibrationMethod = s.parse().unwrap();
            assert_eq!(
                std::mem::discriminant(&method),
                std::mem::discriminant(&parsed)
            );
        }
    }
}
