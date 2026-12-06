//! Pipelines as text.
//!
//! A program uses a small, fixed set of the compute pipelines of this crate (a few dozen for a
//! transformer). [`PipelineSpec`] names one of them in a way that can be written to a file and
//! read back, so that the set a program used (see `Kernels::manifest`) can be recorded once and
//! created again at the next start, on several threads at the same time (`Kernels::prewarm`),
//! instead of one after the other as the program happens to need them.
//!
//! A manifest is a text file with one pipeline per line, in the order in which they were created,
//! four fields separated by tabs: the source (as [`Source::name`]), the function, the values of
//! its function constants (`index=kind:value`, comma separated, kinds `b`ool, `u`size, `h` for
//! u16 and `f` for an f32 given by its bits in hexadecimal; an index is at most 65535, the largest
//! that Metal has: a line with a larger one cannot be read) and the definitions that specialize
//! the library (with `\n` for a new line and `\\` for a backslash). Lines that start with `#` are
//! comments.

use crate::metal::MAX_FUNCTION_CONSTANT_INDEX;
use crate::{ConstantValues, Source, Value};
use std::fmt;
use std::str::FromStr;

/// The first line of a manifest.
pub const MANIFEST_HEADER: &str = "# candle-metal pipelines v1";

/// One compute pipeline: a function of a library, with the values of its function constants.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineSpec {
    pub source: Source,
    /// The definitions that specialize the library, `None` for the sources that have none.
    pub defines: Option<String>,
    /// The name of the function.
    pub name: String,
    pub constants: Vec<(usize, Value)>,
}

impl PipelineSpec {
    pub(crate) fn constant_values(&self) -> Option<ConstantValues> {
        (!self.constants.is_empty()).then(|| ConstantValues::new(self.constants.clone()))
    }
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('\n', "\\n")
}

fn unescape(text: &str) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('\\') => out.push('\\'),
            other => return Err(format!("bad escape `\\{}`", other.unwrap_or(' '))),
        }
    }
    Ok(out)
}

fn constant_label(value: &Value) -> String {
    match value {
        Value::Bool(v) => format!("b:{}", u8::from(*v)),
        Value::USize(v) => format!("u:{v}"),
        Value::U16(v) => format!("h:{v}"),
        Value::F32(v) => format!("f:{:08x}", v.to_bits()),
    }
}

fn parse_constant(text: &str) -> Result<(usize, Value), String> {
    let bad = || format!("bad function constant `{text}`");
    let (index, rest) = text.split_once('=').ok_or_else(bad)?;
    let (kind, value) = rest.split_once(':').ok_or_else(bad)?;
    let index = index.parse::<usize>().map_err(|_| bad())?;
    // (Metal ends the process for a larger one: such a line is not a pipeline that can be made)
    if index > MAX_FUNCTION_CONSTANT_INDEX {
        return Err(format!(
            "the function constant index {index} does not exist: the largest index that Metal \
             has is {MAX_FUNCTION_CONSTANT_INDEX}"
        ));
    }
    let value = match kind {
        "b" => Value::Bool(match value {
            "0" => false,
            "1" => true,
            _ => return Err(bad()),
        }),
        "u" => Value::USize(value.parse().map_err(|_| bad())?),
        "h" => Value::U16(value.parse().map_err(|_| bad())?),
        "f" => Value::F32(f32::from_bits(
            u32::from_str_radix(value, 16).map_err(|_| bad())?,
        )),
        _ => return Err(bad()),
    };
    Ok((index, value))
}

impl fmt::Display for PipelineSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let constants: Vec<String> = self
            .constants
            .iter()
            .map(|(index, value)| format!("{index}={}", constant_label(value)))
            .collect();
        write!(
            f,
            "{}\t{}\t{}\t{}",
            self.source.name(),
            self.name,
            constants.join(","),
            self.defines.as_deref().map(escape).unwrap_or_default()
        )
    }
}

impl FromStr for PipelineSpec {
    type Err = String;

    fn from_str(line: &str) -> Result<Self, String> {
        let fields: Vec<&str> = line.split('\t').collect();
        if !(3..=4).contains(&fields.len()) {
            return Err(format!("expected 3 or 4 tab separated fields in `{line}`"));
        }
        let (source, name, constants, defines) =
            (fields[0], fields[1], fields[2], fields.get(3).copied());
        let source =
            Source::from_name(source).ok_or_else(|| format!("unknown source `{source}`"))?;
        if name.is_empty() {
            return Err(format!("no function name in `{line}`"));
        }
        let constants = constants
            .split(',')
            .filter(|c| !c.is_empty())
            .map(parse_constant)
            .collect::<Result<Vec<_>, _>>()?;
        let defines = match defines {
            None | Some("") => None,
            Some(d) => Some(unescape(d)?),
        };
        Ok(Self {
            source,
            defines,
            name: name.to_string(),
            constants,
        })
    }
}

/// The pipelines listed in a manifest, and the lines that could not be read (a line of a manifest
/// that was recorded by another version of the crate may name a kernel that no longer exists,
/// which is not a reason to refuse the others).
pub fn parse_manifest(text: &str) -> (Vec<PipelineSpec>, Vec<String>) {
    let mut specs = Vec::new();
    let mut rejected = Vec::new();
    for line in text.lines() {
        // (not `trim_end`: the empty fields at the end of a line are tabs)
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        match line.parse() {
            Ok(spec) => specs.push(spec),
            Err(e) => rejected.push(format!("{e} (in `{line}`)")),
        }
    }
    (specs, rejected)
}

/// One manifest from several (the pipelines of several runs, or of several programs): every
/// pipeline once, in the order in which it appears first. Lines that cannot be read are dropped.
pub fn merge_manifests<'a>(texts: impl IntoIterator<Item = &'a str>) -> String {
    let mut seen = std::collections::HashSet::new();
    let merged: Vec<PipelineSpec> = texts
        .into_iter()
        .flat_map(|text| parse_manifest(text).0)
        .filter(|spec| seen.insert(spec.clone()))
        .collect();
    write_manifest(&merged)
}

/// The text of a manifest of `specs`.
pub fn write_manifest<'a>(specs: impl IntoIterator<Item = &'a PipelineSpec>) -> String {
    let mut text = format!("{MANIFEST_HEADER}\n");
    for spec in specs {
        text.push_str(&spec.to_string());
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(defines: Option<&str>, constants: Vec<(usize, Value)>) -> PipelineSpec {
        PipelineSpec {
            source: Source::AffineQuantized,
            defines: defines.map(str::to_string),
            name: "affine_qmv_wide_6".to_string(),
            constants,
        }
    }

    #[test]
    fn a_spec_survives_the_round_trip_through_text() {
        let specs = [
            spec(None, vec![]),
            spec(
                Some("#define AFFINE_BITS 4\n#define A \\ B\n"),
                vec![(0, Value::Bool(true)), (7, Value::USize(1 << 40))],
            ),
            spec(
                None,
                vec![
                    (200, Value::U16(65535)),
                    (201, Value::F32(-0.1)),
                    (202, Value::F32(f32::INFINITY)),
                ],
            ),
        ];
        let text = write_manifest(&specs);
        assert!(text.starts_with(MANIFEST_HEADER));
        let (back, rejected) = parse_manifest(&text);
        assert!(rejected.is_empty(), "{rejected:?}");
        assert_eq!(back, specs);
    }

    #[test]
    fn a_manifest_with_lines_that_cannot_be_read_gives_the_others() {
        let text = "# comment\n\nUnary\tcos_f32\t\t\nNoSuchSource\tx\t\t\nBinary\tbadd_f32\n\
                    Binary\tbadd_f16\t0=q:1\t\nSdpa\tsdpa_vector_float16_t_128\t20=b:1,22=b:0\t\n";
        let (specs, rejected) = parse_manifest(text);
        let names: Vec<_> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["cos_f32", "sdpa_vector_float16_t_128"]);
        assert_eq!(rejected.len(), 3, "{rejected:?}");
        assert_eq!(
            specs[1].constants,
            [(20, Value::Bool(true)), (22, Value::Bool(false))]
        );
    }

    /// Metal ends the process for a function constant at an index above 65535 (`failed assertion:
    /// Constant index (N) must be smaller than 65536`), so a line that has one is not a pipeline
    /// that can be made: it is a line that cannot be read, with a message that says why. The lines
    /// are the ones that abort Metal (a huge index on a function without constants, on an
    /// otherwise complete line, `usize::MAX`), the pair at the limit and the indices that do not
    /// even parse.
    #[test]
    fn a_function_constant_index_that_metal_cannot_have_makes_the_line_unreadable() {
        let usize_max = format!("Unary\tcos_f32\t{}=b:1\t\n", usize::MAX);
        let above_u32 = format!("Unary\tcos_f32\t{}=b:1\t\n", u64::from(u32::MAX) + 1);
        let complete_gemm = format!(
            "GemmNax\tgemm_nax_nt_32x64_w1x2\t0=b:1,1=b:1,{}=b:1\t#define GEMM_T half\\n\n",
            usize::MAX
        );
        // the pair at the limit: 65535 is an index that Metal has, 65536 is not
        let (specs, rejected) =
            parse_manifest("Unary\tcos_f32\t65535=b:1\t\nUnary\tcos_f32\t65536=b:1\t\n");
        assert_eq!(specs.len(), 1, "{specs:?}");
        assert_eq!(specs[0].constants, [(65535, Value::Bool(true))]);
        assert_eq!(rejected.len(), 1, "{rejected:?}");
        assert!(
            rejected[0].contains("65536") && rejected[0].contains("65535"),
            "the message names the index and the limit: {}",
            rejected[0]
        );
        for line in [
            usize_max.as_str(),
            above_u32.as_str(),
            complete_gemm.as_str(),
            // (more than a usize, negative, empty: unreadable for the older reason)
            "Unary\tcos_f32\t99999999999999999999=b:1\t\n",
            "Unary\tcos_f32\t-1=b:1\t\n",
            "Unary\tcos_f32\t=b:1\t\n",
            // the limit in the middle of a list of otherwise good values, in every position
            "Sdpa\tsdpa_vector_float16_t_128\t20=b:1,65536=b:1,22=b:0\t\n",
            "Sdpa\tsdpa_vector_float16_t_128\t65536=b:1,20=b:1,22=b:0\t\n",
            "Sdpa\tsdpa_vector_float16_t_128\t20=b:1,22=b:0,65536=b:1\t\n",
        ] {
            let (specs, rejected) = parse_manifest(line);
            assert!(specs.is_empty(), "{line:?} was read as {specs:?}");
            assert_eq!(rejected.len(), 1, "{line:?}: {rejected:?}");
            // such a line is not accepted by the parser of one line either
            assert!(line.trim_end_matches('\n').parse::<PipelineSpec>().is_err());
        }
        // what is above the limit is refused for every kind of value
        for kind in ["b:1", "u:7", "h:7", "f:3f800000"] {
            assert!(
                format!("Unary\tcos_f32\t65536={kind}\t")
                    .parse::<PipelineSpec>()
                    .is_err(),
                "{kind}"
            );
            assert!(
                format!("Unary\tcos_f32\t65535={kind}\t")
                    .parse::<PipelineSpec>()
                    .is_ok(),
                "{kind}"
            );
        }
    }

    #[test]
    fn merged_manifests_list_every_pipeline_once_in_order() {
        let a = write_manifest(&[spec(None, vec![]), spec(Some("#define X 1\n"), vec![])]);
        let b = write_manifest(&[
            spec(Some("#define X 1\n"), vec![]),
            spec(None, vec![(3, Value::Bool(false))]),
            spec(None, vec![]),
        ]);
        let merged = merge_manifests([a.as_str(), "garbage line", b.as_str()]);
        let (specs, rejected) = parse_manifest(&merged);
        assert!(rejected.is_empty());
        assert_eq!(
            specs,
            [
                spec(None, vec![]),
                spec(Some("#define X 1\n"), vec![]),
                spec(None, vec![(3, Value::Bool(false))]),
            ]
        );
        assert_eq!(merge_manifests([merged.as_str()]), merged);
    }

    #[test]
    fn every_source_has_a_name_that_is_read_back() {
        for source in Source::ALL {
            assert_eq!(Source::from_name(source.name()), Some(source));
            assert_eq!(format!("{source:?}"), source.name());
        }
    }
}
