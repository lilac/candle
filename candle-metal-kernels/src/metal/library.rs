use crate::MetalKernelError;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{MTLDataType, MTLFunction, MTLFunctionConstantValues, MTLLibrary};
use std::{ffi::c_void, ptr};

#[derive(Clone, Debug)]
pub struct Library {
    raw: Retained<ProtocolObject<dyn MTLLibrary>>,
}
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    pub fn new(raw: Retained<ProtocolObject<dyn MTLLibrary>>) -> Library {
        Library { raw }
    }

    /// The names of the functions in the library.
    pub fn function_names(&self) -> Vec<String> {
        self.raw
            .functionNames()
            .iter()
            .map(|name| name.to_string())
            .collect()
    }

    /// The function `name`, specialized by `constant_values` if there are any.
    ///
    /// A function that declares function constants (see [`Function::declared_constants`]) is only
    /// complete once values were given to them: a pipeline cannot be made of the function that
    /// the library gives for its plain name, and Metal does not fail when one is tried, it aborts
    /// the process (`Compute Pipeline Descriptor Validation: function ... cannot be used to
    /// build a pipeline state`). So asking for such a function without values is an error here.
    /// So is a value for a function constant at an index that Metal cannot have (see
    /// [`MAX_FUNCTION_CONSTANT_INDEX`]), which Metal does not report either.
    pub fn get_function(
        &self,
        name: &str,
        constant_values: Option<&ConstantValues>,
    ) -> Result<Function, MetalKernelError> {
        let function = match constant_values {
            Some(constant_values) => self
                .raw
                .newFunctionWithName_constantValues_error(
                    &NSString::from_str(name),
                    &constant_values.function_constant_values()?.raw,
                )
                .map_err(|e| MetalKernelError::LoadFunctionError(e.to_string()))?,
            None => self
                .raw
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or(MetalKernelError::LoadFunctionError(name.to_string()))?,
        };
        let function = Function { raw: function };
        if constant_values.is_none() {
            let declared = function.declared_constants();
            if !declared.is_empty() {
                return Err(MetalKernelError::LoadFunctionError(format!(
                    "{name} declares function constants ({}) and no values were given for them: a \
                     pipeline cannot be made of it",
                    describe_constants(&declared)
                )));
            }
        }
        Ok(function)
    }

    /// The function constants that the function `name` declares, without making a function that
    /// has to be specialized (see [`Function::declared_constants`]); `None` when the library has
    /// no such function.
    pub fn declared_constants(&self, name: &str) -> Option<Vec<DeclaredConstant>> {
        let function = self.raw.newFunctionWithName(&NSString::from_str(name))?;
        Some(Function { raw: function }.declared_constants())
    }
}

/// A function constant that a function declares (`constant bool x [[function_constant(3)]];`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredConstant {
    pub index: usize,
    pub name: String,
    /// Whether the function uses the constant without checking that it is defined
    /// (`is_function_constant_defined`): a pipeline of a specialization that does not give it a
    /// value is not the one that the kernel was written for.
    pub required: bool,
    /// The type that the kernel declares (`bool`, `ushort`, ...): a value of another type is
    /// refused when the function is specialized.
    pub data_type: MTLDataType,
}

/// The name of the type of a function constant, as the kernels write it.
pub(crate) fn data_type_name(data_type: MTLDataType) -> String {
    let name = match data_type {
        MTLDataType::Bool => "bool",
        MTLDataType::UShort => "ushort",
        MTLDataType::ULong => "ulong",
        MTLDataType::UInt => "uint",
        MTLDataType::Int => "int",
        MTLDataType::Float => "float",
        MTLDataType::Half => "half",
        other => return format!("{other:?}"),
    };
    name.to_string()
}

/// `3 fuse_bias, 4 fuse_res` for the messages about function constants.
pub(crate) fn describe_constants(constants: &[DeclaredConstant]) -> String {
    constants
        .iter()
        .map(|c| format!("{} {}", c.index, c.name))
        .collect::<Vec<_>>()
        .join(", ")
}

pub struct Function {
    raw: Retained<ProtocolObject<dyn MTLFunction>>,
}

impl Function {
    /// The function constants that the function declares, by index; none for a function that is
    /// complete as it is.
    pub fn declared_constants(&self) -> Vec<DeclaredConstant> {
        let dictionary = self.raw.functionConstantsDictionary();
        let mut constants: Vec<DeclaredConstant> = dictionary
            .allKeys()
            .iter()
            .filter_map(|key| {
                let constant = dictionary.objectForKey(&key)?;
                Some(DeclaredConstant {
                    index: constant.index(),
                    name: constant.name().to_string(),
                    required: constant.required(),
                    data_type: constant.r#type(),
                })
            })
            .collect();
        constants.sort_by_key(|c| c.index);
        constants
    }
}

impl AsRef<ProtocolObject<dyn MTLFunction>> for Function {
    fn as_ref(&self) -> &ProtocolObject<dyn MTLFunction> {
        &self.raw
    }
}

/// The largest index that a function constant can have: Metal does not report a value for a larger
/// one as an error, it ends the process (`failed assertion: Constant index (N) must be smaller than
/// 65536`). Everything of this crate that gives a value to a function constant refuses a larger
/// index with an error.
pub const MAX_FUNCTION_CONSTANT_INDEX: usize = 65535;

/// An error for an index that Metal cannot have for a function constant.
pub(crate) fn check_constant_index(index: usize) -> Result<(), MetalKernelError> {
    if index > MAX_FUNCTION_CONSTANT_INDEX {
        return Err(MetalKernelError::InvalidInput(format!(
            "the function constant index {index} does not exist: the largest index that Metal has is \
             {MAX_FUNCTION_CONSTANT_INDEX}"
        )));
    }
    Ok(())
}

pub struct FunctionConstantValues {
    raw: Retained<MTLFunctionConstantValues>,
}

impl FunctionConstantValues {
    pub fn new() -> FunctionConstantValues {
        FunctionConstantValues {
            raw: MTLFunctionConstantValues::new(),
        }
    }

    /// Gives the constant at `index` its value. An index above [`MAX_FUNCTION_CONSTANT_INDEX`] is an
    /// error: Metal ends the process for it.
    pub fn set_constant_value_at_index<T>(
        &self,
        value: &T,
        dtype: MTLDataType,
        index: usize,
    ) -> Result<(), MetalKernelError> {
        check_constant_index(index)?;
        let value = ptr::NonNull::new(value as *const T as *mut c_void).unwrap();
        unsafe { self.raw.setConstantValue_type_atIndex(value, dtype, index) };
        Ok(())
    }
}

impl Default for FunctionConstantValues {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    USize(usize),
    Bool(bool),
    F32(f32),
    U16(u16),
}

impl std::hash::Hash for Value {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            Value::F32(v) => v.to_bits().hash(state),
            Value::USize(v) => v.hash(state),
            Value::U16(v) => v.hash(state),
            Value::Bool(v) => v.hash(state),
        }
    }
}

impl Value {
    pub(crate) fn data_type(&self) -> MTLDataType {
        match self {
            // usize is usually u64 aka ulong, but can be u32 on 32-bit systems.
            // https://developer.apple.com/documentation/objectivec/nsuinteger
            Value::USize(_) => MTLDataType::ULong,
            Value::F32(_) => MTLDataType::Float,
            Value::U16(_) => MTLDataType::UShort,
            Value::Bool(_) => MTLDataType::Bool,
        }
    }
}

/// Not true, good enough for our purposes.
impl Eq for Value {}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct ConstantValues(Vec<(usize, Value)>);

impl ConstantValues {
    pub fn new(values: Vec<(usize, Value)>) -> Self {
        Self(values)
    }

    /// The `(function constant index, value)` pairs.
    pub fn values(&self) -> &[(usize, Value)] {
        &self.0
    }

    /// The values for Metal; an error for an index that Metal cannot have (it does not report
    /// one, it ends the process). Only a pipeline that does not exist yet needs this.
    fn function_constant_values(&self) -> Result<FunctionConstantValues, MetalKernelError> {
        let f = FunctionConstantValues::new();
        for (index, value) in &self.0 {
            let ty = value.data_type();
            match value {
                Value::USize(v) => {
                    f.set_constant_value_at_index(v, ty, *index)?;
                }
                Value::F32(v) => {
                    f.set_constant_value_at_index(v, ty, *index)?;
                }
                Value::U16(v) => {
                    f.set_constant_value_at_index(v, ty, *index)?;
                }
                Value::Bool(v) => {
                    f.set_constant_value_at_index(v, ty, *index)?;
                }
            }
        }
        Ok(f)
    }
}
