use std::fmt;

/// Errors produced while loading or running the model.
#[derive(Debug)]
pub enum Error {
    /// The model configuration could not be parsed.
    Config(String),
    /// A weight tensor is missing or malformed in the checkpoint.
    Weights(String),
    /// The audio file could not be decoded.
    Audio(String),
    /// A `.npy` file could not be read or written.
    Npy(String),
    /// Anything else.
    Message(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "invalid model config: {msg}"),
            Self::Weights(msg) => write!(f, "invalid checkpoint: {msg}"),
            Self::Audio(msg) => write!(f, "audio error: {msg}"),
            Self::Npy(msg) => write!(f, "npy error: {msg}"),
            Self::Message(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<safetensors::SafeTensorError> for Error {
    fn from(value: safetensors::SafeTensorError) -> Self {
        Self::Weights(value.to_string())
    }
}

impl From<serde_json::Error> for Error {
    fn from(value: serde_json::Error) -> Self {
        Self::Config(value.to_string())
    }
}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Message(value.to_string())
    }
}

/// Convenience alias used across the crate.
pub type Result<T> = std::result::Result<T, Error>;
