//! Shared `path`-or-`text` input resolution for `jero-mcp` tools.

use std::fmt;
use std::io::Read;
use std::path::Path;

/// Maximum number of bytes read from a file or accepted as inline text (256 MiB).
pub const MAX_INPUT_BYTES: u64 = 256 * 1024 * 1024;

/// Errors raised while resolving tool input.
#[derive(Debug)]
pub enum InputError {
    /// Neither `path` nor `text` was supplied.
    Missing,
    /// Both `path` and `text` were supplied.
    Ambiguous,
    /// The file could not be opened or read.
    Io {
        /// Path that failed.
        path: String,
        /// Underlying error description.
        reason: String,
    },
    /// The input exceeds [`MAX_INPUT_BYTES`].
    TooLarge {
        /// Observed size in bytes.
        bytes: u64,
    },
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => write!(f, "either `path` or `text` must be provided"),
            Self::Ambiguous => write!(f, "provide only one of `path` or `text`"),
            Self::Io { path, reason } => write!(f, "failed to read `{path}`: {reason}"),
            Self::TooLarge { bytes } => write!(
                f,
                "input is {bytes} bytes; the limit is {MAX_INPUT_BYTES} bytes"
            ),
        }
    }
}

impl std::error::Error for InputError {}

/// Resolves tool input from exactly one of a file `path` or inline `text`.
///
/// File contents are decoded as UTF-8 with lossy replacement so binary noise in logs never aborts
/// processing.
///
/// # Errors
/// Returns [`InputError`] when both or neither source is given, the file cannot be read, or the
/// input exceeds [`MAX_INPUT_BYTES`].
pub fn load_input(path: Option<&str>, text: Option<&str>) -> Result<String, InputError> {
    let path = path.filter(|p| !p.trim().is_empty());
    match (path, text) {
        (Some(_), Some(_)) => Err(InputError::Ambiguous),
        (None, None) => Err(InputError::Missing),
        (None, Some(t)) => {
            let bytes = u64::try_from(t.len()).unwrap_or(u64::MAX);
            if bytes > MAX_INPUT_BYTES {
                return Err(InputError::TooLarge { bytes });
            }
            Ok(t.to_owned())
        }
        (Some(p), None) => read_file_lossy(Path::new(p)),
    }
}

/// Resolves tool input from `path` (optionally sliced by 1-indexed inclusive `start_line..=end_line`),
/// inline `text`, or both combined (`path` contents followed by inline `text`).
///
/// # Errors
/// Returns [`InputError`] when neither source is given, the file cannot be read, or the input
/// exceeds [`MAX_INPUT_BYTES`].
pub fn load_input_with_range(
    path: Option<&str>,
    text: Option<&str>,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<String, InputError> {
    let path = path.filter(|p| !p.trim().is_empty());
    let file_part = match path {
        Some(p) => {
            let raw = read_file_lossy(Path::new(p))?;
            Some(slice_line_range(&raw, start_line, end_line))
        }
        None => None,
    };
    let text_part = text.map(|t| {
        let bytes = u64::try_from(t.len()).unwrap_or(u64::MAX);
        if bytes > MAX_INPUT_BYTES {
            Err(InputError::TooLarge { bytes })
        } else {
            Ok(t)
        }
    });
    match (file_part, text_part) {
        (None, None) => Err(InputError::Missing),
        (Some(f), None) => Ok(f),
        (None, Some(t)) => Ok(slice_line_range(t?, start_line, end_line)),
        (Some(f), Some(t)) => {
            let t = t?;
            if t.trim().is_empty() {
                Ok(f)
            } else {
                Ok(format!("{f}\n\n---\n\n{t}"))
            }
        }
    }
}

fn slice_line_range(content: &str, start_line: Option<usize>, end_line: Option<usize>) -> String {
    if start_line.is_none() && end_line.is_none() {
        return content.to_owned();
    }
    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or(usize::MAX).max(start);
    let mut out = String::new();
    for (idx, line) in content.lines().enumerate() {
        let ln = idx + 1;
        if ln < start {
            continue;
        }
        if ln > end {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn read_file_lossy(path: &Path) -> Result<String, InputError> {
    let io_err = |e: std::io::Error| InputError::Io {
        path: path.display().to_string(),
        reason: e.to_string(),
    };
    let file = std::fs::File::open(path).map_err(io_err)?;
    let mut buf = Vec::new();
    file.take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(io_err)?;
    let bytes = u64::try_from(buf.len()).unwrap_or(u64::MAX);
    if bytes > MAX_INPUT_BYTES {
        return Err(InputError::TooLarge { bytes });
    }
    Ok(match String::from_utf8(buf) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_and_missing_and_ambiguous() {
        assert_eq!(load_input(None, Some("abc")).expect("text"), "abc");
        assert!(matches!(load_input(None, None), Err(InputError::Missing)));
        assert!(matches!(
            load_input(Some("x"), Some("y")),
            Err(InputError::Ambiguous)
        ));
        assert!(matches!(
            load_input(Some("  "), None),
            Err(InputError::Missing)
        ));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn reads_file_lossily() {
        let dir = std::env::temp_dir().join(format!("jero-mcp-input-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let p = dir.join("log.txt");
        std::fs::write(&p, b"ok\xffline\n").expect("write");
        let s = load_input(Some(p.to_str().expect("utf8 path")), None).expect("read");
        assert_eq!(s, "ok\u{fffd}line\n");
        let missing = load_input(Some(dir.join("nope").to_str().expect("utf8")), None);
        assert!(matches!(missing, Err(InputError::Io { .. })));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
