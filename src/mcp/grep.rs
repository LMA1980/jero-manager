//! Bounded context-window pattern search (single file, inline text, or recursive directory) for
//! `jero-mcp` (`#209`).

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use crate::mcp::input::InputError;
use crate::mcp::tokens::TokenStats;

const DEFAULT_MAX_LINE_CHARS: usize = 320;
const MAX_DIR_FILE_BYTES: u64 = 16 * 1024 * 1024;
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".worktrees",
    ".cache",
    "__pycache__",
];

/// Options controlling [`grep_context`] and [`grep_directory`].
#[derive(Debug, Clone)]
pub struct GrepOptions {
    /// Pattern to match (literal substring, `|` alternation, or `^`/`$` anchored).
    pub pattern: String,
    /// Lines of surrounding context included before and after each match.
    pub context_lines: usize,
    /// Maximum number of matching lines expanded.
    pub max_matches: usize,
    /// Perform ASCII case-insensitive matching when `true`.
    pub case_insensitive: bool,
}

impl Default for GrepOptions {
    fn default() -> Self {
        Self {
            pattern: String::new(),
            context_lines: 2,
            max_matches: 30,
            case_insensitive: false,
        }
    }
}

/// Result returned by [`grep_context`] and [`grep_directory`].
#[derive(Debug, Clone)]
pub struct GrepResult {
    /// Formatted `line_no: text` windows separated by `--`.
    pub text: String,
    /// Number of matching lines found (capped at `max_matches`).
    pub matches: usize,
    /// Input/output byte and token-estimate accounting.
    pub stats: TokenStats,
}

/// Searches `content` for lines matching `opts.pattern` without adding external regex crates.
///
/// Supports `|` alternation and `^` / `$` line anchors on each alternative and avoids per-line
/// heap allocations when `case_insensitive` is enabled.
#[must_use]
pub fn grep_context(content: &str, opts: &GrepOptions) -> GrepResult {
    let ctx_lines = opts.context_lines.min(10);
    let max_matches = opts.max_matches.clamp(1, 200);
    let alts = compile_alts(&opts.pattern, opts.case_insensitive);
    if alts.is_empty() {
        let text = String::from("(empty pattern)");
        return GrepResult {
            stats: TokenStats::from_texts(content, &text),
            text,
            matches: 0,
        };
    }

    let lines: Vec<&str> = content.lines().collect();
    let mut hit_indices: Vec<usize> = Vec::new();
    let mut truncated = false;
    for (idx, line) in lines.iter().enumerate() {
        if alts.iter().any(|a| a.matches(line)) {
            if hit_indices.len() >= max_matches {
                truncated = true;
                break;
            }
            hit_indices.push(idx);
        }
    }

    if hit_indices.is_empty() {
        let has_regex_meta = [
            ".*", "\\w", "\\d", "\\s", "[", "]", "(", ")", "+", "?", "{", "}",
        ]
        .iter()
        .any(|tok| opts.pattern.contains(tok));
        let text = if has_regex_meta {
            format!(
                "(no matches for `{}`; hint: grep_context matches literal substrings, `|` alternation, and `^`/`$` anchors rather than regex syntax)",
                opts.pattern
            )
        } else {
            format!("(no matches for `{}`)", opts.pattern)
        };
        return GrepResult {
            stats: TokenStats::from_texts(content, &text),
            text,
            matches: 0,
        };
    }

    let mut windows: Vec<(usize, usize)> = Vec::new();
    for &idx in &hit_indices {
        let start = idx.saturating_sub(ctx_lines);
        let end = (idx + ctx_lines + 1).min(lines.len());
        if let Some(last) = windows.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            continue;
        }
        windows.push((start, end));
    }

    let mut out = String::new();
    for (w_idx, (start, end)) in windows.iter().enumerate() {
        if w_idx > 0 {
            out.push_str("--\n");
        }
        for (idx, line) in lines.iter().enumerate().take(*end).skip(*start) {
            let marker = if hit_indices.binary_search(&idx).is_ok() {
                ':'
            } else {
                '-'
            };
            let line_no = idx + 1;
            let clipped = cap_line(line, DEFAULT_MAX_LINE_CHARS);
            let _ = writeln!(out, "{line_no}{marker} {clipped}");
        }
    }
    if truncated {
        let _ = writeln!(out, "... (capped at {max_matches} matches)");
    }
    let stats = TokenStats::from_texts(content, &out);
    GrepResult {
        text: out,
        matches: hit_indices.len(),
        stats,
    }
}

/// Recursively searches a directory for matching lines with deterministic traversal order, skipping
/// build/VCS caches, binary files, and oversized files (`> 16 MiB`).
///
/// # Errors
/// Returns [`InputError::Io`] if `root` cannot be read as a directory.
pub fn grep_directory(
    root: &Path,
    opts: &GrepOptions,
    file_ext: Option<&str>,
) -> Result<GrepResult, InputError> {
    let alts = compile_alts(&opts.pattern, opts.case_insensitive);
    if alts.is_empty() {
        let text = String::from("(empty pattern)");
        return Ok(GrepResult {
            stats: TokenStats::from_bytes(0, u64::try_from(text.len()).unwrap_or(0)),
            text,
            matches: 0,
        });
    }

    let allowed_exts: Vec<String> = file_ext
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let ctx_lines = opts.context_lines.min(10);
    let max_matches = opts.max_matches.clamp(1, 200);
    let mut walk = DirWalkState {
        root,
        alts: &alts,
        allowed_exts: &allowed_exts,
        ctx_lines,
        max_matches,
        matches: 0,
        scanned_bytes: 0,
        truncated: false,
        out: String::new(),
    };
    walk_dir_recursive(root, &mut walk)?;

    if walk.matches == 0 {
        walk.out = format!("(no matches for `{}`)", opts.pattern);
    } else if walk.truncated {
        let _ = writeln!(walk.out, "... (capped at {max_matches} matches)");
    }
    let stats = TokenStats::from_bytes(
        walk.scanned_bytes,
        u64::try_from(walk.out.len()).unwrap_or(u64::MAX),
    );
    Ok(GrepResult {
        text: walk.out,
        matches: walk.matches,
        stats,
    })
}

struct DirWalkState<'a> {
    root: &'a Path,
    alts: &'a [Alt<'a>],
    allowed_exts: &'a [String],
    ctx_lines: usize,
    max_matches: usize,
    matches: usize,
    scanned_bytes: u64,
    truncated: bool,
    out: String,
}

fn walk_dir_recursive(dir: &Path, state: &mut DirWalkState<'_>) -> Result<(), InputError> {
    if state.truncated {
        return Ok(());
    }
    let read_dir = fs::read_dir(dir).map_err(|e| InputError::Io {
        path: dir.display().to_string(),
        reason: e.to_string(),
    })?;
    let mut entries = Vec::new();
    for entry in read_dir.flatten() {
        entries.push(entry.path());
    }
    entries.sort();

    for path in entries {
        if state.truncated {
            break;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.is_dir() {
            if SKIP_DIRS.contains(&name) {
                continue;
            }
            walk_dir_recursive(&path, state)?;
            continue;
        }
        if name == ".DS_Store" || !path.is_file() {
            continue;
        }
        if !state.allowed_exts.is_empty() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            if !state.allowed_exts.contains(&ext) {
                continue;
            }
        }
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.len() > MAX_DIR_FILE_BYTES {
            continue;
        }
        let Ok(mut file) = File::open(&path) else {
            continue;
        };
        let mut buf = Vec::new();
        if file
            .by_ref()
            .take(MAX_DIR_FILE_BYTES)
            .read_to_end(&mut buf)
            .is_err()
        {
            continue;
        }
        if buf.iter().take(4096).any(|&b| b == 0) {
            continue;
        }
        state.scanned_bytes = state
            .scanned_bytes
            .saturating_add(u64::try_from(buf.len()).unwrap_or(0));
        let text = match String::from_utf8(buf) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        };
        let rel = path
            .strip_prefix(state.root)
            .unwrap_or(&path)
            .display()
            .to_string();
        search_file_lines(&rel, &text, state);
    }
    Ok(())
}

fn search_file_lines(rel_path: &str, text: &str, state: &mut DirWalkState<'_>) {
    let lines: Vec<&str> = text.lines().collect();
    let mut hits: Vec<usize> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if state.alts.iter().any(|a| a.matches(line)) {
            if state.matches >= state.max_matches {
                state.truncated = true;
                break;
            }
            hits.push(idx);
            state.matches += 1;
        }
    }
    if hits.is_empty() {
        return;
    }
    let mut windows: Vec<(usize, usize)> = Vec::new();
    for &idx in &hits {
        let start = idx.saturating_sub(state.ctx_lines);
        let end = (idx + state.ctx_lines + 1).min(lines.len());
        if let Some(last) = windows.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            continue;
        }
        windows.push((start, end));
    }
    for (start, end) in windows {
        if !state.out.is_empty() {
            state.out.push_str("--\n");
        }
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            let marker = if hits.binary_search(&idx).is_ok() {
                ':'
            } else {
                '-'
            };
            let line_no = idx + 1;
            let clipped = cap_line(line, DEFAULT_MAX_LINE_CHARS);
            let _ = writeln!(state.out, "{rel_path}:{line_no}{marker} {clipped}");
        }
    }
}

fn cap_line(line: &str, max_chars: usize) -> std::borrow::Cow<'_, str> {
    if max_chars == 0 || line.len() <= max_chars || line.chars().count() <= max_chars {
        return std::borrow::Cow::Borrowed(line);
    }
    let mut out: String = line.chars().take(max_chars).collect();
    out.push_str("...");
    std::borrow::Cow::Owned(out)
}

struct Alt<'a> {
    anchored_start: bool,
    anchored_end: bool,
    case_insensitive: bool,
    needle: &'a str,
}

fn compile_alts(pattern: &str, case_insensitive: bool) -> Vec<Alt<'_>> {
    pattern
        .split('|')
        .filter(|s| !s.is_empty())
        .map(|raw| {
            let (anchored_start, s) = match raw.strip_prefix('^') {
                Some(rest) => (true, rest),
                None => (false, raw),
            };
            let (anchored_end, s) = match s.strip_suffix('$') {
                Some(rest) => (true, rest),
                None => (false, s),
            };
            Alt {
                anchored_start,
                anchored_end,
                case_insensitive,
                needle: s,
            }
        })
        .collect()
}

impl Alt<'_> {
    fn matches(&self, line: &str) -> bool {
        if !self.case_insensitive {
            return match (self.anchored_start, self.anchored_end) {
                (true, true) => line == self.needle,
                (true, false) => line.starts_with(self.needle),
                (false, true) => line.ends_with(self.needle),
                (false, false) => line.contains(self.needle),
            };
        }
        let hay = line.as_bytes();
        let ndl = self.needle.as_bytes();
        match (self.anchored_start, self.anchored_end) {
            (true, true) => hay.eq_ignore_ascii_case(ndl),
            (true, false) => hay.len() >= ndl.len() && hay[..ndl.len()].eq_ignore_ascii_case(ndl),
            (false, true) => {
                hay.len() >= ndl.len() && hay[hay.len() - ndl.len()..].eq_ignore_ascii_case(ndl)
            }
            (false, false) => contains_ascii_ci(hay, ndl),
        }
    }
}

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_context_and_supports_anchors_alternation_and_ci() {
        let doc = "Alpha\nBETA\ngamma\ndelta\nepsilon\nzeta\n";
        let r = grep_context(
            doc,
            &GrepOptions {
                pattern: "^beta$|epsilon".to_owned(),
                context_lines: 1,
                max_matches: 10,
                case_insensitive: true,
            },
        );
        assert_eq!(r.matches, 2);
        assert!(r.text.contains("2: BETA"));
        assert!(r.text.contains("5: epsilon"));
        assert!(r.text.contains("1- Alpha"));
        assert!(r.text.contains("3- gamma"));
    }

    #[test]
    fn caps_overlong_lines() {
        let long = format!("prefix {} suffix", "x".repeat(500));
        let r = grep_context(
            &long,
            &GrepOptions {
                pattern: "prefix".to_owned(),
                context_lines: 0,
                max_matches: 5,
                case_insensitive: false,
            },
        );
        assert_eq!(r.matches, 1);
        assert!(r.text.contains("..."));
        assert!(r.text.len() < 360);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn greps_directory_with_extension_filter_and_skips_binary() {
        let dir = std::env::temp_dir().join(format!("jero-mcp-grep-dir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("target")).expect("mkdir target");
        fs::create_dir_all(dir.join("src")).expect("mkdir src");
        fs::write(dir.join("src/a.rs"), "fn alpha() {}\nfn needle_hit() {}\n").expect("write rs");
        fs::write(dir.join("src/b.txt"), "needle_hit in txt\n").expect("write txt");
        fs::write(dir.join("src/bin.rs"), b"needle_hit\x00binary").expect("write bin");
        fs::write(dir.join("target/gen.rs"), "needle_hit in target\n").expect("write target");

        let res = grep_directory(
            &dir,
            &GrepOptions {
                pattern: "needle_hit".to_owned(),
                context_lines: 0,
                max_matches: 10,
                case_insensitive: false,
            },
            Some("rs"),
        )
        .expect("grep dir");
        assert_eq!(res.matches, 1);
        assert!(res.text.contains("src/a.rs:2: fn needle_hit() {}"));
        assert!(!res.text.contains("b.txt"));
        assert!(!res.text.contains("bin.rs"));
        assert!(!res.text.contains("target/gen.rs"));
        let _ = fs::remove_dir_all(&dir);
    }
}
