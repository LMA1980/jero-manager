//! Bounded context-window pattern search for `jero-mcp`.

use std::fmt::Write as _;

use crate::mcp::tokens::TokenStats;

/// Options controlling [`grep_context`].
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

/// Result returned by [`grep_context`].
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
/// Supports `|` alternation and `^` / `$` line anchors on each alternative.
#[must_use]
pub fn grep_context(content: &str, opts: &GrepOptions) -> GrepResult {
    let ctx_lines = opts.context_lines.min(10);
    let max_matches = opts.max_matches.clamp(1, 200);
    let alts: Vec<Alt<'_>> = opts
        .pattern
        .split('|')
        .filter(|s| !s.is_empty())
        .map(|raw| parse_alt(raw, opts.case_insensitive))
        .collect();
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
        let matched = if opts.case_insensitive {
            let lower = line.to_ascii_lowercase();
            alts.iter().any(|a| a.matches(&lower))
        } else {
            alts.iter().any(|a| a.matches(line))
        };
        if matched {
            if hit_indices.len() >= max_matches {
                truncated = true;
                break;
            }
            hit_indices.push(idx);
        }
    }

    if hit_indices.is_empty() {
        let text = format!("(no matches for `{}`)", opts.pattern);
        return GrepResult {
            stats: TokenStats::from_texts(content, &text),
            text,
            matches: 0,
        };
    }

    // Merge overlapping context windows cleanly.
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
            let _ = writeln!(out, "{line_no}{marker} {line}");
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

struct Alt<'a> {
    anchored_start: bool,
    anchored_end: bool,
    needle: String,
    _marker: core::marker::PhantomData<&'a str>,
}

fn parse_alt(raw: &str, case_insensitive: bool) -> Alt<'_> {
    let (anchored_start, s) = match raw.strip_prefix('^') {
        Some(rest) => (true, rest),
        None => (false, raw),
    };
    let (anchored_end, s) = match s.strip_suffix('$') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    let needle = if case_insensitive {
        s.to_ascii_lowercase()
    } else {
        s.to_owned()
    };
    Alt {
        anchored_start,
        anchored_end,
        needle,
        _marker: core::marker::PhantomData,
    }
}

impl Alt<'_> {
    fn matches(&self, line: &str) -> bool {
        match (self.anchored_start, self.anchored_end) {
            (true, true) => line == self.needle,
            (true, false) => line.starts_with(&self.needle),
            (false, true) => line.ends_with(&self.needle),
            (false, false) => line.contains(&self.needle),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_context_and_supports_anchors_and_alternation() {
        let doc = "alpha\nbeta\ngamma\ndelta\nepsilon\nzeta\n";
        let r = grep_context(
            doc,
            &GrepOptions {
                pattern: "^beta$|epsilon".to_owned(),
                context_lines: 1,
                max_matches: 10,
                case_insensitive: false,
            },
        );
        assert_eq!(r.matches, 2);
        assert!(r.text.contains("2: beta"));
        assert!(r.text.contains("5: epsilon"));
        assert!(r.text.contains("1- alpha"));
        assert!(r.text.contains("3- gamma"));
    }
}
