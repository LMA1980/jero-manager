//! Deterministic build, test, clippy, and CI log compression for `jero-mcp` (`#201`).

use std::collections::BTreeMap;

use crate::mcp::tokens::TokenStats;

/// Hint controlling log parsing heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogHint {
    /// Detect log kind automatically from line contents.
    #[default]
    Auto,
    /// `cargo build` / `cargo check` / `rustc` diagnostics.
    Cargo,
    /// `cargo test` output.
    Test,
    /// `cargo clippy` output.
    Clippy,
    /// Generic CI runner output.
    Ci,
    /// Generic unstructured text log.
    Generic,
}

impl LogHint {
    /// Parses an optional hint string from MCP tool arguments.
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("cargo" | "rustc" | "build") => Self::Cargo,
            Some("test") => Self::Test,
            Some("clippy") => Self::Clippy,
            Some("ci") => Self::Ci,
            Some("generic") => Self::Generic,
            _ => Self::Auto,
        }
    }
}

/// Options governing [`compress_log`].
#[derive(Debug, Clone, Copy)]
pub struct CompressOptions {
    /// Log kind hint.
    pub hint: LogHint,
    /// Maximum lines emitted in the compressed output.
    pub max_lines: usize,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            hint: LogHint::Auto,
            max_lines: 120,
        }
    }
}

/// Result returned by [`compress_log`].
#[derive(Debug, Clone)]
pub struct CompressedLog {
    /// Distilled diagnostic summary text.
    pub text: String,
    /// Input/output byte and token-estimate accounting.
    pub stats: TokenStats,
    /// Number of unique error/warning groups preserved.
    pub diagnostic_groups: usize,
    /// Number of failing test names preserved.
    pub failed_tests: usize,
}

#[derive(Default)]
struct DiagEntry {
    count: usize,
    spans: Vec<String>,
    header: String,
}

/// Strips ANSI escape sequences (CSI and OSC) from a log line.
#[must_use]
pub fn strip_ansi(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'[' => {
                    i += 2;
                    while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                    continue;
                }
                b']' => {
                    i += 2;
                    while i < bytes.len() && bytes[i] != 0x07 {
                        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == 0x07 {
                        i += 1;
                    }
                    continue;
                }
                _ => {}
            }
        }
        let rest = &line[i..];
        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Returns `true` when `text` appears to be a build, test, or CI log suitable for pre-compression.
#[must_use]
pub fn looks_like_log(text: &str) -> bool {
    let mut hits = 0_u32;
    for line in text.lines().take(200) {
        let t = line.trim_start();
        if t.starts_with("Compiling ")
            || t.starts_with("Checking ")
            || t.starts_with("Finished ")
            || t.starts_with("Downloading ")
            || t.starts_with("Running ")
            || t.starts_with("error[")
            || t.starts_with("error:")
            || t.starts_with("warning:")
            || t.starts_with("test ")
            || t.starts_with("test result:")
            || t.contains("panicked at")
            || t.contains("--> ")
        {
            hits += 1;
            if hits >= 2 {
                return true;
            }
        }
    }
    false
}

/// Compresses build, compiler, clippy, test, and CI logs deterministically without calling a model.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn compress_log(raw: &str, opts: CompressOptions) -> CompressedLog {
    let max_lines = opts.max_lines.clamp(16, 1000);
    let mut progress_compiling = 0_usize;
    let mut progress_downloading = 0_usize;
    let mut progress_passing_tests = 0_usize;
    let mut diags: BTreeMap<String, DiagEntry> = BTreeMap::new();
    let mut failed_tests: Vec<String> = Vec::new();
    let mut panic_lines: Vec<String> = Vec::new();
    let mut summaries: Vec<String> = Vec::new();
    let mut other_highlights: Vec<String> = Vec::new();
    let mut repeated_lines: BTreeMap<String, usize> = BTreeMap::new();

    let lines: Vec<String> = raw.lines().map(strip_ansi).collect();
    let mut i = 0_usize;
    let mut in_failures_list = false;
    let mut in_panic_block = false;
    let mut panic_budget = 0_usize;

    while i < lines.len() {
        let line = lines[i].trim_end();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            in_panic_block = false;
            i += 1;
            continue;
        }

        if let Some(kind) = classify_progress_line(trimmed) {
            match kind {
                ProgressKind::Compiling => progress_compiling += 1,
                ProgressKind::Downloading => progress_downloading += 1,
                ProgressKind::PassingTest => progress_passing_tests += 1,
            }
            i += 1;
            continue;
        }

        if trimmed == "failures:" {
            in_failures_list = true;
            i += 1;
            continue;
        }

        if is_summary_line(trimmed) {
            in_failures_list = false;
            in_panic_block = false;
            summaries.push(trimmed.to_owned());
            i += 1;
            continue;
        }

        if trimmed.contains("panicked at")
            || trimmed.contains("assertion `")
            || trimmed.contains("assertion failed")
        {
            in_panic_block = true;
            panic_budget = 6;
            panic_lines.push(truncate_line(trimmed, 240));
            i += 1;
            continue;
        }

        if in_panic_block && panic_budget > 0 {
            panic_lines.push(truncate_line(trimmed, 240));
            panic_budget -= 1;
            i += 1;
            continue;
        }

        if trimmed.starts_with("test ") && trimmed.ends_with("... FAILED") {
            failed_tests.push(trimmed.to_owned());
            i += 1;
            continue;
        }

        if in_failures_list && trimmed.starts_with("---- ") && trimmed.ends_with(" ----") {
            failed_tests.push(trimmed.to_owned());
            i += 1;
            continue;
        }

        if is_diag_header(trimmed) {
            let key = normalize_diag_key(trimmed);
            let mut span: Option<String> = None;
            let mut look = i + 1;
            while look < lines.len() && look <= i + 3 {
                let next_t = lines[look].trim();
                if let Some(loc) = next_t.strip_prefix("--> ") {
                    span = Some(loc.trim().to_owned());
                    break;
                }
                if is_diag_header(next_t) {
                    break;
                }
                look += 1;
            }
            let entry = diags.entry(key).or_insert_with(|| DiagEntry {
                count: 0,
                spans: Vec::new(),
                header: truncate_line(trimmed, 220),
            });
            entry.count += 1;
            if let Some(loc) = span
                && entry.spans.len() < 3
                && !entry.spans.contains(&loc)
            {
                entry.spans.push(loc);
            }
            i += 1;
            continue;
        }

        if trimmed.contains("FAILED")
            || trimmed.contains("ERROR")
            || trimmed.contains("FATAL")
            || trimmed.contains("exit code")
            || trimmed.contains("exit status")
            || trimmed.starts_with("Caused by:")
            || trimmed.starts_with("= note:")
            || (opts.hint == LogHint::Generic && !trimmed.is_empty())
        {
            if let Some(count) = repeated_lines.get_mut(trimmed) {
                *count += 1;
            } else if repeated_lines.len() < 200 {
                let norm = truncate_line(trimmed, 220);
                repeated_lines.insert(norm.clone(), 1);
                other_highlights.push(norm);
            }
        }
        i += 1;
    }

    let mut out_lines: Vec<String> = Vec::new();
    if progress_compiling > 0 || progress_downloading > 0 || progress_passing_tests > 0 {
        out_lines.push(format!(
            "[collapsed] compiling/checking={progress_compiling} downloading={progress_downloading} passing_tests={progress_passing_tests} input_lines={}",
            lines.len()
        ));
    }

    let mut diag_entries: Vec<&DiagEntry> = diags.values().collect();
    diag_entries.sort_by(|a, b| {
        let a_err = a.header.starts_with("error");
        let b_err = b.header.starts_with("error");
        b_err
            .cmp(&a_err)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.header.cmp(&b.header))
    });
    let diagnostic_groups = diag_entries.len();
    if !diag_entries.is_empty() {
        out_lines.push(format!("[diagnostics] groups={diagnostic_groups}"));
        for entry in diag_entries {
            if out_lines.len() + summaries.len() + 2 >= max_lines {
                break;
            }
            if entry.spans.is_empty() {
                out_lines.push(format!("  (x{}) {}", entry.count, entry.header));
            } else {
                out_lines.push(format!(
                    "  (x{}) {} [{}]",
                    entry.count,
                    entry.header,
                    entry.spans.join(", ")
                ));
            }
        }
    }

    let failed_count = failed_tests.len();
    if !failed_tests.is_empty() {
        out_lines.push(format!("[failed_tests] count={failed_count}"));
        for t in failed_tests.iter().take(40) {
            if out_lines.len() + summaries.len() + 2 >= max_lines {
                break;
            }
            out_lines.push(format!("  {t}"));
        }
    }

    if !panic_lines.is_empty() {
        out_lines.push("[panics]".to_owned());
        for p in panic_lines.iter().take(30) {
            if out_lines.len() + summaries.len() + 2 >= max_lines {
                break;
            }
            out_lines.push(format!("  {p}"));
        }
    }

    if !other_highlights.is_empty() && out_lines.len() + summaries.len() + 2 < max_lines {
        out_lines.push("[highlights]".to_owned());
        for h in other_highlights.iter().take(30) {
            if out_lines.len() + summaries.len() + 2 >= max_lines {
                break;
            }
            let c = repeated_lines.get(h).copied().unwrap_or(1);
            if c > 1 {
                out_lines.push(format!("  (x{c}) {h}"));
            } else {
                out_lines.push(format!("  {h}"));
            }
        }
    }

    if !summaries.is_empty() {
        out_lines.push("[summary]".to_owned());
        let tail_start = summaries.len().saturating_sub(12);
        for s in &summaries[tail_start..] {
            if out_lines.len() >= max_lines {
                break;
            }
            out_lines.push(format!("  {s}"));
        }
    }

    if out_lines.is_empty() {
        let head = lines.len().min(max_lines / 2);
        for l in &lines[..head] {
            out_lines.push(truncate_line(l.trim_end(), 220));
        }
        if lines.len() > head {
            out_lines.push(format!("... ({} lines omitted) ...", lines.len() - head));
            let tail = lines.len().saturating_sub(max_lines / 4);
            for l in &lines[tail.max(head)..] {
                out_lines.push(truncate_line(l.trim_end(), 220));
            }
        }
    }

    let text = out_lines.join("\n");
    let stats = TokenStats::from_texts(raw, &text);
    CompressedLog {
        text,
        stats,
        diagnostic_groups,
        failed_tests: failed_count,
    }
}

enum ProgressKind {
    Compiling,
    Downloading,
    PassingTest,
}

fn classify_progress_line(trimmed: &str) -> Option<ProgressKind> {
    if trimmed.starts_with("Compiling ")
        || trimmed.starts_with("Checking ")
        || trimmed.starts_with("Documenting ")
        || trimmed.starts_with("Building ")
        || trimmed.starts_with("Fresh ")
        || trimmed.starts_with("Running `")
    {
        return Some(ProgressKind::Compiling);
    }
    if trimmed.starts_with("Downloading ")
        || trimmed.starts_with("Downloaded ")
        || trimmed.starts_with("Locking ")
    {
        return Some(ProgressKind::Downloading);
    }
    if trimmed.starts_with("test ") && trimmed.ends_with("... ok") {
        return Some(ProgressKind::PassingTest);
    }
    None
}

fn is_summary_line(trimmed: &str) -> bool {
    trimmed.starts_with("test result:")
        || trimmed.starts_with("Finished ")
        || trimmed.starts_with("error: could not compile")
        || trimmed.starts_with("error: test failed")
        || trimmed.starts_with("error: aborting due to")
        || trimmed.starts_with("warning: `") && trimmed.contains("generated ")
        || trimmed.starts_with("All stages completed")
        || trimmed.starts_with("Command exited with code")
}

fn is_diag_header(trimmed: &str) -> bool {
    trimmed.starts_with("error[")
        || (trimmed.starts_with("error:")
            && !trimmed.starts_with("error: could not compile")
            && !trimmed.starts_with("error: aborting due to")
            && !trimmed.starts_with("error: test failed"))
        || (trimmed.starts_with("warning:") && !trimmed.starts_with("warning: `"))
        || trimmed.starts_with("warning[")
}

fn normalize_diag_key(header: &str) -> String {
    // Collapse quoted identifiers/paths only minimally so distinct lints/messages stay separate.
    header.trim().to_ascii_lowercase()
}

fn truncate_line(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_owned();
    }
    let mut out: String = s.chars().take(max_chars).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fmt::Write as _;

    #[test]
    fn compresses_cargo_clippy_and_test_logs() {
        let mut log = String::new();
        for i in 0..80 {
            let _ = writeln!(log, "   Compiling crate-{i} v0.1.0 (/tmp/c{i})");
        }
        for i in 0..120 {
            let _ = writeln!(log, "test module::case_{i} ... ok");
        }
        log.push_str("\x1b[31merror[E0308]\x1b[0m: mismatched types\n");
        log.push_str("  --> src/foo.rs:12:5\n");
        log.push_str("error[E0308]: mismatched types\n");
        log.push_str("  --> src/bar.rs:44:9\n");
        log.push_str("warning: unused variable: `x`\n");
        log.push_str("  --> src/baz.rs:7:9\n");
        log.push_str("test module::broken ... FAILED\n");
        log.push_str("thread 'module::broken' panicked at src/baz.rs:10:5:\n");
        log.push_str("assertion `left == right` failed\n");
        log.push_str("test result: FAILED. 120 passed; 1 failed; 0 ignored\n");
        log.push_str("error: could not compile `demo` (lib) due to 1 previous error\n");

        let res = compress_log(&log, CompressOptions::default());
        assert!(res.text.contains("error[E0308]"));
        assert!(res.text.contains("(x2)"));
        assert!(res.text.contains("src/foo.rs:12:5"));
        assert!(res.text.contains("src/bar.rs:44:9"));
        assert!(res.text.contains("module::broken ... FAILED"));
        assert!(res.text.contains("test result: FAILED"));
        assert!(res.text.contains("could not compile"));
        assert!(!res.text.contains("\x1b["));
        assert!(
            res.stats.reduction_pct() > 75.0,
            "pct={}",
            res.stats.reduction_pct()
        );
        assert_eq!(res.diagnostic_groups, 2);
        assert_eq!(res.failed_tests, 1);
    }
}
