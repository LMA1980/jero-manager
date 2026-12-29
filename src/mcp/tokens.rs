//! Token-count estimation and cumulative per-tool accounting.
//!
//! Estimates use the conventional `bytes / 4` heuristic (rounded up). The figure is model-agnostic
//! and intentionally conservative for source code and logs, which tokenize at roughly 3-4 bytes per
//! token on current BPE vocabularies.

use std::collections::BTreeMap;
use std::fmt;

/// Average UTF-8 bytes per token used by [`estimate_tokens`].
pub const BYTES_PER_TOKEN: u64 = 4;

/// Estimates the token count of `byte_len` bytes of text (`ceil(bytes / 4)`).
#[must_use]
pub const fn estimate_tokens(byte_len: u64) -> u64 {
    byte_len.div_ceil(BYTES_PER_TOKEN)
}

/// Input/output size accounting attached to every tool result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TokenStats {
    /// Bytes of text supplied to the tool (file contents or inline text).
    pub input_bytes: u64,
    /// Bytes of text returned by the tool (excluding this stats line).
    pub output_bytes: u64,
    /// Estimated tokens of the input (`ceil(input_bytes / 4)`).
    pub est_input_tokens: u64,
    /// Estimated tokens of the output (`ceil(output_bytes / 4)`).
    pub est_output_tokens: u64,
}

impl TokenStats {
    /// Builds stats from raw input and output byte lengths.
    #[must_use]
    pub const fn from_bytes(input_bytes: u64, output_bytes: u64) -> Self {
        Self {
            input_bytes,
            output_bytes,
            est_input_tokens: estimate_tokens(input_bytes),
            est_output_tokens: estimate_tokens(output_bytes),
        }
    }

    /// Builds stats from input and output strings.
    #[must_use]
    pub fn from_texts(input: &str, output: &str) -> Self {
        Self::from_bytes(len_u64(input), len_u64(output))
    }

    /// Estimated tokens saved by forwarding the output instead of the input (saturating).
    #[must_use]
    pub const fn est_saved_tokens(&self) -> u64 {
        self.est_input_tokens.saturating_sub(self.est_output_tokens)
    }

    /// Output size as a percentage reduction of the input (0.0 when the input is empty).
    #[must_use]
    pub fn reduction_pct(&self) -> f64 {
        if self.input_bytes == 0 {
            return 0.0;
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "byte counts below 2^52 convert exactly; the value is a display percentage"
        )]
        let ratio = self.output_bytes as f64 / self.input_bytes as f64;
        (1.0 - ratio) * 100.0
    }
}

impl fmt::Display for TokenStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "stats: input_bytes={} output_bytes={} est_input_tokens={} est_output_tokens={} est_saved_tokens={} reduction={:.1}%",
            self.input_bytes,
            self.output_bytes,
            self.est_input_tokens,
            self.est_output_tokens,
            self.est_saved_tokens(),
            self.reduction_pct()
        )
    }
}

/// Cumulative per-tool token accounting for one server session.
#[derive(Debug, Clone, Default)]
pub struct TokenLedger {
    per_tool: BTreeMap<String, ToolTotals>,
}

/// Aggregated totals for a single tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ToolTotals {
    /// Number of successful calls recorded.
    pub calls: u64,
    /// Sum of [`TokenStats::input_bytes`].
    pub input_bytes: u64,
    /// Sum of [`TokenStats::output_bytes`].
    pub output_bytes: u64,
    /// Sum of [`TokenStats::est_input_tokens`].
    pub est_input_tokens: u64,
    /// Sum of [`TokenStats::est_output_tokens`].
    pub est_output_tokens: u64,
}

impl TokenLedger {
    /// Records one tool invocation.
    pub fn record(&mut self, tool: &str, stats: TokenStats) {
        let entry = self.per_tool.entry(tool.to_owned()).or_default();
        entry.calls = entry.calls.saturating_add(1);
        entry.input_bytes = entry.input_bytes.saturating_add(stats.input_bytes);
        entry.output_bytes = entry.output_bytes.saturating_add(stats.output_bytes);
        entry.est_input_tokens = entry
            .est_input_tokens
            .saturating_add(stats.est_input_tokens);
        entry.est_output_tokens = entry
            .est_output_tokens
            .saturating_add(stats.est_output_tokens);
    }

    /// Returns the totals recorded for `tool`, if any.
    #[must_use]
    pub fn tool(&self, tool: &str) -> Option<ToolTotals> {
        self.per_tool.get(tool).copied()
    }

    /// Returns the totals across all tools.
    #[must_use]
    pub fn total(&self) -> ToolTotals {
        self.per_tool
            .values()
            .fold(ToolTotals::default(), |acc, t| ToolTotals {
                calls: acc.calls.saturating_add(t.calls),
                input_bytes: acc.input_bytes.saturating_add(t.input_bytes),
                output_bytes: acc.output_bytes.saturating_add(t.output_bytes),
                est_input_tokens: acc.est_input_tokens.saturating_add(t.est_input_tokens),
                est_output_tokens: acc.est_output_tokens.saturating_add(t.est_output_tokens),
            })
    }

    /// Renders a compact plain-text report (one line per tool plus a total line).
    #[must_use]
    pub fn render(&self) -> String {
        let mut out =
            String::from("tool calls est_input_tokens est_output_tokens est_saved_tokens\n");
        for (name, t) in &self.per_tool {
            out.push_str(&render_row(name, t));
        }
        out.push_str(&render_row("total", &self.total()));
        out
    }
}

fn render_row(name: &str, t: &ToolTotals) -> String {
    format!(
        "{name} {} {} {} {}\n",
        t.calls,
        t.est_input_tokens,
        t.est_output_tokens,
        t.est_input_tokens.saturating_sub(t.est_output_tokens)
    )
}

/// Byte length of `s` as `u64`.
#[must_use]
pub fn len_u64(s: &str) -> u64 {
    u64::try_from(s.len()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_rounds_up() {
        assert_eq!(estimate_tokens(0), 0);
        assert_eq!(estimate_tokens(1), 1);
        assert_eq!(estimate_tokens(4), 1);
        assert_eq!(estimate_tokens(5), 2);
        assert_eq!(estimate_tokens(4000), 1000);
    }

    #[test]
    fn stats_display_and_savings() {
        let s = TokenStats::from_bytes(4000, 400);
        assert_eq!(s.est_input_tokens, 1000);
        assert_eq!(s.est_output_tokens, 100);
        assert_eq!(s.est_saved_tokens(), 900);
        assert!((s.reduction_pct() - 90.0).abs() < 1e-9);
        let line = s.to_string();
        assert!(line.starts_with("stats: input_bytes=4000 output_bytes=400"));
        assert!(line.ends_with("reduction=90.0%"));
        assert!(TokenStats::default().reduction_pct().abs() < f64::EPSILON);
    }

    #[test]
    fn ledger_accumulates_per_tool_and_total() {
        let mut ledger = TokenLedger::default();
        ledger.record("compress_log", TokenStats::from_bytes(800, 80));
        ledger.record("compress_log", TokenStats::from_bytes(400, 40));
        ledger.record("grep_context", TokenStats::from_bytes(100, 20));
        let c = ledger.tool("compress_log").expect("recorded");
        assert_eq!(c.calls, 2);
        assert_eq!(c.est_input_tokens, 300);
        assert_eq!(c.est_output_tokens, 30);
        let t = ledger.total();
        assert_eq!(t.calls, 3);
        assert_eq!(t.est_input_tokens, 325);
        let report = ledger.render();
        assert!(report.contains("compress_log 2 300 30 270"));
        assert!(report.contains("total 3 325 35 290"));
    }
}
