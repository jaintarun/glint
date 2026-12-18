//! Everything-compatible query parser & AST.
//!
//! Syntax contract (Everything 1.4 aligned):
//! - Space = `AND` (lowest precedence)
//! - `|`   = `OR`  (middle precedence, `a|b c` == `(a OR b) AND c`)
//! - `!`   = `NOT` (tightest precedence)
//! - `< >` = grouping (`(` and `)` are literal characters for filenames like `file (1).pdf`)
//! - `"..."` = literal phrase (preserves spaces, `*`, `?`, `!`, `|`, `<`, `>`, `:` as literals)
//! - Modifiers: `path:`, `nopath:`, `case:`, `nocase:`
//! - Filters: `file:`, `folder:`, `ext:`, `size:`, `dm:`, `dc:`, `in:`/`infolder:`, `parent:`, `regex:`

use std::fmt;

use crate::platform::local_utc_offset_secs;

const MAX_PARSE_DEPTH: usize = 64;
const MAX_QUERY_LEAVES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryOptions {
    /// Default ON in Glint (Everything "Match Path"): plain terms match anywhere in full path.
    pub match_path: bool,
    /// Default false (case-insensitive).
    pub case_sensitive: bool,
}

impl Default for QueryOptions {
    fn default() -> Self {
        Self {
            match_path: true,
            case_sensitive: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryError {
    pub message: String,
    pub span: Option<(usize, usize)>,
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for QueryError {}

impl QueryError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            span: None,
        }
    }

    pub fn with_span(msg: impl Into<String>, start: usize, end: usize) -> Self {
        Self {
            message: msg.into(),
            span: Some((start, end)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// Matches all entries (empty query).
    Empty,
    /// Matches zero entries (e.g., invalid slash chain `a//b`).
    Never,
    Leaf(Leaf),
    Not(Box<Expr>),
    And(Vec<Expr>),
    Or(Vec<Expr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafMods {
    pub match_path: bool,
    pub case_sensitive: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSegment {
    Substr(String),
    Prefix(String),
    Suffix(String),
    Exact(String),
    /// Segment containing `*` or `?` wildcards (whole-segment glob).
    Glob(String),
    /// Single-component wildcard (`*`).
    Star,
    /// Multi-component wildcard (`**`).
    GlobStar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeFilter<T> {
    Cmp(NumOp, T),
    Between(Option<T>, Option<T>),
    /// Matches values strictly outside `[lo, hi]` (used for `dm:!=YYYY-MM-DD`).
    NotBetween(T, T),
}

impl RangeFilter<u64> {
    #[inline]
    pub fn matches_u64(&self, v: u64) -> bool {
        match *self {
            RangeFilter::Cmp(op, target) => match op {
                NumOp::Eq => v == target,
                NumOp::Ne => v != target,
                NumOp::Lt => v < target,
                NumOp::Le => v <= target,
                NumOp::Gt => v > target,
                NumOp::Ge => v >= target,
            },
            RangeFilter::Between(lo, hi) => lo.is_none_or(|a| v >= a) && hi.is_none_or(|b| v <= b),
            RangeFilter::NotBetween(lo, hi) => v < lo || v > hi,
        }
    }
}

impl RangeFilter<i64> {
    #[inline]
    pub fn matches_i64(&self, v: i64) -> bool {
        match *self {
            RangeFilter::Cmp(op, target) => match op {
                NumOp::Eq => v == target,
                NumOp::Ne => v != target,
                NumOp::Lt => v < target,
                NumOp::Le => v <= target,
                NumOp::Gt => v > target,
                NumOp::Ge => v >= target,
            },
            RangeFilter::Between(lo, hi) => lo.is_none_or(|a| v >= a) && hi.is_none_or(|b| v <= b),
            RangeFilter::NotBetween(lo, hi) => v < lo || v > hi,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Leaf {
    /// Plain or slash-segmented path/name pattern.
    /// - If `segments.len() == 1` and `mods.match_path == true`, matches entry OR any ancestor.
    /// - If `segments.len() > 1`, matches contiguous (or `**`-bridged) chain of components anywhere
    ///   in the path (in Match Path mode, matches the final matched component AND its descendants!).
    PathTerm {
        raw: String,
        quoted: bool,
        segments: Vec<PathSegment>,
        mods: LeafMods,
    },
    /// Unqualified wildcard token (`*.nib`, `report-??.txt`): matches whole basename.
    WildcardBasename {
        pattern: String,
        case_sensitive: bool,
    },
    /// Regular expression (`regex:...`).
    Regex {
        pattern: String,
        mods: LeafMods,
    },
    /// `file:` (only non-directories).
    FileOnly,
    /// `folder:` (only directories).
    FolderOnly,
    /// `ext:a;b` (lowercased extensions without dot; files only).
    Ext(Vec<String>),
    /// `size:...` (files only).
    Size(RangeFilter<u64>),
    /// `dm:...` (modified unix timestamp seconds).
    DateModified(RangeFilter<i64>),
    /// `dc:...` (birth/creation unix timestamp seconds).
    DateCreated(RangeFilter<i64>),
    /// `in:/abs/path` (descendants of path).
    InFolder(String),
    /// `parent:/abs/path` (direct children of path).
    Parent(String),
}

// --- Lexer ---

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Or,
    Not,
    LAngle,
    RAngle,
    Word {
        text: String,
        /// Entire token was a quoted literal `"..."`.
        quoted: bool,
        /// Value after modifier colon(s) contained quotes (e.g. `case:"*.nib"`).
        value_quoted: bool,
        span: (usize, usize),
    },
}

fn is_range_filter_prefix(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let last_seg = lower.strip_suffix(':').unwrap_or("");
    let key = last_seg.rsplit(':').next().unwrap_or("");
    matches!(key, "size" | "dm" | "dc" | "datemodified" | "datecreated")
}

fn lex(input: &str) -> Result<Vec<Tok>, QueryError> {
    if let Some(pos) = input.find('\0') {
        return Err(QueryError::with_span(
            "query must not contain NUL bytes",
            pos,
            pos + 1,
        ));
    }
    let mut toks = Vec::new();
    let mut chars = input.char_indices().peekable();

    while let Some(&(start_i, ch)) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        match ch {
            '|' => {
                chars.next();
                toks.push(Tok::Or);
            }
            '!' => {
                chars.next();
                toks.push(Tok::Not);
            }
            '<' => {
                chars.next();
                toks.push(Tok::LAngle);
            }
            '>' => {
                chars.next();
                toks.push(Tok::RAngle);
            }
            '"' => {
                chars.next();
                let mut text = String::new();
                let mut end_i = start_i + 1;
                while let Some((ci, c)) = chars.next() {
                    end_i = ci + c.len_utf8();
                    if c == '"' {
                        break;
                    }
                    text.push(c);
                }
                toks.push(Tok::Word {
                    text,
                    quoted: true,
                    value_quoted: true,
                    span: (start_i, end_i),
                });
            }
            _ => {
                // Read a bare token, allowing embedded quoted chunks like `case:"*.nib"`, `in:"/My Dir"`
                let mut text = String::new();
                let mut had_quotes = false;
                let mut end_i = start_i;
                while let Some(&(ci, c)) = chars.peek() {
                    if c.is_whitespace() || c == '|' {
                        break;
                    }
                    // `<` and `>` are grouping brackets EXCEPT right after range-filter prefixes (`size:>5gb`, `dm:<7d`)
                    if matches!(c, '<' | '>') && !is_range_filter_prefix(&text) {
                        break;
                    }
                    if c == '"' {
                        had_quotes = true;
                        chars.next();
                        end_i = ci + 1;
                        while let Some((qci, qc)) = chars.next() {
                            end_i = qci + qc.len_utf8();
                            if qc == '"' {
                                break;
                            }
                            text.push(qc);
                        }
                    } else {
                        chars.next();
                        end_i = ci + c.len_utf8();
                        text.push(c);
                    }
                }
                if !text.is_empty() {
                    let quoted = had_quotes && !text.contains(':');
                    toks.push(Tok::Word {
                        text,
                        quoted,
                        value_quoted: had_quotes,
                        span: (start_i, end_i),
                    });
                }
            }
        }
    }
    Ok(toks)
}

/// Parse an Everything-style query string into an AST using `defaults`.
pub fn parse_query(input: &str, defaults: QueryOptions) -> Result<Expr, QueryError> {
    let toks = lex(input)?;
    if toks.is_empty() {
        return Ok(Expr::Empty);
    }
    let mut p = Parser {
        toks: &toks,
        pos: 0,
        depth: 0,
        leaf_count: 0,
        defaults: LeafMods {
            match_path: defaults.match_path,
            case_sensitive: defaults.case_sensitive,
        },
    };
    let expr = p.parse_and(p.defaults)?;
    Ok(expr)
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    depth: usize,
    leaf_count: usize,
    defaults: LeafMods,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<&'a Tok> {
        let t = self.toks.get(self.pos)?;
        self.pos += 1;
        Some(t)
    }

    fn count_leaves(&mut self, expr: &Expr) -> Result<(), QueryError> {
        match expr {
            Expr::Empty | Expr::Never => Ok(()),
            Expr::Leaf(_) => {
                self.leaf_count += 1;
                if self.leaf_count > MAX_QUERY_LEAVES {
                    return Err(QueryError::new(format!(
                        "query exceeds maximum of {MAX_QUERY_LEAVES} terms"
                    )));
                }
                Ok(())
            }
            Expr::Not(inner) => self.count_leaves(inner),
            Expr::And(parts) | Expr::Or(parts) => {
                for p in parts {
                    self.count_leaves(p)?;
                }
                Ok(())
            }
        }
    }

    // AND has lowest precedence (space-separated items)
    fn parse_and(&mut self, mods: LeafMods) -> Result<Expr, QueryError> {
        let mut parts = Vec::new();
        while let Some(tok) = self.peek() {
            if matches!(tok, Tok::RAngle) {
                if self.depth > 0 {
                    break;
                }
                // Stray top-level `>`: skip gracefully instead of truncating the rest of the query!
                self.next();
                continue;
            }
            if matches!(tok, Tok::Or) {
                self.next();
                continue;
            }
            let item = self.parse_or(mods)?;
            if !matches!(item, Expr::Empty) {
                parts.push(item);
            }
        }
        Ok(match parts.len() {
            0 => Expr::Empty,
            1 => parts.pop().unwrap(),
            _ => Expr::And(parts),
        })
    }

    // OR binds tighter than AND (`a|b c` == `(a | b) AND c`)
    fn parse_or(&mut self, mods: LeafMods) -> Result<Expr, QueryError> {
        let first = self.parse_not(mods)?;
        let mut parts = vec![first];
        while matches!(self.peek(), Some(Tok::Or)) {
            self.next();
            if self.peek().is_none() || matches!(self.peek(), Some(Tok::RAngle | Tok::Or)) {
                break;
            }
            let rhs = self.parse_not(mods)?;
            if !matches!(rhs, Expr::Empty) {
                parts.push(rhs);
            }
        }
        Ok(match parts.len() {
            0 => Expr::Empty,
            1 => parts.pop().unwrap(),
            _ => Expr::Or(parts),
        })
    }

    // NOT binds tightest
    fn parse_not(&mut self, mods: LeafMods) -> Result<Expr, QueryError> {
        let mut neg = false;
        while matches!(self.peek(), Some(Tok::Not)) {
            self.next();
            neg = !neg;
        }
        if self.peek().is_none() || matches!(self.peek(), Some(Tok::RAngle | Tok::Or)) {
            return Ok(Expr::Empty);
        }
        let inner = self.parse_atom(mods)?;
        if matches!(inner, Expr::Empty) {
            return Ok(Expr::Empty);
        }
        if neg {
            Ok(Expr::Not(Box::new(inner)))
        } else {
            Ok(inner)
        }
    }

    fn parse_atom(&mut self, mods: LeafMods) -> Result<Expr, QueryError> {
        match self.next() {
            Some(Tok::LAngle) => {
                if self.depth >= MAX_PARSE_DEPTH {
                    return Err(QueryError::new("query grouping exceeds maximum nesting depth"));
                }
                self.depth += 1;
                let inner = self.parse_and(mods)?;
                self.depth -= 1;
                if matches!(self.peek(), Some(Tok::RAngle)) {
                    self.next();
                }
                Ok(inner)
            }
            Some(Tok::Word {
                text,
                quoted,
                value_quoted,
                span,
            }) => {
                let expr = parse_word(text, *quoted, *value_quoted, mods, *span, 0)?;
                self.count_leaves(&expr)?;
                Ok(expr)
            }
            _ => Ok(Expr::Empty),
        }
    }
}

fn parse_word(
    text: &str,
    quoted: bool,
    value_quoted: bool,
    mut mods: LeafMods,
    span: (usize, usize),
    rec_depth: usize,
) -> Result<Expr, QueryError> {
    if rec_depth >= MAX_PARSE_DEPTH {
        return Err(QueryError::with_span(
            "stacked filter depth exceeds limit",
            span.0,
            span.1,
        ));
    }
    if text.is_empty() {
        return Ok(Expr::Empty);
    }
    if quoted {
        return Ok(build_path_term(text, true, mods));
    }

    // Strip stacked modifiers (`path:`, `nopath:`, `case:`, `nocase:`) and detect known filters.
    let mut rest = text;
    let mut explicit_path_mod: Option<bool> = None;
    loop {
        if let Some(colon) = rest.find(':') {
            let prefix = &rest[..colon];
            let after = &rest[colon + 1..];
            match prefix.to_ascii_lowercase().as_str() {
                "path" => {
                    mods.match_path = true;
                    explicit_path_mod = Some(true);
                    rest = after;
                    if rest.is_empty() {
                        return Ok(Expr::Empty);
                    }
                    continue;
                }
                "nopath" | "no-path" => {
                    mods.match_path = false;
                    explicit_path_mod = Some(false);
                    rest = after;
                    if rest.is_empty() {
                        return Ok(Expr::Empty);
                    }
                    continue;
                }
                "case" => {
                    mods.case_sensitive = true;
                    rest = after;
                    if rest.is_empty() {
                        return Ok(Expr::Empty);
                    }
                    continue;
                }
                "nocase" | "no-case" => {
                    mods.case_sensitive = false;
                    rest = after;
                    if rest.is_empty() {
                        return Ok(Expr::Empty);
                    }
                    continue;
                }
                "file" => {
                    let f = Expr::Leaf(Leaf::FileOnly);
                    if after.is_empty() {
                        return Ok(f);
                    }
                    let sub = parse_word(after, false, value_quoted, mods, span, rec_depth + 1)?;
                    return Ok(Expr::And(vec![f, sub]));
                }
                "folder" => {
                    let f = Expr::Leaf(Leaf::FolderOnly);
                    if after.is_empty() {
                        return Ok(f);
                    }
                    let sub = parse_word(after, false, value_quoted, mods, span, rec_depth + 1)?;
                    return Ok(Expr::And(vec![f, sub]));
                }
                "ext" => {
                    let exts: Vec<String> = after
                        .split([';', ','])
                        .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if exts.is_empty() {
                        return Err(QueryError::with_span(
                            "ext: requires at least one extension",
                            span.0,
                            span.1,
                        ));
                    }
                    return Ok(Expr::Leaf(Leaf::Ext(exts)));
                }
                "size" => {
                    return Ok(Expr::Leaf(Leaf::Size(
                        parse_size_filter(after).map_err(|mut e| {
                            e.span = Some(span);
                            e
                        })?,
                    )));
                }
                "dm" | "datemodified" => {
                    return Ok(Expr::Leaf(Leaf::DateModified(
                        parse_date_filter(after).map_err(|mut e| {
                            e.span = Some(span);
                            e
                        })?,
                    )));
                }
                "dc" | "datecreated" => {
                    return Ok(Expr::Leaf(Leaf::DateCreated(
                        parse_date_filter(after).map_err(|mut e| {
                            e.span = Some(span);
                            e
                        })?,
                    )));
                }
                "in" | "infolder" => {
                    if after.is_empty() {
                        return Err(QueryError::with_span(
                            "in: requires a folder path",
                            span.0,
                            span.1,
                        ));
                    }
                    return Ok(Expr::Leaf(Leaf::InFolder(expand_home(after))));
                }
                "parent" => {
                    if after.is_empty() {
                        return Err(QueryError::with_span(
                            "parent: requires a folder path",
                            span.0,
                            span.1,
                        ));
                    }
                    return Ok(Expr::Leaf(Leaf::Parent(expand_home(after))));
                }
                "regex" => {
                    if after.is_empty() {
                        return Err(QueryError::with_span(
                            "regex: requires a pattern",
                            span.0,
                            span.1,
                        ));
                    }
                    // Gate 1 fix: `regex:` defaults to basename unless explicit `path:regex:`!
                    let regex_mods = LeafMods {
                        match_path: explicit_path_mod.unwrap_or(false),
                        case_sensitive: mods.case_sensitive,
                    };
                    return Ok(Expr::Leaf(Leaf::Regex {
                        pattern: after.to_string(),
                        mods: regex_mods,
                    }));
                }
                _ => break, // Unknown prefix (e.g., filename containing `:`) -> treat as literal token
            }
        } else {
            break;
        }
    }

    if value_quoted {
        return Ok(build_path_term(rest, true, mods));
    }

    // Expand leading `~/` on unquoted path terms
    let expanded = if rest == "~" || rest.starts_with("~/") {
        expand_home(rest)
    } else {
        rest.to_string()
    };

    // Unqualified wildcard without `/` matches whole basename (Everything default!)
    if !expanded.contains('/') && (expanded.contains('*') || expanded.contains('?')) {
        return Ok(Expr::Leaf(Leaf::WildcardBasename {
            pattern: expanded,
            case_sensitive: mods.case_sensitive,
        }));
    }

    Ok(build_path_term(&expanded, false, mods))
}

fn expand_home(path: &str) -> String {
    if path == "~" || path.starts_with("~/") {
        if let Ok(home) = std::env::var("HOME") {
            return format!("{home}{}", &path[1..]);
        }
    }
    path.to_string()
}

fn build_path_term(raw: &str, quoted: bool, mods: LeafMods) -> Expr {
    if raw.contains("//") {
        // Consecutive slashes (e.g. `a//b`, `http://x`) can never match a canonical filesystem path!
        return Expr::Never;
    }
    let segments = segment_path_term(raw, quoted);
    if segments.is_empty() {
        return if raw == "/" { Expr::Empty } else { Expr::Never };
    }
    Expr::Leaf(Leaf::PathTerm {
        raw: raw.to_string(),
        quoted,
        segments,
        mods,
    })
}

/// Segment a path/name token around `/`, preserving Everything/Cardinal slash anchoring:
/// - `foo`     -> `[Substr("foo")]`
/// - `/foo`    -> `[Prefix("foo")]`
/// - `foo/`    -> `[Suffix("foo")]`
/// - `/foo/`   -> `[Exact("foo")]`
/// - `a/b`     -> `[Suffix("a"), Prefix("b")]`
/// - `/a/b`    -> `[Exact("a"), Prefix("b")]`
/// - `a/b/`    -> `[Suffix("a"), Exact("b")]`
/// - `a/b/c`   -> `[Suffix("a"), Exact("b"), Prefix("c")]`
/// - `a/**/b`  -> `[Suffix("a"), GlobStar, Prefix("b")]`
pub fn segment_path_term(raw: &str, quoted: bool) -> Vec<PathSegment> {
    let left_slash = raw.starts_with('/');
    let right_slash = raw.ends_with('/');
    let trimmed = raw.trim_start_matches('/').trim_end_matches('/');
    if trimmed.is_empty() {
        return Vec::new();
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.iter().any(|p| p.is_empty()) {
        // Consecutive internal slashes like `a//b` cannot match any canonical path
        return Vec::new();
    }
    let len = parts.len();
    let mut out = Vec::with_capacity(len);
    for (i, &seg) in parts.iter().enumerate() {
        if !quoted && seg == "**" {
            out.push(PathSegment::GlobStar);
            continue;
        }
        if !quoted && seg == "*" {
            out.push(PathSegment::Star);
            continue;
        }
        if !quoted && (seg.contains('*') || seg.contains('?')) {
            out.push(PathSegment::Glob(seg.to_string()));
            continue;
        }
        let is_first = i == 0;
        let is_last = i + 1 == len;
        let ps = if len == 1 {
            match (left_slash, right_slash) {
                (false, false) => PathSegment::Substr(seg.to_string()),
                (true, false) => PathSegment::Prefix(seg.to_string()),
                (false, true) => PathSegment::Suffix(seg.to_string()),
                (true, true) => PathSegment::Exact(seg.to_string()),
            }
        } else if is_first && !left_slash {
            PathSegment::Suffix(seg.to_string())
        } else if is_last && !right_slash {
            PathSegment::Prefix(seg.to_string())
        } else {
            PathSegment::Exact(seg.to_string())
        };
        out.push(ps);
    }
    out
}

// --- Size & Date Filter Parsing ---

fn parse_size_filter(raw: &str) -> Result<RangeFilter<u64>, QueryError> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return Err(QueryError::new("size: requires a value"));
    }
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    match s.as_str() {
        "empty" => return Ok(RangeFilter::Cmp(NumOp::Eq, 0)),
        "tiny" => return Ok(RangeFilter::Between(Some(0), Some(10 * KB))),
        "small" => return Ok(RangeFilter::Between(Some(10 * KB + 1), Some(100 * KB))),
        "medium" => return Ok(RangeFilter::Between(Some(100 * KB + 1), Some(MB))),
        "large" => return Ok(RangeFilter::Between(Some(MB + 1), Some(16 * MB))),
        "huge" => return Ok(RangeFilter::Between(Some(16 * MB + 1), Some(128 * MB))),
        "gigantic" | "giant" => return Ok(RangeFilter::Between(Some(128 * MB + 1), None)),
        _ => {}
    }

    if let Some((a, b)) = s.split_once("..") {
        let lo = if a.is_empty() { None } else { Some(parse_size_literal(a)?) };
        let hi = if b.is_empty() { None } else { Some(parse_size_literal(b)?) };
        return Ok(RangeFilter::Between(lo, hi));
    }

    let (op, rest) = strip_cmp_op(&s);
    let val = parse_size_literal(rest)?;
    Ok(RangeFilter::Cmp(op, val))
}

fn strip_cmp_op(s: &str) -> (NumOp, &str) {
    if let Some(r) = s.strip_prefix(">=") {
        (NumOp::Ge, r)
    } else if let Some(r) = s.strip_prefix("<=") {
        (NumOp::Le, r)
    } else if let Some(r) = s.strip_prefix("!=") {
        (NumOp::Ne, r)
    } else if let Some(r) = s.strip_prefix('>') {
        (NumOp::Gt, r)
    } else if let Some(r) = s.strip_prefix('<') {
        (NumOp::Lt, r)
    } else if let Some(r) = s.strip_prefix('=') {
        (NumOp::Eq, r)
    } else {
        (NumOp::Eq, s)
    }
}

fn parse_size_literal(s: &str) -> Result<u64, QueryError> {
    let s = s.trim();
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_s, unit_s) = s.split_at(split);
    let num: f64 = num_s
        .parse()
        .map_err(|_| QueryError::new(format!("invalid size number: {s}")))?;
    let mult: u64 = match unit_s.trim() {
        "" | "b" | "byte" | "bytes" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        "t" | "tb" | "tib" => 1024u64.pow(4),
        _ => return Err(QueryError::new(format!("unknown size unit: {unit_s}"))),
    };
    Ok((num * mult as f64).round().clamp(0.0, u64::MAX as f64) as u64)
}

fn parse_date_filter(raw: &str) -> Result<RangeFilter<i64>, QueryError> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return Err(QueryError::new("date filter requires a value"));
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let day = 86_400i64;
    let tz_off = local_utc_offset_secs(now);
    let local_now = now + tz_off;
    let today_start = (local_now - local_now.rem_euclid(day)) - tz_off;
    let today_end = today_start + day - 1;

    match s.as_str() {
        "today" => return Ok(RangeFilter::Between(Some(today_start), Some(today_end))),
        "yesterday" => {
            return Ok(RangeFilter::Between(
                Some(today_start - day),
                Some(today_start - 1),
            ));
        }
        "pastweek" | "lastweek" | "thisweek" => return Ok(RangeFilter::Between(Some(now - 7 * day), None)),
        "pastmonth" | "lastmonth" | "thismonth" => return Ok(RangeFilter::Between(Some(now - 30 * day), None)),
        "pastyear" | "lastyear" | "thisyear" => return Ok(RangeFilter::Between(Some(now - 365 * day), None)),
        _ => {}
    }

    if let Some((a, b)) = s.split_once("..") {
        let lo = if a.is_empty() { None } else { Some(parse_ymd_local_start(a)?) };
        let hi = if b.is_empty() { None } else { Some(parse_ymd_local_start(b)? + day - 1) };
        return Ok(RangeFilter::Between(lo, hi));
    }

    // Relative duration shorthand like `<7d`, `>30d`
    let (op, rest) = strip_cmp_op(&s);
    if let Some(days_str) = rest.strip_suffix('d') {
        if let Ok(days) = days_str.parse::<i64>() {
            let cutoff = now - days * day;
            // `<7d` means modified MORE recently than 7 days ago -> timestamp >= cutoff!
            let flipped = match op {
                NumOp::Lt => NumOp::Gt,
                NumOp::Le => NumOp::Ge,
                NumOp::Gt => NumOp::Lt,
                NumOp::Ge => NumOp::Le,
                other => other,
            };
            return Ok(RangeFilter::Cmp(flipped, cutoff));
        }
    }

    let ts = parse_ymd_local_start(rest)?;
    match op {
        NumOp::Eq => Ok(RangeFilter::Between(Some(ts), Some(ts + day - 1))),
        NumOp::Ne => Ok(RangeFilter::NotBetween(ts, ts + day - 1)),
        NumOp::Gt => Ok(RangeFilter::Cmp(NumOp::Gt, ts + day - 1)),
        NumOp::Le => Ok(RangeFilter::Cmp(NumOp::Le, ts + day - 1)),
        _ => Ok(RangeFilter::Cmp(op, ts)),
    }
}

fn days_in_month(y: i64, m: i64) -> i64 {
    let leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if leap { 29 } else { 28 },
        _ => 0,
    }
}

/// Parse `YYYY-MM-DD` (or `YYYY/MM/DD`) into local midnight Unix seconds with strict calendar validation.
fn parse_ymd_local_start(s: &str) -> Result<i64, QueryError> {
    let parts: Vec<&str> = s.split(['-', '/', '.']).collect();
    if parts.len() != 3 {
        return Err(QueryError::new(format!("invalid date: {s}")));
    }
    let y: i64 = parts[0].parse().map_err(|_| QueryError::new("bad year"))?;
    let m: i64 = parts[1].parse().map_err(|_| QueryError::new("bad month"))?;
    let d: i64 = parts[2].parse().map_err(|_| QueryError::new("bad day"))?;
    let max_d = days_in_month(y, m);
    if max_d == 0 || d < 1 || d > max_d {
        return Err(QueryError::new(format!("out of range date: {s}")));
    }
    let y_adj = y - if m <= 2 { 1 } else { 0 };
    let era = y_adj.div_euclid(400);
    let yoe = y_adj - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    let utc_midnight = days * 86_400;
    let tz_off = local_utc_offset_secs(utc_midnight);
    Ok(utc_midnight - tz_off)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_precedence_or_tighter_than_and() {
        let e = parse_query("foo bar|baz", QueryOptions::default()).unwrap();
        match e {
            Expr::And(parts) => {
                assert_eq!(parts.len(), 2);
                assert!(matches!(parts[1], Expr::Or(_)));
            }
            _ => panic!("expected And(_, Or(_)), got {e:?}"),
        }
    }

    #[test]
    fn parens_are_literal_and_angle_brackets_group() {
        let e = parse_query("file (1).pdf", QueryOptions::default()).unwrap();
        match e {
            Expr::And(parts) => assert_eq!(parts.len(), 2),
            _ => panic!("expected two literal tokens"),
        }
        let g = parse_query("!<foo bar>", QueryOptions::default()).unwrap();
        assert!(matches!(g, Expr::Not(inner) if matches!(*inner, Expr::And(_))));
    }

    #[test]
    fn quoted_wildcard_stays_literal() {
        let e = parse_query("\"*.nib\"", QueryOptions::default()).unwrap();
        match e {
            Expr::Leaf(Leaf::PathTerm { quoted: true, segments, .. }) => {
                assert_eq!(segments, vec![PathSegment::Substr("*.nib".to_string())]);
            }
            _ => panic!("quoted wildcard must remain PathTerm literal, got {e:?}"),
        }
    }

    #[test]
    fn unquoted_wildcard_becomes_basename_glob() {
        let e = parse_query("*.nib", QueryOptions::default()).unwrap();
        assert!(matches!(e, Expr::Leaf(Leaf::WildcardBasename { pattern, .. }) if pattern == "*.nib"));
    }

    #[test]
    fn slash_segmentation_matches_contract() {
        assert_eq!(segment_path_term("/ScanSnap", false), vec![PathSegment::Prefix("ScanSnap".into())]);
        assert_eq!(segment_path_term("ScanSnap/", false), vec![PathSegment::Suffix("ScanSnap".into())]);
        assert_eq!(segment_path_term("/ScanSnap/", false), vec![PathSegment::Exact("ScanSnap".into())]);
        assert_eq!(
            segment_path_term("Contents/Resources", false),
            vec![PathSegment::Suffix("Contents".into()), PathSegment::Prefix("Resources".into())]
        );
        assert_eq!(
            segment_path_term("src/**/main.rs", false),
            vec![
                PathSegment::Suffix("src".into()),
                PathSegment::GlobStar,
                PathSegment::Prefix("main.rs".into()),
            ]
        );
    }
}
