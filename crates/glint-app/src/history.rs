//! Persistent, privacy-respecting search history for Glint.
//!
//! Stored atomically with `0600` permissions in `~/.cache/glint/history.json`.
//! Coalesces intermediate typing prefixes within a short window so history stays
//! clean and high-signal, just like Everything's Search History.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

pub const MAX_HISTORY_ENTRIES: usize = 200;
const PREFIX_COALESCE_WINDOW_SECS: i64 = 5;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HistoryEntry {
    pub query: String,
    pub match_path: bool,
    pub case_sensitive: bool,
    /// `"all"`, `"files"`, or `"folders"`
    pub scope: String,
    pub use_count: u32,
    pub last_used_unix: i64,
}

#[derive(Clone, Debug)]
pub struct SearchHistory {
    path: PathBuf,
    entries: Vec<HistoryEntry>,
}

impl SearchHistory {
    pub fn default_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        PathBuf::from(home).join(".cache/glint/history.json")
    }

    pub fn load_default() -> Self {
        Self::load(Self::default_path())
    }

    pub fn load(path: PathBuf) -> Self {
        let entries = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<HistoryEntry>>(&s).ok())
            .unwrap_or_default();
        Self { path, entries }
    }

    #[cfg(test)]
    pub fn entries(&self) -> &[HistoryEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Record a query into history.
    ///
    /// - Skips empty queries, and skips single-character queries unless `explicit` is true.
    /// - Deduplicates identical `(query, match_path, case_sensitive, scope)` tuples,
    ///   incrementing `use_count` and moving them to the top.
    /// - When `!explicit`, coalesces rapid prefix edits within 5 seconds so typing
    ///   `scansnap` doesn't leave behind `scans`, `scansn`, `scansna`.
    pub fn record(
        &mut self,
        query: &str,
        match_path: bool,
        case_sensitive: bool,
        scope: &str,
        explicit: bool,
    ) -> bool {
        self.record_at(query, match_path, case_sensitive, scope, explicit, now_unix())
    }

    pub fn record_at(
        &mut self,
        query: &str,
        match_path: bool,
        case_sensitive: bool,
        scope: &str,
        explicit: bool,
        now: i64,
    ) -> bool {
        let trimmed = query.trim();
        if trimmed.is_empty() || (!explicit && trimmed.chars().count() < 2) {
            return false;
        }

        // 1. Exact match already in history? Promote to front & bump use_count.
        if let Some(pos) = self.entries.iter().position(|e| {
            e.query == trimmed
                && e.match_path == match_path
                && e.case_sensitive == case_sensitive
                && e.scope == scope
        }) {
            let mut entry = self.entries.remove(pos);
            entry.use_count = entry.use_count.saturating_add(1);
            entry.last_used_unix = now;
            self.entries.insert(0, entry);
            let _ = self.save();
            return true;
        }

        // 2. Coalesce rapid prefix typing on the top item when recorded via settle timer.
        if !explicit {
            if let Some(top) = self.entries.first_mut() {
                let same_flags = top.match_path == match_path
                    && top.case_sensitive == case_sensitive
                    && top.scope == scope;
                let within_window = (now - top.last_used_unix).abs() <= PREFIX_COALESCE_WINDOW_SECS;
                if same_flags
                    && within_window
                    && (trimmed.starts_with(&top.query) || top.query.starts_with(trimmed))
                {
                    top.query = trimmed.to_string();
                    top.last_used_unix = now;
                    let _ = self.save();
                    return true;
                }
            }
        }

        // 3. Insert new most-recent entry and trim to cap.
        self.entries.insert(
            0,
            HistoryEntry {
                query: trimmed.to_string(),
                match_path,
                case_sensitive,
                scope: scope.to_string(),
                use_count: 1,
                last_used_unix: now,
            },
        );
        if self.entries.len() > MAX_HISTORY_ENTRIES {
            self.entries.truncate(MAX_HISTORY_ENTRIES);
        }
        let _ = self.save();
        true
    }

    /// Filter history entries by case-insensitive substring match against `needle`.
    /// Returns `(original_index, &HistoryEntry)` pairs ordered most-recent-first.
    pub fn filtered(&self, needle: &str, limit: usize) -> Vec<(usize, &HistoryEntry)> {
        let q = needle.trim().to_lowercase();
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| q.is_empty() || e.query.to_lowercase().contains(&q))
            .take(limit)
            .collect()
    }

    pub fn remove_at(&mut self, idx: usize) -> bool {
        if idx < self.entries.len() {
            self.entries.remove(idx);
            let _ = self.save();
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self) {
        if !self.entries.is_empty() {
            self.entries.clear();
            let _ = self.save();
        }
    }

    fn save(&self) -> std::io::Result<()> {
        save_atomic_private(&self.path, &self.entries)
    }
}

pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub fn format_relative_time(unix_secs: i64) -> String {
    let delta = now_unix().saturating_sub(unix_secs);
    if delta < 45 {
        "just now".to_string()
    } else if delta < 3600 {
        format!("{}m ago", (delta / 60).max(1))
    } else if delta < 86_400 {
        format!("{}h ago", delta / 3600)
    } else if delta < 86_400 * 7 {
        format!("{}d ago", delta / 86_400)
    } else {
        unsafe {
            let t = unix_secs as libc::time_t;
            let mut tm: libc::tm = std::mem::zeroed();
            if libc::localtime_r(&t, &mut tm).is_null() {
                return "—".to_string();
            }
            format!(
                "{:04}-{:02}-{:02}",
                tm.tm_year + 1900,
                tm.tm_mon + 1,
                tm.tm_mday
            )
        }
    }
}

fn save_atomic_private(path: &Path, entries: &[HistoryEntry]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let json = serde_json::to_vec_pretty(entries)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let write_res = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(&json)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }

    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn dedup_coalesce_filter_and_private_roundtrip() {
        let dir = std::env::temp_dir().join(format!("glint_hist_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("history.json");

        let mut h = SearchHistory::load(path.clone());
        assert!(h.is_empty());

        // Single-char implicit ignored; explicit allowed
        assert!(!h.record_at("a", true, false, "all", false, 1000));
        assert!(h.is_empty());

        // Prefix typing within 5s coalesces cleanly
        assert!(h.record_at("scansn", true, false, "all", false, 1000));
        assert!(h.record_at("scansnap", true, false, "all", false, 1003));
        assert_eq!(h.len(), 1);
        assert_eq!(h.entries()[0].query, "scansnap");

        // Distinct query inserts at front
        assert!(h.record_at("Contents/Resources .nib", true, false, "all", true, 1010));
        assert_eq!(h.len(), 2);
        assert_eq!(h.entries()[0].query, "Contents/Resources .nib");

        // Re-running older query promotes it & increments use_count
        assert!(h.record_at("scansnap", true, false, "all", true, 1020));
        assert_eq!(h.len(), 2);
        assert_eq!(h.entries()[0].query, "scansnap");
        assert_eq!(h.entries()[0].use_count, 2);

        // Filtering works case-insensitively
        let f = h.filtered("nib", 10);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].1.query, "Contents/Resources .nib");

        // Permissions are private 0600 and reload matches
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let reloaded = SearchHistory::load(path.clone());
        assert_eq!(reloaded.entries(), h.entries());

        // Remove and clear
        assert!(h.remove_at(0));
        assert_eq!(h.len(), 1);
        h.clear();
        assert!(h.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
