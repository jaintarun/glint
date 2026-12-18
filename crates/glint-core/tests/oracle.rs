//! Differential Oracle Test Suite (10,000+ generated queries + adversarial edge cases).
//!
//! The reference oracle below is COMPLETELY INDEPENDENT from `glint-core`'s parser,
//! folder, bit-sliced filter, CSR postings, Shift-And NFA, and subtree pruning:
//! it reconstructs every entry's full component path `S = "/" + comps.join("/") + "/"`
//! and evaluates queries directly with simple, brute-force scalar code.

use std::sync::Arc;

use glint_core::walk::{
    DirListing, FLAG_SIZE_VALID, KIND_DIR, KIND_FILE, NONE, RawEntry, WalkResult, WalkStats,
};
use glint_core::{
    QueryOptions, SearchEngine, Snapshot, SnapshotBuildMeta, SortDir, SortKey, SortSpec,
    build_snapshot_bytes,
};

/// Independent reference folder (does NOT call `glint_core::fold`) to ensure zero shared code
/// between the oracle and the engine under test.
fn oracle_fold(s: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    let mut lowered = String::with_capacity(s.len());
    for ch in s.nfc() {
        match ch {
            'ß' | 'ẞ' => lowered.push_str("ss"),
            'ς' => lowered.push('σ'),
            c => {
                for lc in c.to_lowercase() {
                    lowered.push(lc);
                }
            }
        }
    }
    lowered.nfc().collect()
}

fn oracle_nfc(s: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    s.nfc().collect()
}

// --- Synthetic Tree Builder for Tests ---

struct TreeNode {
    name: String,
    is_dir: bool,
    size: u64,
    mtime: i64,
    crtime: i64,
    children: Vec<TreeNode>,
}

impl TreeNode {
    fn dir(name: &str, children: Vec<TreeNode>) -> Self {
        Self {
            name: name.to_string(),
            is_dir: true,
            size: 0,
            mtime: 1_700_000_000,
            crtime: 1_690_000_000,
            children,
        }
    }

    fn file(name: &str, size: u64, mtime: i64, crtime: i64) -> Self {
        Self {
            name: name.to_string(),
            is_dir: false,
            size,
            mtime,
            crtime,
            children: Vec::new(),
        }
    }
}

fn tree_to_walk(root_children: &[TreeNode]) -> WalkResult {
    let mut listings: Vec<DirListing> = Vec::new();
    fn emit(children: &[TreeNode], listings: &mut Vec<DirListing>) -> u32 {
        let id = listings.len() as u32;
        listings.push(DirListing {
            id,
            dir_inode: (id as u64) + 100,
            incomplete: false,
            names: Vec::new(),
            entries: Vec::new(),
        });

        let mut raw_entries = Vec::new();
        let mut names = Vec::new();
        for ch in children {
            let child_dir = if ch.is_dir {
                emit(&ch.children, listings)
            } else {
                NONE
            };
            let off = names.len() as u32;
            names.extend_from_slice(ch.name.as_bytes());
            let kf = if ch.is_dir {
                KIND_DIR
            } else {
                KIND_FILE | FLAG_SIZE_VALID
            };
            raw_entries.push(RawEntry {
                name_off: off,
                name_len: ch.name.len() as u16,
                kind_flags: kf,
                maybe_empty: false,
                size: ch.size,
                mtime: ch.mtime,
                crtime: ch.crtime,
                inode: (off as u64) + 1000,
                child_dir,
            });
        }
        listings[id as usize].names = names;
        listings[id as usize].entries = raw_entries;
        id
    }
    emit(root_children, &mut listings);
    WalkResult {
        listings,
        stats: WalkStats::default(),
    }
}

// --- Independent Naive Full-Path Reference Oracle ---

#[allow(dead_code)]
struct OracleEntry {
    /// Full canonical path `"/a/b/c"` derived directly from `TreeNode` (NOT from `Snapshot`!).
    full_path: String,
    comps: Vec<String>,
    /// Folded `S = "/" + folded_comps.join("/") + "/"`
    folded_slashed: String,
    /// NFC case-preserving `S = "/" + nfc_comps.join("/") + "/"`
    nfc_slashed: String,
    folded_basename: String,
    nfc_basename: String,
    is_dir: bool,
    size: u64,
    mtime: i64,
    crtime: i64,
}

struct NaiveOracle {
    entries: Vec<OracleEntry>,
}

impl NaiveOracle {
    /// Derive all expected paths, metadata, and component-wise DFS PathAsc order DIRECTLY from
    /// the original `TreeNode` source (ZERO reliance on `Snapshot`!).
    fn from_tree(root_children: &[TreeNode]) -> Self {
        let mut entries = Vec::new();
        fn walk_dir(children: &[TreeNode], prefix: &[String], out: &mut Vec<OracleEntry>) {
            let mut order: Vec<usize> = (0..children.len()).collect();
            order.sort_by(|&a, &b| {
                oracle_fold(&children[a].name)
                    .cmp(&oracle_fold(&children[b].name))
                    .then_with(|| children[a].name.as_bytes().cmp(children[b].name.as_bytes()))
            });
            // Emit direct children block first (matches DFS directory-block PathAsc order!)
            let mut subdirs: Vec<(usize, Vec<String>)> = Vec::new();
            for &idx in &order {
                let ch = &children[idx];
                let mut comps = prefix.to_vec();
                comps.push(ch.name.clone());
                let full_path = format!("/{}", comps.join("/"));
                let folded_comps: Vec<String> = comps.iter().map(|c| oracle_fold(c)).collect();
                let nfc_comps: Vec<String> = comps.iter().map(|c| oracle_nfc(c)).collect();
                let folded_slashed = format!("/{}/", folded_comps.join("/"));
                let nfc_slashed = format!("/{}/", nfc_comps.join("/"));
                let folded_basename = folded_comps.last().cloned().unwrap_or_default();
                let nfc_basename = nfc_comps.last().cloned().unwrap_or_default();
                out.push(OracleEntry {
                    full_path,
                    comps: comps.clone(),
                    folded_slashed,
                    nfc_slashed,
                    folded_basename,
                    nfc_basename,
                    is_dir: ch.is_dir,
                    size: ch.size,
                    mtime: ch.mtime,
                    crtime: ch.crtime,
                });
                if ch.is_dir {
                    subdirs.push((idx, comps));
                }
            }
            for (idx, comps) in subdirs {
                walk_dir(&children[idx].children, &comps, out);
            }
        }
        walk_dir(root_children, &[], &mut entries);
        Self { entries }
    }

    fn eval_simple_term(&self, e: &OracleEntry, term: &str, match_path: bool, case_sensitive: bool) -> bool {
        if term.is_empty() {
            return true;
        }
        if term.contains("/**") || term.starts_with("**/") {
            return naive_globstar_match(&e.comps, term, match_path, case_sensitive);
        }
        let needle = if case_sensitive {
            oracle_nfc(term)
        } else {
            oracle_fold(term)
        };
        if match_path {
            let hay = if case_sensitive {
                &e.nfc_slashed
            } else {
                &e.folded_slashed
            };
            hay.contains(&needle)
        } else if !term.contains('/') {
            let hay = if case_sensitive {
                &e.nfc_basename
            } else {
                &e.folded_basename
            };
            hay.contains(&needle)
        } else {
            let hay = if case_sensitive {
                &e.nfc_slashed
            } else {
                &e.folded_slashed
            };
            let trimmed = needle.trim_end_matches('/');
            let must_end_exact = needle.ends_with('/');
            if must_end_exact {
                hay.ends_with(&needle)
            } else {
                let base_hay = if case_sensitive {
                    &e.nfc_basename
                } else {
                    &e.folded_basename
                };
                if let Some(last_slash) = trimmed.rfind('/') {
                    let dir_part = &trimmed[..=last_slash];
                    let base_prefix = &trimmed[last_slash + 1..];
                    if !base_hay.starts_with(base_prefix) {
                        return false;
                    }
                    let dir_slashed = &hay[..hay.len() - base_hay.len() - 1];
                    dir_slashed.ends_with(dir_part)
                } else {
                    base_hay.starts_with(trimmed)
                }
            }
        }
    }
}

fn engine_paths(snap: &Snapshot, ids: &[u32]) -> Vec<String> {
    ids.iter()
        .map(|&id| {
            let (d, f) = snap.entry_path_parts(id as usize);
            if d == "/" {
                format!("/{f}")
            } else {
                format!("{d}/{f}")
            }
        })
        .collect()
}

fn naive_globstar_match(comps: &[String], term: &str, match_path: bool, case_sensitive: bool) -> bool {
    let fcomps: Vec<String> = comps
        .iter()
        .map(|c| {
            if case_sensitive {
                oracle_nfc(c)
            } else {
                oracle_fold(c)
            }
        })
        .collect();
    let fterm = if case_sensitive {
        oracle_nfc(term)
    } else {
        oracle_fold(term)
    };

    let left_slash = fterm.starts_with('/');
    let right_slash = fterm.ends_with('/');
    let parts: Vec<&str> = fterm.trim_matches('/').split('/').collect();
    let len = parts.len();

    enum Pat<'a> {
        GlobStar,
        Star,
        Substr(&'a str),
        Prefix(&'a str),
        Suffix(&'a str),
        Exact(&'a str),
    }

    let mut pats = Vec::new();
    for (i, &p) in parts.iter().enumerate() {
        if p == "**" {
            pats.push(Pat::GlobStar);
        } else if p == "*" {
            pats.push(Pat::Star);
        } else if len == 1 {
            pats.push(match (left_slash, right_slash) {
                (false, false) => Pat::Substr(p),
                (true, false) => Pat::Prefix(p),
                (false, true) => Pat::Suffix(p),
                (true, true) => Pat::Exact(p),
            });
        } else if i == 0 && !left_slash {
            pats.push(Pat::Suffix(p));
        } else if i + 1 == len && !right_slash {
            pats.push(Pat::Prefix(p));
        } else {
            pats.push(Pat::Exact(p));
        }
    }

    fn seg_ok(comp: &str, pat: &Pat<'_>) -> bool {
        match pat {
            Pat::Star | Pat::GlobStar => true,
            Pat::Substr(s) => comp.contains(s),
            Pat::Prefix(s) => comp.starts_with(s),
            Pat::Suffix(s) => comp.ends_with(s),
            Pat::Exact(s) => comp == *s,
        }
    }

    // Match `pats[pi..]` against `fcomps[ci..end]` (must consume all of `pats`, ending at `end`)
    fn match_at(fcomps: &[String], ci: usize, end: usize, pats: &[Pat<'_>], pi: usize) -> bool {
        if pi == pats.len() {
            return ci == end;
        }
        match pats[pi] {
            Pat::GlobStar => {
                // If trailing `**`: requires at least one descendant component (strict descendant)
                if pi + 1 == pats.len() {
                    return ci < end;
                }
                // Otherwise `**` matches 0 or more intervening components
                for k in ci..=end {
                    if match_at(fcomps, k, end, pats, pi + 1) {
                        return true;
                    }
                }
                false
            }
            _ => {
                if ci >= end {
                    return false;
                }
                seg_ok(&fcomps[ci], &pats[pi]) && match_at(fcomps, ci + 1, end, pats, pi + 1)
            }
        }
    }

    let end_range = if match_path {
        1..=fcomps.len()
    } else {
        fcomps.len()..=fcomps.len()
    };
    for end in end_range {
        for start in 0..end {
            if match_at(&fcomps, start, end, &pats, 0) {
                return true;
            }
        }
    }
    false
}

fn build_rich_test_corpus() -> (Arc<Snapshot>, SearchEngine, NaiveOracle) {
    let mut extra_files = Vec::new();
    // 65 entries in one dir to exercise 63/64/65 bitset word boundaries
    for i in 0..65 {
        extra_files.push(TreeNode::file(
            &format!("item_{i:02}.log"),
            (i as u64) * 1024,
            1_700_000_000 + (i as i64) * 100,
            1_690_000_000 + (i as i64) * 100,
        ));
    }

    let root = vec![
        TreeNode::dir(
            "Applications",
            vec![TreeNode::dir(
                "ScanSnap Online Update.localized",
                vec![TreeNode::dir(
                    "AutoOnlineUpdater.app",
                    vec![TreeNode::dir(
                        "Contents",
                        vec![TreeNode::dir(
                            "Resources",
                            vec![
                                TreeNode::dir(
                                    "Italian.lproj",
                                    vec![
                                        TreeNode::file("AOUReadmeWnd.nib", 4096, 1_710_000_000, 1_700_000_000),
                                        TreeNode::file("Localizable.strings", 512, 1_710_000_100, 1_700_000_000),
                                    ],
                                ),
                                TreeNode::dir(
                                    "English.lproj",
                                    vec![TreeNode::file("AOUReadmeWnd.nib", 4200, 1_710_000_200, 1_700_000_000)],
                                ),
                            ],
                        )],
                    )],
                )],
            )],
        ),
        TreeNode::dir(
            "foo",
            vec![TreeNode::dir(
                "bar",
                vec![
                    TreeNode::file("document.txt", 100, 1_700_000_000, 1_690_000_000),
                    TreeNode::file("file (1).pdf", 2048, 1_700_000_500, 1_690_000_000),
                    TreeNode::file("literal_*.nib", 300, 1_700_000_600, 1_690_000_000),
                ],
            )],
        ),
        // Repeated segments for Shift-And NFA verification: /a/a/a/b
        TreeNode::dir(
            "a",
            vec![TreeNode::dir(
                "a",
                vec![
                    TreeNode::dir(
                        "a",
                        vec![
                            TreeNode::file("b", 10, 1_700_000_000, 1_690_000_000),
                            TreeNode::file("other.txt", 20, 1_700_000_000, 1_690_000_000),
                        ],
                    ),
                    TreeNode::file("b_direct", 15, 1_700_000_000, 1_690_000_000),
                ],
            )],
        ),
        // Unicode NFD/NFC, caron-J, sharp-S, final sigma, mixed case collisions
        TreeNode::dir(
            "Unicode",
            vec![
                TreeNode::file("Cafe\u{0301}_NFD.txt", 50, 1_700_000_000, 1_690_000_000),
                TreeNode::file("Caf\u{00E9}_NFC.txt", 60, 1_700_000_000, 1_690_000_000),
                TreeNode::file("J\u{030C}_caron.md", 70, 1_700_000_000, 1_690_000_000),
                TreeNode::file("Stra\u{00DF}e_map.pdf", 80, 1_700_000_000, 1_690_000_000),
                TreeNode::file("readme.md", 90, 1_700_000_000, 1_690_000_000),
                TreeNode::file("README.md", 95, 1_700_000_000, 1_690_000_000),
            ],
        ),
        TreeNode::dir("EmptyDir", vec![]),
        TreeNode::dir("Bulk65", extra_files),
        // Large file (> 4 GiB) + pre-1970 timestamp to test overflow columns
        TreeNode::dir(
            "EdgeMeta",
            vec![
                TreeNode::file("huge.iso", 6_000_000_000, 2_500_000_000, 1_700_000_000),
                TreeNode::file("ancient.dat", 42, -500, -1000),
                TreeNode::file("weird.verylongextension", 12, 1_700_000_000, 1_690_000_000),
            ],
        ),
    ];

    let walk = tree_to_walk(&root);
    let bytes = build_snapshot_bytes(&walk, SnapshotBuildMeta::default());
    let snap = Arc::new(Snapshot::from_bytes(bytes).expect("valid GLT1 snapshot"));
    // Oracle derived DIRECTLY from `&root`, ZERO reliance on `snap`!
    let oracle = NaiveOracle::from_tree(&root);
    let engine = SearchEngine::new(Arc::clone(&snap));
    (snap, engine, oracle)
}

#[test]
fn scansnap_contract_matrix() {
    let (snap, engine, _) = build_rich_test_corpus();
    let target_id = (0..snap.num_entries())
        .find(|&i| {
            let (d, f) = snap.entry_path_parts(i);
            d.contains("Italian.lproj") && f == "AOUReadmeWnd.nib"
        })
        .expect("target ScanSnap nib present") as u32;

    let cases: &[(&str, bool)] = &[
        ("ScanSnap README", true),
        ("/ScanSnap README", true),
        ("ScanSnap/Auto", false), // dir ends with .localized!
        ("localized/Auto", true),
        ("/ScanSnap/", false),
        ("\"ScanSnap Online\"", true),
        ("README .nib", true),
        ("!Italian", false),
        ("!Italian .nib", false),
        ("Italian .nib", true),
        ("!Italian | .nib", true), // tests safe subtree pruning (NOT skipping on Italian!)
        (".nib", true),
        ("*.nib", true),
        ("ext:nib", true),
        ("Contents/Resources", true),
        ("Contents/Resources AOUReadme", true),
        ("ScanSnap/**/AOUReadme", false), // ScanSnap/ requires component ending with ScanSnap!
        ("ScanSnap*/**/AOUReadme", true),
        ("localized/**/AOUReadme", true),
        ("Contents/**/AOUReadme", true),
        ("nopath:ScanSnap README", false),
        ("nopath:AOUReadme", true),
    ];

    for &(query, expected) in cases {
        let h = engine
            .search(query, QueryOptions::default(), SortSpec::default())
            .unwrap_or_else(|e| panic!("query `{query}` failed: {e}"));
        let hits = engine.all_entry_ids(h);
        let contains = hits.contains(&target_id);
        assert_eq!(
            contains, expected,
            "query `{query}` expected target match={expected}, got {contains}"
        );
        engine.close(h);
    }
}

#[test]
fn adversarial_edge_cases() {
    let (snap, engine, _) = build_rich_test_corpus();

    // 1. Cross-ancestor match: `foo bar` MUST match `/foo/bar/document.txt`
    let h = engine.search("foo bar", QueryOptions::default(), SortSpec::default()).unwrap();
    let paths: Vec<String> = engine
        .rows(h, 0, 100)
        .into_iter()
        .map(|r| format!("{}/{}", r.dir_path, r.filename))
        .collect();
    assert!(
        paths.iter().any(|p| p.ends_with("/foo/bar/document.txt")),
        "foo bar must match /foo/bar/document.txt, got {paths:?}"
    );
    engine.close(h);

    // 2. Repeated segments: `a/a/b` matches `/a/a/a/b` (overlapping Shift-And NFA!)
    let h = engine.search("a/a/b", QueryOptions::default(), SortSpec::default()).unwrap();
    let paths: Vec<String> = engine
        .rows(h, 0, 100)
        .into_iter()
        .map(|r| format!("{}/{}", r.dir_path, r.filename))
        .collect();
    assert!(
        paths.iter().any(|p| p == "/a/a/a/b"),
        "a/a/b must match /a/a/a/b, got {paths:?}"
    );
    assert!(
        paths.iter().any(|p| p == "/a/a/b_direct"),
        "a/a/b must match /a/a/b_direct, got {paths:?}"
    );
    engine.close(h);

    // 3. Literal parens `file (1).pdf` & quoted wildcard `"*.nib"`
    let h = engine.search("file (1).pdf", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(engine.count(h), 1);
    engine.close(h);

    let h = engine.search("\"*.nib\"", QueryOptions::default(), SortSpec::default()).unwrap();
    let rows = engine.rows(h, 0, 10);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].filename, "literal_*.nib");
    engine.close(h);

    // 4. Unicode NFD/NFC + caron-J + sharp-S + UTF-16 highlights
    let h = engine.search("caf\u{00e9}", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(engine.count(h), 2, "must match both NFC and NFD Café");
    for r in engine.rows(h, 0, 10) {
        assert!(!r.filename_highlights.is_empty(), "highlight span missing for {}", r.filename);
    }
    engine.close(h);

    let h = engine.search("\u{01F0}", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(engine.count(h), 1, "precomposed ǰ must match decomposed J + U+030C");
    engine.close(h);

    let h = engine.search("STRASSE", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(engine.count(h), 1, "STRASSE must match Straße");
    engine.close(h);

    // 5. Large size (>4 GiB) + overflow timestamps + long extension fallback
    let h = engine.search("size:>5gb", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(engine.count(h), 1);
    assert_eq!(engine.rows(h, 0, 1)[0].filename, "huge.iso");
    engine.close(h);

    let h = engine.search("ext:verylongextension", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(engine.count(h), 1);
    engine.close(h);

    // 6. 31, 32, 33, and 65 terms in a single query (exercises u64 and >64 paths without shift overflow!)
    for n_terms in [31usize, 32, 33, 65] {
        let q = vec!["scansnap"; n_terms].join(" ");
        let h = engine.search(&q, QueryOptions::default(), SortSpec::default()).unwrap();
        assert!(engine.count(h) > 0, "{n_terms}-term query should match ScanSnap entries");
        engine.close(h);
    }

    // 7. Sort verification (NameAsc, NameDesc, SizeDesc)
    let h = engine
        .search("Bulk65", QueryOptions::default(), SortSpec { key: SortKey::Size, dir: SortDir::Desc })
        .unwrap();
    let rows = engine.rows(h, 0, 5);
    assert!(rows[0].size >= rows[1].size && rows[1].size >= rows[2].size);
    engine.close(h);

    let _ = snap;
}

/// Simple deterministic PRNG (xorshift64) so the 10,000-query oracle is 100% reproducible.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[(self.next() as usize) % slice.len()]
    }
}

#[test]
fn differential_oracle_10000_queries() {
    let (snap, engine, oracle) = build_rich_test_corpus();

    let vocab = [
        "scansnap",
        "ScanSnap",
        "/scansnap",
        "scansnap/",
        "/scansnap/",
        "readme",
        "README",
        "/readme",
        ".nib",
        "italian",
        "Italian",
        "english",
        "contents",
        "resources",
        "contents/resources",
        "Contents/Resources",
        "localized/auto",
        "scansnap/auto",
        "a",
        "a/a",
        "a/a/b",
        "a/**/b",
        "foo",
        "bar",
        "foo/bar",
        "document",
        "item_",
        "bulk65",
        "cafe\u{0301}",
        "caf\u{00e9}",
        "Caf\u{00e9}",
        "strasse",
        "empty",
        "huge",
        "e",
        "s",
        "sc",
        "sca",
        "scan",
    ];

    let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);

    for iter in 0..10_000 {
        let match_path = (rng.next() & 7) != 0; // 87.5% Match Path ON, 12.5% OFF
        let case_sensitive = (rng.next() & 7) == 0; // 12.5% case-sensitive
        let opts = QueryOptions {
            match_path,
            case_sensitive,
        };

        let shape = rng.next() % 9;
        let (query, expected): (String, Vec<String>) = match shape {
            0 => {
                let t = *rng.pick(&vocab);
                let exp = oracle
                    .entries
                    .iter()
                    .filter(|e| oracle.eval_simple_term(e, t, match_path, case_sensitive))
                    .map(|e| e.full_path.clone())
                    .collect();
                (t.to_string(), exp)
            }
            1 => {
                let t1 = *rng.pick(&vocab);
                let t2 = *rng.pick(&vocab);
                let exp = oracle
                    .entries
                    .iter()
                    .filter(|e| {
                        oracle.eval_simple_term(e, t1, match_path, case_sensitive)
                            && oracle.eval_simple_term(e, t2, match_path, case_sensitive)
                    })
                    .map(|e| e.full_path.clone())
                    .collect();
                (format!("{t1} {t2}"), exp)
            }
            2 => {
                let t1 = *rng.pick(&vocab);
                let t2 = *rng.pick(&vocab);
                let t3 = *rng.pick(&vocab);
                let neg = (rng.next() & 1) == 0;
                let exp = oracle
                    .entries
                    .iter()
                    .filter(|e| {
                        oracle.eval_simple_term(e, t1, match_path, case_sensitive)
                            && oracle.eval_simple_term(e, t2, match_path, case_sensitive)
                            && (oracle.eval_simple_term(e, t3, match_path, case_sensitive) != neg)
                    })
                    .map(|e| e.full_path.clone())
                    .collect();
                let q = if neg {
                    format!("{t1} {t2} !{t3}")
                } else {
                    format!("{t1} {t2} {t3}")
                };
                (q, exp)
            }
            3 => {
                let t1 = *rng.pick(&vocab);
                let t2 = *rng.pick(&vocab);
                let t3 = *rng.pick(&vocab);
                let exp = oracle
                    .entries
                    .iter()
                    .filter(|e| {
                        (oracle.eval_simple_term(e, t1, match_path, case_sensitive)
                            || oracle.eval_simple_term(e, t2, match_path, case_sensitive))
                            && oracle.eval_simple_term(e, t3, match_path, case_sensitive)
                    })
                    .map(|e| e.full_path.clone())
                    .collect();
                (format!("{t1}|{t2} {t3}"), exp)
            }
            4 => {
                let t1 = *rng.pick(&vocab);
                let t2 = *rng.pick(&vocab);
                let exp = oracle
                    .entries
                    .iter()
                    .filter(|e| {
                        !oracle.eval_simple_term(e, t1, match_path, case_sensitive)
                            || oracle.eval_simple_term(e, t2, match_path, case_sensitive)
                    })
                    .map(|e| e.full_path.clone())
                    .collect();
                (format!("!{t1}|{t2}"), exp)
            }
            5 => {
                let t1 = *rng.pick(&vocab);
                let t2 = *rng.pick(&vocab);
                let t3 = *rng.pick(&vocab);
                let exp = oracle
                    .entries
                    .iter()
                    .filter(|e| {
                        !(oracle.eval_simple_term(e, t1, match_path, case_sensitive)
                            && oracle.eval_simple_term(e, t2, match_path, case_sensitive))
                            && oracle.eval_simple_term(e, t3, match_path, case_sensitive)
                    })
                    .map(|e| e.full_path.clone())
                    .collect();
                (format!("!<{t1} {t2}> {t3}"), exp)
            }
            6 => {
                // Filter combination: `file:` / `folder:` + `ext:nib;txt` + term
                let t = *rng.pick(&vocab);
                let want_folder = (rng.next() & 1) == 0;
                if want_folder {
                    let exp = oracle
                        .entries
                        .iter()
                        .filter(|e| e.is_dir && oracle.eval_simple_term(e, t, match_path, case_sensitive))
                        .map(|e| e.full_path.clone())
                        .collect();
                    (format!("folder: {t}"), exp)
                } else {
                    let exp = oracle
                        .entries
                        .iter()
                        .filter(|e| {
                            !e.is_dir
                                && (e.folded_basename.ends_with(".nib") || e.folded_basename.ends_with(".txt"))
                                && oracle.eval_simple_term(e, t, match_path, case_sensitive)
                        })
                        .map(|e| e.full_path.clone())
                        .collect();
                    (format!("file: ext:nib;txt {t}"), exp)
                }
            }
            7 => {
                // Folder scope `in:/Applications` or `parent:/a` + term
                let t = *rng.pick(&vocab);
                let use_parent = (rng.next() & 1) == 0;
                if use_parent {
                    let exp = oracle
                        .entries
                        .iter()
                        .filter(|e| {
                            e.comps.len() == 2
                                && oracle_fold(&e.comps[0]) == "a"
                                && oracle.eval_simple_term(e, t, match_path, case_sensitive)
                        })
                        .map(|e| e.full_path.clone())
                        .collect();
                    (format!("parent:/a {t}"), exp)
                } else {
                    let exp = oracle
                        .entries
                        .iter()
                        .filter(|e| {
                            e.comps.len() >= 2
                                && oracle_fold(&e.comps[0]) == "applications"
                                && oracle.eval_simple_term(e, t, match_path, case_sensitive)
                        })
                        .map(|e| e.full_path.clone())
                        .collect();
                    (format!("in:/Applications {t}"), exp)
                }
            }
            _ => {
                // 8-leaf expression (exercises >6 leaf algebra!)
                let mut terms = Vec::with_capacity(8);
                for _ in 0..8 {
                    terms.push(*rng.pick(&vocab));
                }
                let exp = oracle
                    .entries
                    .iter()
                    .filter(|e| {
                        (oracle.eval_simple_term(e, terms[0], match_path, case_sensitive)
                            || oracle.eval_simple_term(e, terms[1], match_path, case_sensitive))
                            && (oracle.eval_simple_term(e, terms[2], match_path, case_sensitive)
                                || oracle.eval_simple_term(e, terms[3], match_path, case_sensitive))
                            && (!oracle.eval_simple_term(e, terms[4], match_path, case_sensitive)
                                || oracle.eval_simple_term(e, terms[5], match_path, case_sensitive))
                            && (oracle.eval_simple_term(e, terms[6], match_path, case_sensitive)
                                || !oracle.eval_simple_term(e, terms[7], match_path, case_sensitive))
                    })
                    .map(|e| e.full_path.clone())
                    .collect();
                (
                    format!(
                        "{}|{} {}|{} !{}|{} {}|!{}",
                        terms[0], terms[1], terms[2], terms[3], terms[4], terms[5], terms[6], terms[7]
                    ),
                    exp,
                )
            }
        };

        let h = engine
            .search(&query, opts, SortSpec::default())
            .unwrap_or_else(|e| panic!("iter {iter} query `{query}` failed: {e}"));
        let actual = engine_paths(&snap, &engine.all_entry_ids(h));
        engine.close(h);

        assert_eq!(
            actual, expected,
            "ORACLE MISMATCH (auto) at iter {iter} for query `{query}` (opts={opts:?})"
        );

        let hs = engine
            .search_force_sweep(&query, opts, SortSpec::default())
            .unwrap_or_else(|e| panic!("iter {iter} sweep `{query}` failed: {e}"));
        let actual_sweep = engine_paths(&snap, &engine.all_entry_ids(hs));
        engine.close(hs);

        assert_eq!(
            actual_sweep, expected,
            "ORACLE MISMATCH (force_sweep) at iter {iter} for query `{query}` (opts={opts:?})"
        );
    }
}

#[test]
fn gate1_regressions_and_corruption_audit() {
    let (_, engine, _) = build_rich_test_corpus();

    // 1. `a//b` and `http://x` must match 0 entries (NOT Expr::Empty / all entries!)
    for bad in ["a//b", "http://example.com"] {
        let h = engine.search(bad, QueryOptions::default(), SortSpec::default()).unwrap();
        assert_eq!(engine.count(h), 0, "`{bad}` must return 0 hits");
        engine.close(h);
    }

    // 2. Quoted wildcard after modifier `case:"*.nib"` stays literal!
    let h = engine
        .search("case:\"*.nib\"", QueryOptions::default(), SortSpec::default())
        .unwrap();
    let rows = engine.rows(h, 0, 10);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].filename, "literal_*.nib");
    engine.close(h);

    // 3. `<folder:> ScanSnap` and stray top-level `>` (`ScanSnap> README`) parse cleanly!
    let h1 = engine
        .search("<folder:> ScanSnap", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert!(engine.count(h1) > 0);
    for r in engine.rows(h1, 0, 50) {
        assert!(r.is_dir, "<folder:> ScanSnap returned non-dir {}", r.filename);
    }
    engine.close(h1);

    let h2 = engine
        .search("ScanSnap> README", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert!(engine.count(h2) > 0);
    engine.close(h2);

    // 4. Calendar validation + embedded NUL rejection
    assert!(engine.search("dm:2026-02-31", QueryOptions::default(), SortSpec::default()).is_err());
    assert!(engine.search("foo\0bar", QueryOptions::default(), SortSpec::default()).is_err());

    // 5. `case:Café` (NFC) matches BOTH NFC `Café` and APFS NFD `Cafe\u{0301}`!
    let h_cs = engine
        .search("case:Caf\u{00E9}", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(engine.count(h_cs), 2, "case:Café must match both NFC and NFD Café");
    engine.close(h_cs);

    // 6. `regex:` defaults to basename, `path:regex:` runs on full path, `regex:Straße` matches Straße
    let h_re = engine
        .search("regex:^AOUReadme", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(engine.count(h_re), 2);
    engine.close(h_re);

    let h_re_ss = engine
        .search("regex:Straße", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(engine.count(h_re_ss), 1);
    engine.close(h_re_ss);

    let h_pre = engine
        .search("path:regex:Contents/Resources/.*AOUReadme", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(engine.count(h_pre), 2);
    engine.close(h_pre);

    // 7. Highlight accuracy on expansion (`stras` in `Straße` -> `Straß` [0..5 UTF-16])
    let h_hl = engine
        .search("stras", QueryOptions::default(), SortSpec::default())
        .unwrap();
    let rows_hl = engine.rows(h_hl, 0, 5);
    assert_eq!(rows_hl.len(), 1);
    assert_eq!(rows_hl[0].filename_highlights[0].start_utf16, 0);
    assert_eq!(rows_hl[0].filename_highlights[0].end_utf16, 5); // "Straß" = 5 UTF-16 code units!
    engine.close(h_hl);

    // 8. Extension table overflow (> 65,535 distinct short extensions): `ext:pdf` MUST still match!
    let mut ext_files = Vec::with_capacity(66_005);
    for i in 0..66_000usize {
        ext_files.push(TreeNode::file(&format!("f.e{i:05}"), 10, 1_700_000_000, 1_700_000_000));
    }
    ext_files.push(TreeNode::file("report.pdf", 10, 1_700_000_000, 1_700_000_000));
    let ext_walk = tree_to_walk(&ext_files);
    let ext_bytes = build_snapshot_bytes(&ext_walk, SnapshotBuildMeta::default());
    let ext_snap = Arc::new(Snapshot::from_bytes(ext_bytes).expect("valid overflow ext snap"));
    assert!(ext_snap.header.ext_table_truncated);
    let ext_eng = SearchEngine::new(ext_snap);
    let h_pdf = ext_eng.search("ext:pdf", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(ext_eng.count(h_pdf), 1, "ext:pdf must survive 66k short-ext table overflow");
    ext_eng.close(h_pdf);

    // 9. GLT1 structural corruption tests: ALL 6 mutations MUST return Err(InvalidData), NEVER panic/hang!
    let base_root = vec![
        TreeNode::dir("dir1", vec![TreeNode::file("alpha.txt", 100, 1_700_000_000, 1_700_000_000)]),
        TreeNode::file("beta.txt", 200, 1_700_000_000, 1_700_000_000),
    ];
    let good_bytes = build_snapshot_bytes(&tree_to_walk(&base_root), SnapshotBuildMeta::default());
    assert!(Snapshot::from_bytes(good_bytes.clone()).is_ok());

    let read_sec_off = |b: &[u8], sec_idx: usize| -> usize {
        let to = 384 + sec_idx * 16;
        u64::from_le_bytes(b[to..to + 8].try_into().unwrap()) as usize
    };

    // Corruption A: dir_parent[1] = 1 (self-loop cycle!) AND dir_parent[1] = 99 (OOB parent panic repro!)
    {
        let mut bad = good_bytes.clone();
        let off = read_sec_off(&bad, 10); // Sec::DirParent = 10
        bad[off + 4..off + 8].copy_from_slice(&1u32.to_le_bytes());
        assert!(Snapshot::from_bytes(bad).is_err(), "dir_parent cycle must be rejected");
    }
    {
        let mut bad = good_bytes.clone();
        let off = read_sec_off(&bad, 10); // Sec::DirParent = 10
        bad[off + 4..off + 8].copy_from_slice(&99u32.to_le_bytes());
        assert!(Snapshot::from_bytes(bad).is_err(), "OOB dir_parent must return Err, not panic");
    }
    // Corruption B: zero-length folded_offs[1] == folded_offs[0]
    {
        let mut bad = good_bytes.clone();
        let off = read_sec_off(&bad, 1); // Sec::FoldedOffs = 1
        bad[off + 4..off + 8].copy_from_slice(&0u32.to_le_bytes());
        assert!(Snapshot::from_bytes(bad).is_err(), "zero-length folded_offs must be rejected");
    }
    // Corruption C: OOB raw_refs[0] = 0x00FF_FFFF
    {
        let mut bad = good_bytes.clone();
        let off = read_sec_off(&bad, 3); // Sec::RawRefs = 3
        bad[off..off + 4].copy_from_slice(&0x00FF_FFFFu32.to_le_bytes());
        assert!(Snapshot::from_bytes(bad).is_err(), "OOB raw_refs must be rejected");
    }
    // Corruption D: OOB entry_name_id[0] = 99999
    {
        let mut bad = good_bytes.clone();
        let off = read_sec_off(&bad, 18); // Sec::EntryNameId = 18
        bad[off..off + 4].copy_from_slice(&99999u32.to_le_bytes());
        assert!(Snapshot::from_bytes(bad).is_err(), "OOB entry_name_id must be rejected");
    }
    // Corruption E: OOB postings[0] = 99999
    {
        let mut bad = good_bytes.clone();
        let off = read_sec_off(&bad, 9); // Sec::Postings = 9
        bad[off..off + 4].copy_from_slice(&99999u32.to_le_bytes());
        assert!(Snapshot::from_bytes(bad).is_err(), "OOB postings must be rejected");
    }
    // Corruption F: dirty padding bit in bit-plane 0
    {
        let mut bad = good_bytes.clone();
        let off = read_sec_off(&bad, 4); // Sec::BitPlanes = 4
        let word = u64::from_le_bytes(bad[off..off + 8].try_into().unwrap()) | (1u64 << 63);
        bad[off..off + 8].copy_from_slice(&word.to_le_bytes());
        assert!(Snapshot::from_bytes(bad).is_err(), "dirty plane padding must be rejected");
    }
}

#[test]
fn typing_sequence_40k_boundary_and_sort_orders() {
    let mut children = Vec::with_capacity(40_005);
    for i in 0..40_000usize {
        let prefix = if i < 35_000 { "alpha" } else { "beta" };
        let mid = if i % 100 == 0 { "scan" } else { "item" };
        let name = format!("{prefix}_{mid}_{i:05}.txt");
        children.push(TreeNode::file(
            &name,
            (i as u64) * 17,
            1_700_000_000 + (i as i64),
            1_690_000_000 + ((40_000 - i) as i64),
        ));
    }
    let root = vec![TreeNode::dir("big", children)];
    let walk = tree_to_walk(&root);
    let bytes = build_snapshot_bytes(&walk, SnapshotBuildMeta::default());
    let snap = Arc::new(Snapshot::from_bytes(bytes).expect("valid GLT1 snapshot"));
    let oracle = NaiveOracle::from_tree(&root);
    let engine = SearchEngine::new(Arc::clone(&snap));

    for q in ["a", "al", "alp", "alph", "alpha", "alpha_", "alpha_s", "alpha_sc", "alpha_scan", "alpha_scan_00"] {
        let h_auto = engine.search(q, QueryOptions::default(), SortSpec::default()).unwrap();
        let h_sweep = engine.search_force_sweep(q, QueryOptions::default(), SortSpec::default()).unwrap();
        let actual_auto = engine_paths(&snap, &engine.all_entry_ids(h_auto));
        let actual_sweep = engine_paths(&snap, &engine.all_entry_ids(h_sweep));
        engine.close(h_auto);
        engine.close(h_sweep);

        let expected: Vec<String> = oracle
            .entries
            .iter()
            .filter(|e| oracle.eval_simple_term(e, q, true, false))
            .map(|e| e.full_path.clone())
            .collect();
        assert_eq!(actual_auto, expected, "typing auto mismatch on `{q}`");
        assert_eq!(actual_sweep, expected, "typing sweep mismatch on `{q}`");
    }

    let h = engine
        .search(
            "file: size:>600000",
            QueryOptions::default(),
            SortSpec {
                key: SortKey::Size,
                dir: SortDir::Desc,
            },
        )
        .unwrap();
    let got_paths = engine_paths(&snap, &engine.all_entry_ids(h));
    engine.close(h);

    let mut exp_entries: Vec<(usize, &OracleEntry)> = oracle
        .entries
        .iter()
        .enumerate()
        .filter(|(_, e)| !e.is_dir && e.size > 600_000)
        .collect();
    exp_entries.sort_by(|a, b| b.1.size.cmp(&a.1.size).then_with(|| b.0.cmp(&a.0)));
    let exp_paths: Vec<String> = exp_entries.iter().map(|(_, e)| e.full_path.clone()).collect();
    assert_eq!(got_paths, exp_paths, "SizeDesc sort / filter mismatch");

    let h_all = engine.search("", QueryOptions::default(), SortSpec::default()).unwrap();
    engine.sort(h_all, SortSpec { key: SortKey::Name, dir: SortDir::Asc });
    let name_asc_page = engine.rows(h_all, 0, 50);
    for w in name_asc_page.windows(2) {
        assert!(oracle_fold(&w[0].filename) <= oracle_fold(&w[1].filename));
    }
    engine.sort(h_all, SortSpec { key: SortKey::Name, dir: SortDir::Desc });
    let name_desc_page = engine.rows(h_all, 0, 50);
    for w in name_desc_page.windows(2) {
        assert!(oracle_fold(&w[0].filename) >= oracle_fold(&w[1].filename));
    }
    engine.sort(h_all, SortSpec { key: SortKey::Path, dir: SortDir::Desc });
    let path_desc_page = engine.rows(h_all, 0, 50);
    for w in path_desc_page.windows(2) {
        assert!(w[0].entry_id > w[1].entry_id);
    }
    engine.close(h_all);

    // Date range filters (`dm:>=2023-11-16` vs `dm:!=2023-11-15`)
    let h_ne = engine
        .search("dm:!=2023-11-15", QueryOptions::default(), SortSpec::default())
        .unwrap();
    let h_eq = engine
        .search("dm:2023-11-15", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(
        engine.count(h_ne) + engine.count(h_eq),
        snap.num_entries(),
        "dm:!=day and dm:day must partition all entries"
    );
    engine.close(h_ne);
    engine.close(h_eq);
}

#[test]
fn deep_random_200k_tree_and_topk_sort() {
    // 200,000+ entries across 4 nesting levels crossing 65,536 dense & 128,000 CSR thresholds!
    let mut top_dirs = Vec::with_capacity(20);
    let mut id_counter = 0u64;
    for a in 0..20usize {
        let mut mid_dirs = Vec::with_capacity(20);
        for b in 0..20usize {
            let mut leaf_dirs = Vec::with_capacity(5);
            for c in 0..5usize {
                let mut files = Vec::with_capacity(100);
                for f in 0..100usize {
                    id_counter += 1;
                    let ext = match f % 4 {
                        0 => "rs",
                        1 => "nib",
                        2 => "md",
                        _ => "txt",
                    };
                    files.push(TreeNode::file(
                        &format!("file_{a}_{b}_{c}_{f:03}.{ext}"),
                        (id_counter * 7919) % 10_000_000,
                        1_700_000_000 + ((id_counter * 131) % 5_000_000) as i64,
                        1_690_000_000 + (id_counter as i64),
                    ));
                }
                leaf_dirs.push(TreeNode::dir(&format!("Resources_{c}"), files));
            }
            mid_dirs.push(TreeNode::dir(&format!("Contents_{b}"), leaf_dirs));
        }
        top_dirs.push(TreeNode::dir(&format!("App_{a}"), mid_dirs));
    }

    let walk = tree_to_walk(&top_dirs);
    let bytes = build_snapshot_bytes(&walk, SnapshotBuildMeta::default());
    let snap = Arc::new(Snapshot::from_bytes(bytes).expect("valid 200k snap"));
    assert!(snap.num_entries() > 200_000);
    let engine = SearchEngine::new(Arc::clone(&snap));

    // Verify CSR vs forced sweep match bit-for-bit on dense (>65k), selective, and 2-seg slash chains!
    for q in [
        "Contents_3/Resources_2",
        "App_5 .nib",
        "!App_1 ext:rs",
        "Resources_0 file_1",
        "App_0|App_1|App_2|App_3|App_4|App_5|App_6|App_7 .md",
    ] {
        let ha = engine.search(q, QueryOptions::default(), SortSpec::default()).unwrap();
        let hs = engine.search_force_sweep(q, QueryOptions::default(), SortSpec::default()).unwrap();
        assert_eq!(engine.all_entry_ids(ha), engine.all_entry_ids(hs), "200k mismatch on `{q}`");
        engine.close(ha);
        engine.close(hs);
    }

    // Verify Parallel Top-K SizeDesc (first 100 rows) matches exact full sort on 202,420 entries!
    let h = engine
        .search(
            "",
            QueryOptions::default(),
            SortSpec {
                key: SortKey::Size,
                dir: SortDir::Desc,
            },
        )
        .unwrap();
    let top_100: Vec<u32> = engine.rows(h, 0, 100).into_iter().map(|r| r.entry_id).collect();
    let full_all = engine.all_entry_ids(h);
    assert_eq!(top_100, full_all[..100], "Parallel Top-K SizeDesc diverged from full sort!");
    engine.close(h);
}
