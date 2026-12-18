use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use glint_core::{
    LiveIndex, QueryOptions, SearchEngine, Snapshot, SnapshotBuildMeta, SortDir, SortKey, SortSpec,
    bench_m0, current_event_id, volume_uuid_for_path, walk, write_walk_to_snapshot_atomic,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench-m0") => {
            let root = args.get(2).map(String::as_str).unwrap_or("/");
            bench_m0::run_milestone_0(root);
        }
        Some("index") => {
            let root = args.get(2).map(String::as_str).unwrap_or("/");
            let out = args.get(3).map(String::as_str).unwrap_or("/tmp/glint.glt");
            cmd_index(root, Path::new(out));
        }
        Some("search") => {
            let db = args.get(2).map(String::as_str).expect("missing <index.glt>");
            let query = args[3..].join(" ");
            cmd_search(Path::new(db), &query);
        }
        Some("bench-m1") => {
            let db = args.get(2).map(String::as_str).expect("missing <index.glt>");
            cmd_bench_m1(Path::new(db));
        }
        Some("bench-30m") => {
            let out = args.get(2).map(String::as_str).expect("missing <out_30m.glt>");
            cmd_bench_30m(Path::new(out));
        }
        Some("bench-live") => {
            let db = args.get(2).map(String::as_str).expect("missing <index.glt>");
            cmd_bench_live(Path::new(db));
        }
        _ => {
            eprintln!("Usage:");
            eprintln!("  glint-cli bench-m0 [root_path]");
            eprintln!("  glint-cli index <root_path> <out.glt>");
            eprintln!("  glint-cli search <index.glt> <query...>");
            eprintln!("  glint-cli bench-m1 <index.glt>");
            eprintln!("  glint-cli bench-live <index.glt>");
            eprintln!("  glint-cli bench-30m <out_30m.glt>");
            std::process::exit(1);
        }
    }
}

fn cmd_index(root: &str, out_path: &Path) {
    let start_event_id = current_event_id();
    let volume_uuid = volume_uuid_for_path(Path::new(root)).unwrap_or([0u8; 16]);
    let t0 = Instant::now();
    let walk_res = walk::scan_root(root.as_bytes(), 8).expect("scan_root failed");
    let walk_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let meta = SnapshotBuildMeta {
        fsevent_id: start_event_id,
        generation: 1,
        volume_uuid,
    };
    let written = write_walk_to_snapshot_atomic(out_path, &walk_res, meta)
        .expect("write_walk_to_snapshot_atomic failed");
    let build_write_s = t1.elapsed().as_secs_f64();

    let snap = Snapshot::open_mmap(out_path).expect("re-open mmap snapshot");
    println!(
        "Indexed {} entries ({} dirs, {} unique names) -> {} ({:.1} MiB, {:.1} B/entry)",
        snap.num_entries(),
        snap.num_dirs(),
        snap.num_names(),
        out_path.display(),
        written as f64 / (1024.0 * 1024.0),
        written as f64 / snap.num_entries().max(1) as f64
    );
    println!(
        "Timings: walk={:.2}s ({:.0}/s), build+stream_write={:.2}s | walk_stats={:?}",
        walk_s,
        snap.num_entries() as f64 / walk_s,
        build_write_s,
        walk_res.stats
    );
}

fn cmd_search(db_path: &Path, query: &str) {
    let t_open = Instant::now();
    let snap = Arc::new(Snapshot::open_mmap(db_path).expect("open_mmap failed"));
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let engine = SearchEngine::new(snap);

    let t_q = Instant::now();
    let handle = engine
        .search(query, QueryOptions::default(), SortSpec::default())
        .expect("search failed");
    let count = engine.count(handle);
    let rows = engine.rows(handle, 0, 25);
    let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;

    println!(
        "mmap_open={:.2} ms | query={:.2} ms | hits={}",
        open_ms, q_ms, count
    );
    for r in rows {
        let full = if r.dir_path == "/" {
            format!("/{}", r.filename)
        } else {
            format!("{}/{}", r.dir_path, r.filename)
        };
        println!(
            "  {}  (size={} B, name_hl={:?}, path_hl={:?})",
            full, r.size, r.filename_highlights, r.dir_path_highlights
        );
    }
    engine.close(handle);
}

fn cmd_bench_m1(db_path: &Path) {
    let t_open = Instant::now();
    let snap = Arc::new(Snapshot::open_mmap(db_path).expect("open_mmap failed"));
    let open_deep_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    let t_fast = Instant::now();
    let _snap_fast = Snapshot::open_mmap_trusted(db_path).expect("open_mmap_trusted failed");
    let open_trusted_ms = t_fast.elapsed().as_secs_f64() * 1000.0;
    println!("============================================================");
    println!(
        "GLINT MILESTONE 1.5 — REAL GLT1 v2 MMAP BENCHMARK ({} entries, {:.1} MiB)",
        snap.num_entries(),
        snap.byte_len() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  mmap open (trusted): {:.2} ms | open + deep structural validate: {:.2} ms",
        open_trusted_ms, open_deep_ms
    );
    println!("============================================================");

    let engine = SearchEngine::new(Arc::clone(&snap));
    let opts = QueryOptions::default();

    let suite = [
        "ScanSnap README",
        "/ScanSnap README",
        ".nib",
        "ScanSnap README .nib",
        "!Italian .nib",
        "\"ScanSnap Online\"",
        "Contents/Resources",
        "*.nib",
        "ext:nib",
        "regex:^readme",
        "a b c d e f g",
        "developer",
        "Library",
        "e",
    ];

    println!("\n[1] COLD-CACHE QUERIES (fresh SearchEngine per query, PathAsc + first 100 rows w/ highlights)");
    println!(
        "  {:<26} | {:>9} | {:>9} | {:>10}",
        "Query", "Search ms", "Page ms", "Hits"
    );
    for q in suite {
        let fresh = SearchEngine::new(Arc::clone(&snap));
        let t0 = Instant::now();
        let h = fresh.search(q, opts, SortSpec::default()).unwrap();
        let s_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let rows = fresh.rows(h, 0, 100);
        let p_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let cnt = fresh.count(h);
        let _ = rows.len();
        println!("  {:<26} | {:>9.2} | {:>9.3} | {:>10}", q, s_ms, p_ms, cnt);
        fresh.close(h);
    }

    println!("\n[2] TYPING SEQUENCE (long-lived SearchEngine with incremental term cache)");
    for q in ["s", "sc", "sca", "scan", "scans", "scansn", "scansna", "scansnap"] {
        let t0 = Instant::now();
        let h = engine.search(q, opts, SortSpec::default()).unwrap();
        let rows = engine.rows(h, 0, 100);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  typed {:<10} -> {:6.2} ms  (hits={}, page={})",
            q,
            ms,
            engine.count(h),
            rows.len()
        );
        engine.close(h);
    }

    println!("\n[3] SORTING BENCHMARKS (NameAsc / SizeDesc / MtimeDesc + 100-row page)");
    for q in ["ScanSnap README", ".nib", "Library"] {
        for &(label, key, dir) in &[
            ("NameAsc", SortKey::Name, SortDir::Asc),
            ("SizeDesc", SortKey::Size, SortDir::Desc),
            ("MtimeDesc", SortKey::Mtime, SortDir::Desc),
        ] {
            let t0 = Instant::now();
            let h = engine.search(q, opts, SortSpec { key, dir }).unwrap();
            let rows = engine.rows(h, 0, 100);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  {:<18} {:<10} -> {:7.2} ms  (hits={}, page={})",
                q,
                label,
                ms,
                engine.count(h),
                rows.len()
            );
            engine.close(h);
        }
    }
}

/// Generate a realistic 30,000,000-entry (~2.2x doubled) multi-level macOS-like corpus,
/// stream-serialize it to a private `GLT1` v2 snapshot on disk, and benchmark search + sort!
fn cmd_bench_30m(out_path: &Path) {
    use glint_core::walk::{DirListing, FLAG_SIZE_VALID, KIND_DIR, KIND_FILE, NONE, RawEntry, WalkResult, WalkStats};

    let t0 = Instant::now();
    // Shape: 30,000,000 entries (~2.2x real 13.6M Mac):
    //   Root (3 top dirs: Applications, Users, System)
    //   - Applications: ScanSnap target + 1,000 app bundles (each w/ Contents/Resources + 50 files)
    //   - Users/developer: Library (6,000,000 files) + Projects (18,000,000 files)
    //   - System: 5,900,000 files
    // Unique names ~10M (realistic ~33% unique name ratio, mixing shared & unique filenames!)
    let mut listings: Vec<DirListing> = Vec::with_capacity(3_000_000);
    let push_dir = |listings: &mut Vec<DirListing>, ino: u64| -> u32 {
        let id = listings.len() as u32;
        listings.push(DirListing {
            id,
            dir_inode: ino,
            incomplete: false,
            names: Vec::new(),
            entries: Vec::new(),
        });
        id
    };
    let add_entry = |l: &mut DirListing,
                     name: &str,
                     is_dir: bool,
                     size: u64,
                     mtime: i64,
                     ino: u64,
                     child_dir: u32| {
        let name_off = l.names.len() as u32;
        l.names.extend_from_slice(name.as_bytes());
        l.entries.push(RawEntry {
            name_off,
            name_len: name.len() as u16,
            kind_flags: if is_dir { KIND_DIR } else { KIND_FILE | FLAG_SIZE_VALID },
            maybe_empty: false,
            size,
            mtime,
            crtime: mtime - 86_400,
            inode: ino,
            child_dir,
        });
    };

    let root_id = push_dir(&mut listings, 2);
    let apps_id = push_dir(&mut listings, 10);
    let users_id = push_dir(&mut listings, 11);
    let sys_id = push_dir(&mut listings, 12);
    add_entry(&mut listings[root_id as usize], "Applications", true, 0, 1_750_000_000, 10, apps_id);
    add_entry(&mut listings[root_id as usize], "Users", true, 0, 1_750_000_000, 11, users_id);
    add_entry(&mut listings[root_id as usize], "System", true, 0, 1_750_000_000, 12, sys_id);

    // 1. Real ScanSnap bundle under /Applications
    let ss_dir = push_dir(&mut listings, 20);
    let aou_dir = push_dir(&mut listings, 21);
    let c_dir = push_dir(&mut listings, 22);
    let r_dir = push_dir(&mut listings, 23);
    let it_dir = push_dir(&mut listings, 24);
    let en_dir = push_dir(&mut listings, 25);
    add_entry(&mut listings[apps_id as usize], "ScanSnap Online Update.localized", true, 0, 1_750_000_000, 20, ss_dir);
    add_entry(&mut listings[ss_dir as usize], "AutoOnlineUpdater.app", true, 0, 1_750_000_000, 21, aou_dir);
    add_entry(&mut listings[aou_dir as usize], "Contents", true, 0, 1_750_000_000, 22, c_dir);
    add_entry(&mut listings[c_dir as usize], "Resources", true, 0, 1_750_000_000, 23, r_dir);
    add_entry(&mut listings[r_dir as usize], "Italian.lproj", true, 0, 1_750_000_000, 24, it_dir);
    add_entry(&mut listings[r_dir as usize], "English.lproj", true, 0, 1_750_000_000, 25, en_dir);
    add_entry(&mut listings[it_dir as usize], "AOUReadmeWnd.nib", false, 28_716, 1_750_000_000, 26, NONE);
    add_entry(&mut listings[en_dir as usize], "AOUReadmeWnd.nib", false, 28_706, 1_750_000_000, 27, NONE);

    let mut next_ino = 1000u64;
    let exts = ["rs", "ts", "js", "py", "json", "md", "txt", "swift", "plist", "dylib", "h", "c", "png", "pdf", "nib", "log"];

    // 2. 1,000 App bundles with Contents/Resources (~53,000 entries, realistic Contents/Resources!)
    for a in 0..1_000usize {
        let app_d = push_dir(&mut listings, next_ino);
        next_ino += 1;
        let cont_d = push_dir(&mut listings, next_ino);
        next_ino += 1;
        let res_d = push_dir(&mut listings, next_ino);
        next_ino += 1;
        add_entry(&mut listings[apps_id as usize], &format!("ToolApp_{a:04}.app"), true, 0, 1_750_000_000, next_ino, app_d);
        add_entry(&mut listings[app_d as usize], "Contents", true, 0, 1_750_000_000, next_ino + 1, cont_d);
        add_entry(&mut listings[cont_d as usize], "Resources", true, 0, 1_750_000_000, next_ino + 2, res_d);
        next_ino += 3;
        for f in 0..50usize {
            let ext = exts[(a + f) % exts.len()];
            let nm = if f == 0 {
                "README.md".to_string()
            } else if f == 1 {
                format!("MainMenu_{}.nib", a % 200)
            } else {
                format!("asset_{:06}.{}", (a * 17 + f) % 200_000, ext)
            };
            add_entry(
                &mut listings[res_d as usize],
                &nm,
                false,
                ((a * 997 + f * 31) % 5_000_000) as u64,
                1_700_000_000 + ((a * 100 + f) as i64),
                next_ino,
                NONE,
            );
            next_ino += 1;
        }
    }

    let dev_id = push_dir(&mut listings, next_ino);
    next_ino += 1;
    let lib_id = push_dir(&mut listings, next_ino);
    next_ino += 1;
    let proj_id = push_dir(&mut listings, next_ino);
    next_ino += 1;
    add_entry(&mut listings[users_id as usize], "developer", true, 0, 1_750_000_000, next_ino, dev_id);
    add_entry(&mut listings[dev_id as usize], "Library", true, 0, 1_750_000_000, next_ino + 1, lib_id);
    add_entry(&mut listings[dev_id as usize], "Projects", true, 0, 1_750_000_000, next_ino + 2, proj_id);
    next_ino += 3;

    // Helper: populate `num_groups` x `dirs_per_group` x `files_per_dir` files with ~33% unique names
    let mut populate_tree = |parent_id: u32,
                             prefix: &str,
                             num_groups: usize,
                             dirs_per_group: usize,
                             files_per_dir: usize,
                             unique_mod: usize,
                             seed_base: usize| {
        let mut name_buf = String::with_capacity(48);
        for g in 0..num_groups {
            let grp_d = push_dir(&mut listings, next_ino);
            next_ino += 1;
            add_entry(
                &mut listings[parent_id as usize],
                &format!("{prefix}_grp_{g:03}"),
                true,
                0,
                1_740_000_000 + g as i64,
                next_ino,
                grp_d,
            );
            next_ino += 1;
            for d in 0..dirs_per_group {
                let leaf_d = push_dir(&mut listings, next_ino);
                next_ino += 1;
                add_entry(
                    &mut listings[grp_d as usize],
                    &format!("pkg_{:05}", (g * dirs_per_group + d) % 80_000),
                    true,
                    0,
                    1_740_000_000 + d as i64,
                    next_ino,
                    leaf_d,
                );
                next_ino += 1;

                let base_idx = seed_base + (g * dirs_per_group + d) * files_per_dir;
                let l = &mut listings[leaf_d as usize];
                l.entries.reserve(files_per_dir);
                l.names.reserve(files_per_dir * 20);
                for f in 0..files_per_dir {
                    let idx = base_idx + f;
                    let ext = exts[idx % 14]; // keep .nib rare and realistic!
                    name_buf.clear();
                    use std::fmt::Write;
                    if f % 3 == 0 {
                        // Unique filename (~33% unique across 30M -> ~10M unique names!)
                        let _ = write!(name_buf, "f_{:08}.{}", idx % unique_mod, ext);
                    } else {
                        // Shared filename (like `index.js`, `mod.rs`, `package.json`, `cache_042.dat`)
                        let _ = write!(name_buf, "mod_{:05}.{}", (idx * 7) % 50_000, ext);
                    }
                    let sz = ((idx as u64).wrapping_mul(2654435761) >> 12) % 50_000_000;
                    let mt = 1_650_000_000 + ((idx as i64) % 100_000_000);
                    add_entry(l, &name_buf, false, sz, mt, next_ino, NONE);
                    next_ino += 1;
                }
            }
        }
    };

    // 3. /Users/developer/Library: ~6,000,000 entries (120 groups x 250 dirs x 200 files)
    populate_tree(lib_id, "lib", 120, 250, 200, 10_000_000, 0);
    // 4. /Users/developer/Projects: ~18,000,000 entries (300 groups x 300 dirs x 200 files)
    populate_tree(proj_id, "repo", 300, 300, 200, 10_000_000, 6_000_000);
    // 5. /System: ~6,000,000 entries (120 groups x 250 dirs x 200 files)
    populate_tree(sys_id, "sys", 120, 250, 200, 10_000_000, 24_000_000);

    let gen_s = t0.elapsed().as_secs_f64();
    let walk = WalkResult {
        listings,
        stats: WalkStats::default(),
    };
    println!("Synthesized 30M-scale corpus in {:.2}s ({} listings)", gen_s, walk.listings.len());

    let t1 = Instant::now();
    let written = write_walk_to_snapshot_atomic(out_path, &walk, SnapshotBuildMeta::default())
        .expect("write 30M GLT1 snapshot");
    let build_s = t1.elapsed().as_secs_f64();
    drop(walk); // Release walk memory before mmap benchmark!

    println!(
        "Built & streamed 30M GLT1 v2 snapshot -> {} ({:.2} GiB) in {:.2}s",
        out_path.display(),
        written as f64 / (1024.0 * 1024.0 * 1024.0),
        build_s
    );
    cmd_bench_m1(out_path);
}

fn cmd_bench_live(db_path: &Path) {
    let snap = Arc::new(Snapshot::open_mmap_trusted(db_path).expect("open_mmap_trusted"));
    let live = LiveIndex::new(Arc::clone(&snap));
    let opts = QueryOptions::default();
    println!("============================================================");
    println!(
        "GLINT LIVEINDEX BENCHMARK ({} entries, empty overlay -> two-way merge fast paths)",
        snap.num_entries()
    );
    println!("============================================================");
    for &(q, label, key, dir) in &[
        ("Library", "PathAsc", SortKey::Path, SortDir::Asc),
        ("Library", "PathDesc", SortKey::Path, SortDir::Desc),
        ("Library", "NameAsc", SortKey::Name, SortDir::Asc),
        ("Library", "SizeDesc", SortKey::Size, SortDir::Desc),
        ("Library", "MtimeDesc", SortKey::Mtime, SortDir::Desc),
        ("e", "PathAsc", SortKey::Path, SortDir::Asc),
        ("e", "SizeDesc", SortKey::Size, SortDir::Desc),
        ("Contents/Resources", "PathAsc", SortKey::Path, SortDir::Asc),
        ("ScanSnap README .nib", "PathAsc", SortKey::Path, SortDir::Asc),
    ] {
        let t0 = Instant::now();
        let h = live.search(q, opts, SortSpec { key, dir }).unwrap();
        let rows = live.rows(h, 0, 100);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  {:<22} {:<10} -> {:7.2} ms  (hits={}, page={})",
            q,
            label,
            ms,
            live.count(h),
            rows.len()
        );
        live.close(h);
    }
}
