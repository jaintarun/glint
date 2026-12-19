//! End-to-end live FSEvents + Delta Overlay + Atomic Compaction integration tests
//! running against the real macOS filesystem and CoreServices `FSEventStream`.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use glint_core::{
    FsEventWatcher, LiveIndex, QueryOptions, Snapshot, SnapshotBuildMeta, SortDir, SortKey,
    SortSpec, current_event_id, volume_uuid_for_path, walk, write_walk_to_snapshot_atomic,
};

fn fresh_disk_paths(root: &Path) -> Vec<String> {
    let w = walk::scan_root(root.as_os_str().as_encoded_bytes(), 4).expect("fresh walk");
    let snap = Snapshot::from_bytes(glint_core::build_snapshot_bytes(
        &w,
        SnapshotBuildMeta::default(),
    ))
    .expect("fresh snap");
    let mut paths = Vec::with_capacity(snap.num_entries());
    for i in 0..snap.num_entries() {
        let (d, f) = snap.entry_path_parts(i);
        if d == "/" {
            paths.push(format!("/{f}"));
        } else {
            paths.push(format!("{d}/{f}"));
        }
    }
    paths.sort();
    paths
}

#[test]
fn live_fsevents_mutations_cross_parent_move_and_compaction() {
    let base_tmp = std::env::temp_dir().join(format!(
        "glint_live_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&base_tmp);
    fs::create_dir_all(&base_tmp).unwrap();
    // Canonicalize so macOS `/var` -> `/private/var` matches FSEvents paths exactly!
    let root = fs::canonicalize(&base_tmp).unwrap();
    let db_path = root.parent().unwrap().join(format!(
        "glint_live_db_{}.glt",
        std::process::id()
    ));

    // Seed initial directory tree
    fs::create_dir_all(root.join("Docs")).unwrap();
    fs::create_dir_all(root.join("OldFolder/Sub")).unwrap();
    fs::create_dir_all(root.join("TargetParent")).unwrap();
    fs::write(root.join("Docs/existing.txt"), "small").unwrap();
    fs::write(root.join("Docs/delete_me.txt"), "bye").unwrap();
    fs::write(root.join("OldFolder/Sub/deep_child.nib"), "nibdata").unwrap();

    // 1. Capture volume UUID & event ID BEFORE walking, and start real FSEvents stream!
    let vol_uuid = volume_uuid_for_path(&root).expect("volume_uuid_for_path");
    assert_ne!(vol_uuid, [0u8; 16], "macOS volume UUID should be non-zero");
    let start_ev = current_event_id();
    assert!(start_ev > 0, "FSEventsGetCurrentEventId should be > 0");

    let watcher = FsEventWatcher::start(&root, Some(start_ev), 0.05, false)
        .expect("start native macOS FsEventWatcher");

    // 2. Walk & build initial GLT1 v2 snapshot on disk
    let initial_walk = walk::scan_root(root.as_os_str().as_encoded_bytes(), 4).unwrap();
    let meta = SnapshotBuildMeta {
        fsevent_id: start_ev,
        generation: 1,
        volume_uuid: vol_uuid,
    };
    write_walk_to_snapshot_atomic(&db_path, &initial_walk, meta).unwrap();
    let snap = Arc::new(Snapshot::open_mmap(&db_path).unwrap());
    assert_eq!(snap.header.volume_uuid, vol_uuid);
    assert_eq!(snap.header.fsevent_id, start_ev);

    let live = LiveIndex::new_for_root(snap, root.to_str().unwrap());

    // Pin a handle BEFORE mutations to verify generation pinning & isolation!
    let pinned_before = live
        .search("delete_me", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(live.count(pinned_before), 1);

    // 3. Perform live filesystem mutations:
    //    (a) Create new file
    fs::write(root.join("Docs/fresh_notes.md"), "hello glint live").unwrap();
    //    (b) Grow existing base file (> 2000 bytes -> exercises meta_overrides!)
    fs::write(root.join("Docs/existing.txt"), vec![b'X'; 4096]).unwrap();
    //    (c) Delete existing base file
    fs::remove_file(root.join("Docs/delete_me.txt")).unwrap();
    //    (d) Cross-parent directory move/rename!
    fs::rename(
        root.join("OldFolder"),
        root.join("TargetParent/RenamedFolder"),
    )
    .unwrap();

    // 4. Pump real macOS FSEvents until our live view converges (bounded 5s wait)
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut received_events = 0usize;
    while Instant::now() < deadline {
        match watcher.receiver().recv_timeout(Duration::from_millis(100)) {
            Ok(batch) => {
                received_events += 1;
                live.apply_fsevent_batch(&batch).unwrap();
                // Check if all 4 mutations are visible yet
                let h_check = live
                    .search("RenamedFolder deep_child", QueryOptions::default(), SortSpec::default())
                    .unwrap();
                let found_move = live.count(h_check) == 1;
                live.close(h_check);
                let h_del = live
                    .search("delete_me", QueryOptions::default(), SortSpec::default())
                    .unwrap();
                let gone_del = live.count(h_del) == 0;
                live.close(h_del);
                let h_add = live
                    .search("fresh_notes", QueryOptions::default(), SortSpec::default())
                    .unwrap();
                let found_add = live.count(h_add) == 1;
                live.close(h_add);
                if found_move && gone_del && found_add {
                    break;
                }
            }
            Err(_) => continue,
        }
    }
    assert!(received_events > 0, "expected real macOS FSEventStream batches");

    // 5. Verify EVERY mutation via LiveIndex queries!
    // (a) Newly created file found with Match Path
    let h_new = live
        .search("Docs fresh_notes", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(live.all_paths(h_new), vec!["/Docs/fresh_notes.md"]);
    live.close(h_new);

    // (b) Modified base file matches `size:>2000` via in-place `meta_overrides`!
    let h_sz = live
        .search("existing size:>2000", QueryOptions::default(), SortSpec::default())
        .unwrap();
    let rows_sz = live.rows(h_sz, 0, 10);
    assert_eq!(rows_sz.len(), 1);
    assert_eq!(rows_sz[0].size, 4096);
    live.close(h_sz);

    // (c) Deleted base file is GONE in new searches...
    let h_gone = live
        .search("delete_me", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(live.count(h_gone), 0);
    live.close(h_gone);
    // ...while the OLD pinned handle STILL sees its coherent original generation!
    assert_eq!(live.count(pinned_before), 1);

    // (d) Cross-parent move: old ancestry is gone, new ancestry + slash-chain matches!
    let h_old = live
        .search("OldFolder deep_child", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(live.count(h_old), 0, "moved directory must NOT match old ancestry");
    live.close(h_old);

    let h_moved = live
        .search(
            "TargetParent/RenamedFolder deep_child",
            QueryOptions::default(),
            SortSpec::default(),
        )
        .unwrap();
    assert_eq!(
        live.all_paths(h_moved),
        vec!["/TargetParent/RenamedFolder/Sub/deep_child.nib"]
    );
    live.close(h_moved);

    // (e) Exact full-universe equality vs a fresh disk walk!
    let h_all = live.search("", QueryOptions::default(), SortSpec::default()).unwrap();
    let mut live_all = live.all_paths(h_all);
    live_all.sort();
    live.close(h_all);
    assert_eq!(live_all, fresh_disk_paths(&root), "LiveIndex diverged from disk!");

    // (f) Merged NameAsc sort across base + delta entries
    let h_name = live
        .search("", QueryOptions::default(), SortSpec { key: SortKey::Name, dir: SortDir::Asc })
        .unwrap();
    let name_rows = live.rows(h_name, 0, 100);
    for w in name_rows.windows(2) {
        assert!(w[0].filename.to_lowercase() <= w[1].filename.to_lowercase());
    }
    live.close(h_name);

    // 6. Atomic compaction to disk -> clean generation 2 base with 0 overlay entries!
    let compacted = live.compact_to_disk(&db_path).expect("compact_to_disk");
    assert_eq!(compacted.header.generation, 2);
    assert_eq!(live.view().overlay.alive_delta_count, 0);
    assert_eq!(live.view().overlay.tombstoned_count, 0);

    // Old pinned handle STILL works cleanly even after compaction swapped the base!
    assert_eq!(live.count(pinned_before), 1);
    live.close(pinned_before);

    // Post-compaction search matches disk 100%!
    let h_after = live.search("", QueryOptions::default(), SortSpec::default()).unwrap();
    let mut after_all = live.all_paths(h_after);
    after_all.sort();
    live.close(h_after);
    assert_eq!(after_all, fresh_disk_paths(&root), "Compacted snapshot diverged from disk!");

    // Cleanup
    drop(watcher);
    let _ = fs::remove_dir_all(&base_tmp);
    let _ = fs::remove_file(&db_path);
}

#[test]
fn gate2_fsevents_drop_stress_100_cycles() {
    let base_tmp = std::env::temp_dir().join(format!(
        "glint_drop_stress_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base_tmp);
    fs::create_dir_all(&base_tmp).unwrap();
    let root = fs::canonicalize(&base_tmp).unwrap();

    // Rapidly start & drop FSEventWatcher 100 times while filesystem writes fire callbacks!
    for i in 0..100usize {
        let w = FsEventWatcher::start(&root, None, 0.01, false).expect("start watcher");
        let _ = fs::write(root.join(format!("tick_{}.txt", i % 5)), format!("{i}"));
        drop(w);
    }

    let _ = fs::remove_dir_all(&base_tmp);
}

#[test]
fn gate2_all_overlay_p0_p1_regressions() {
    use std::os::unix::fs::symlink;
    use glint_core::FsEventBatch;

    let base_tmp = std::env::temp_dir().join(format!(
        "glint_gate2_reg_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&base_tmp);
    fs::create_dir_all(&base_tmp).unwrap();
    let root = fs::canonicalize(&base_tmp).unwrap();
    let db_path = root.parent().unwrap().join(format!(
        "glint_gate2_reg_{}.glt",
        std::process::id()
    ));

    // Initial base tree
    fs::create_dir_all(root.join("a")).unwrap();
    fs::create_dir_all(root.join("new")).unwrap();
    fs::create_dir_all(root.join("SwapDir")).unwrap();
    fs::create_dir_all(root.join("DirToFile")).unwrap();
    fs::write(root.join("a/base_child.txt"), "base").unwrap();
    fs::write(root.join("z_root.txt"), "z").unwrap();
    fs::write(root.join("SwapDir/old_ver.txt"), "v1").unwrap();
    fs::write(root.join("DirToFile/inside.txt"), "in").unwrap();
    fs::write(root.join("case_file.txt"), "case").unwrap();
    fs::write(root.join("link_me.txt"), "file").unwrap();

    let w0 = walk::scan_root(root.as_os_str().as_encoded_bytes(), 4).unwrap();
    write_walk_to_snapshot_atomic(&db_path, &w0, SnapshotBuildMeta::default()).unwrap();
    let snap = Arc::new(Snapshot::open_mmap(&db_path).unwrap());
    let live = LiveIndex::new_for_root(snap, root.to_str().unwrap());

    // 1. Ghost entries after move: add delta child `/a/extra.txt`, then move `/a` -> `/new/a`!
    fs::write(root.join("a/extra.txt"), "delta").unwrap();
    live.reconcile_dir_from_disk(root.join("a").to_str().unwrap()).unwrap();
    fs::rename(root.join("a"), root.join("new/a")).unwrap();
    live.reconcile_dir_from_disk(root.to_str().unwrap()).unwrap();
    live.reconcile_dir_from_disk(root.join("new").to_str().unwrap()).unwrap();

    let h_ghost = live.search("extra.txt", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(
        live.all_paths(h_ghost),
        vec!["/new/a/extra.txt"],
        "Ghost /a/extra.txt survived move!"
    );
    live.close(h_ghost);

    // 2. Atomic directory replacement (same name, DIFFERENT inode!)
    fs::create_dir_all(root.join("SwapDir_next")).unwrap();
    fs::write(root.join("SwapDir_next/new_ver.txt"), "v2").unwrap();
    fs::remove_dir_all(root.join("SwapDir")).unwrap();
    fs::rename(root.join("SwapDir_next"), root.join("SwapDir")).unwrap();
    live.reconcile_dir_from_disk(root.to_str().unwrap()).unwrap();

    let h_old = live.search("old_ver.txt", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(live.count(h_old), 0, "Old SwapDir contents must be purged on inode swap");
    live.close(h_old);
    let h_new = live.search("new_ver.txt", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(live.all_paths(h_new), vec!["/SwapDir/new_ver.txt"]);
    live.close(h_new);

    // 3. Case-only rename: `case_file.txt` -> `Case_File.txt`
    fs::rename(root.join("case_file.txt"), root.join("Case_File.txt")).unwrap();
    live.reconcile_dir_from_disk(root.to_str().unwrap()).unwrap();
    let h_cs_new = live.search("case:Case_File.txt", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(live.count(h_cs_new), 1, "case-only rename must be reflected");
    live.close(h_cs_new);
    let h_cs_old = live.search("case:case_file.txt", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(live.count(h_cs_old), 0, "old case must be gone");
    live.close(h_cs_old);

    // 4. Directory replaced by same-named file (including ENOTDIR on the dir path!)
    fs::remove_dir_all(root.join("DirToFile")).unwrap();
    fs::write(root.join("DirToFile"), "now_a_file").unwrap();
    live.reconcile_dir_from_disk(root.join("DirToFile").to_str().unwrap()).unwrap();
    let h_dtf = live.search("DirToFile", QueryOptions::default(), SortSpec::default()).unwrap();
    let rows_dtf = live.rows(h_dtf, 0, 10);
    assert_eq!(rows_dtf.len(), 1);
    assert!(!rows_dtf[0].is_dir, "DirToFile must be a file now");
    live.close(h_dtf);

    // 5. File replaced by symlink: `ext:txt` must NOT match a symlink!
    fs::remove_file(root.join("link_me.txt")).unwrap();
    symlink(root.join("z_root.txt"), root.join("link_me.txt")).unwrap();
    live.reconcile_dir_from_disk(root.to_str().unwrap()).unwrap();
    let h_sym = live.search("ext:txt link_me", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(live.count(h_sym), 0, "symlink must not match ext:txt");
    live.close(h_sym);

    // 6. Trailing `**` parity on delta: `SwapDir/**` matches child, NOT SwapDir itself!
    let h_gs = live.search("SwapDir/**", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(live.all_paths(h_gs), vec!["/SwapDir/new_ver.txt"]);
    live.close(h_gs);

    // 7. Honest watermark: `full_rescan_needed` MUST NOT advance `last_fsevent_id`!
    let before_wm = live.last_fsevent_id();
    live.apply_fsevent_batch(&FsEventBatch {
        dirty_files: Vec::new(),
        dirty_dirs: Vec::new(),
        must_rescan_roots: Vec::new(),
        full_rescan_needed: true,
        max_event_id: 999_999,
    })
    .unwrap();
    assert!(live.needs_full_rescan());
    assert_eq!(live.last_fsevent_id(), before_wm, "watermark must not advance on full_rescan_needed");

    // 8. 300+ delta entries total-order Path sort across ALL 10 SortSpecs + pre/post compaction equality!
    fs::create_dir_all(root.join("m_new_dir/sub")).unwrap();
    for i in 0..300usize {
        if i % 3 == 0 {
            fs::write(root.join(format!("m_root_{i:03}.dat")), vec![b'a'; i + 1]).unwrap();
        } else if i % 3 == 1 {
            fs::write(root.join(format!("m_new_dir/item_{i:03}.dat")), vec![b'b'; i + 1]).unwrap();
        } else {
            fs::write(root.join(format!("m_new_dir/sub/leaf_{i:03}.dat")), vec![b'c'; i + 1]).unwrap();
        }
    }
    live.reconcile_dir_from_disk(root.to_str().unwrap()).unwrap();

    // Test ALL 10 sort combinations (no panics!)
    for key in [SortKey::Path, SortKey::Name, SortKey::Size, SortKey::Mtime, SortKey::Crtime] {
        for dir in [SortDir::Asc, SortDir::Desc] {
            let h = live.search("", QueryOptions::default(), SortSpec { key, dir }).unwrap();
            let all = live.rows(h, 0, live.count(h));
            assert_eq!(all.len(), live.count(h));
            live.close(h);
        }
    }

    // Pin a handle before compaction and verify PathAsc order matches compacted snapshot BIT-FOR-BIT!
    let h_pre = live.search("", QueryOptions::default(), SortSpec::default()).unwrap();
    let pre_path_order = live.all_paths(h_pre);

    live.compact_to_disk(&db_path).expect("compact");
    // Pinned handle still retrieves exact rows after compaction!
    assert_eq!(live.all_paths(h_pre), pre_path_order);
    live.close(h_pre);

    let h_post = live.search("", QueryOptions::default(), SortSpec::default()).unwrap();
    let post_path_order = live.all_paths(h_post);
    live.close(h_post);

    assert_eq!(
        pre_path_order, post_path_order,
        "Live PathAsc order BEFORE compaction must match compacted GLT1 PathAsc order!"
    );

    let _ = fs::remove_dir_all(&base_tmp);
    let _ = fs::remove_file(&db_path);
}

#[test]
fn gate2_recheck_firmlink_case_dir_rename_and_recursive_retry() {
    use std::os::unix::fs::PermissionsExt;
    use glint_core::FsEventBatch;

    // 1. P0-1 Regression: Reconciling real `/usr` (contains firmlinked `/usr/local`) MUST NOT
    //    falsely detach `/usr/local`!
    #[cfg(target_os = "macos")]
    {
        let usr_walk = walk::scan_root(b"/usr", 4).expect("walk /usr");
        let bytes = glint_core::build_snapshot_bytes(&usr_walk, SnapshotBuildMeta::default());
        let snap = Arc::new(Snapshot::from_bytes(bytes).unwrap());
        let live = LiveIndex::new_for_root(snap, "/usr");
        let rep = live.reconcile_dir_from_disk("/usr").unwrap();
        assert_eq!(
            (rep.added, rep.removed, rep.modified),
            (0, 0, 0),
            "reconciling /usr with firmlinked /usr/local must be a no-op, got {rep:?}"
        );
    }

    // 2. P0-2 Regression: Case-only directory rename (`photos` -> `Photos`) with BOTH spellings
    //    reported dirty (as APFS FSEvents does!) MUST leave 0 `/photos/...` ghosts!
    let base_tmp = std::env::temp_dir().join(format!(
        "glint_recheck_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&base_tmp);
    fs::create_dir_all(base_tmp.join("photos")).unwrap();
    for i in 0..7usize {
        fs::write(base_tmp.join(format!("photos/img_{i}.jpg")), "jpg").unwrap();
    }
    let root = fs::canonicalize(&base_tmp).unwrap();
    let w0 = walk::scan_root(root.as_os_str().as_encoded_bytes(), 4).unwrap();
    let snap = Arc::new(
        Snapshot::from_bytes(glint_core::build_snapshot_bytes(&w0, SnapshotBuildMeta::default()))
            .unwrap(),
    );
    let live = LiveIndex::new_for_root(snap, root.to_str().unwrap());

    fs::rename(root.join("photos"), root.join("Photos")).unwrap();
    // Deliver child spellings AND parent in a single batch (simulating real APFS FSEvents!)
    live.apply_fsevent_batch(&FsEventBatch {
        dirty_files: Vec::new(),
        dirty_dirs: vec![
            root.join("photos").to_string_lossy().into_owned(),
            root.join("Photos").to_string_lossy().into_owned(),
            root.to_string_lossy().into_owned(),
        ],
        must_rescan_roots: Vec::new(),
        full_rescan_needed: false,
        max_event_id: 50,
    })
    .unwrap();

    let h = live.search("", QueryOptions::default(), SortSpec::default()).unwrap();
    let mut got = live.all_paths(h);
    got.sort();
    live.close(h);
    assert_eq!(got, fresh_disk_paths(&root), "case-only dir rename left ghosts!");
    assert_eq!(got.len(), 8);

    // 3. Codex P0 Regression: Failed recursive rescan root preserves `recursive = true` on retry
    //    AND holds the watermark until recovery succeeds!
    let locked = root.join("LockedSub");
    let deep = locked.join("Deep");
    fs::create_dir_all(&deep).unwrap();
    fs::write(deep.join("hidden_until_recovered.txt"), "secret").unwrap();
    // Sync parent first while readable, then lock `LockedSub`, mutate inside `Deep` via chmod cycle
    live.reconcile_dir_from_disk(root.to_str().unwrap()).unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();

    live.apply_fsevent_batch(&FsEventBatch {
        dirty_files: Vec::new(),
        dirty_dirs: Vec::new(),
        must_rescan_roots: vec![locked.to_string_lossy().into_owned()],
        full_rescan_needed: false,
        max_event_id: 100,
    })
    .unwrap();
    assert_eq!(
        live.last_fsevent_id(),
        50,
        "watermark must NOT advance while recursive rescan failed"
    );

    // Restore permissions, create another deep file inside `Deep`, then trigger retry via empty batch!
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(deep.join("created_while_locked.txt"), "recovered").unwrap();

    live.apply_fsevent_batch(&FsEventBatch {
        dirty_files: Vec::new(),
        dirty_dirs: Vec::new(),
        must_rescan_roots: Vec::new(),
        full_rescan_needed: false,
        max_event_id: 102,
    })
    .unwrap();
    assert_eq!(
        live.last_fsevent_id(),
        102,
        "watermark should advance once recursive retry succeeds"
    );
    let h_rec = live
        .search("created_while_locked.txt", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(
        live.count(h_rec),
        1,
        "recursive retry must descend into Deep and find created_while_locked.txt!"
    );
    live.close(h_rec);

    let _ = fs::remove_dir_all(&base_tmp);
}

#[test]
fn tcc_permission_denied_cache_backoff_permission_change_and_dedup() {
    use std::os::unix::fs::PermissionsExt;
    use glint_core::FsEventBatch;

    let base_tmp = std::env::temp_dir().join(format!(
        "glint_tcc_reg_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&base_tmp);
    fs::create_dir_all(base_tmp.join("Protected/Inner")).unwrap();
    fs::create_dir_all(base_tmp.join("Normal")).unwrap();
    fs::write(base_tmp.join("Protected/Inner/secret.txt"), "data").unwrap();
    fs::write(base_tmp.join("Normal/a.txt"), "hello").unwrap();

    let root = fs::canonicalize(&base_tmp).unwrap();
    let w0 = walk::scan_root(root.as_os_str().as_encoded_bytes(), 4).unwrap();
    let snap = Arc::new(
        Snapshot::from_bytes(glint_core::build_snapshot_bytes(&w0, SnapshotBuildMeta::default()))
            .unwrap(),
    );
    let live = LiveIndex::new_for_root(snap, root.to_str().unwrap());

    let protected = root.join("Protected");
    let normal = root.join("Normal");

    // 1. Lock `Protected` (`chmod 000` -> EACCES) and hammer it with 50 repeated FSEvent batches.
    //    It must only attempt `open()` ONCE, caching all subsequent attempts with 0 repeated denials!
    fs::set_permissions(&protected, fs::Permissions::from_mode(0o000)).unwrap();
    let p_str = protected.to_string_lossy().into_owned();

    for ev_id in 10..60u64 {
        live.apply_fsevent_batch(&FsEventBatch {
            dirty_files: Vec::new(),
            dirty_dirs: vec![p_str.clone(), p_str.clone(), p_str.clone()],
            must_rescan_roots: Vec::new(),
            full_rescan_needed: false,
            max_event_id: ev_id,
        })
        .unwrap();
    }

    let m_locked = live.metrics();
    assert_eq!(
        m_locked.permission_denials, 1,
        "denied directory must NOT be re-opened on every batch (got {m_locked:?})"
    );
    assert_eq!(
        m_locked.dirs_enumerated, 1,
        "only the initial open attempt should enumerate (got {m_locked:?})"
    );
    assert!(
        m_locked.denied_cache_hits >= 49,
        "expected >= 49 suppressed retries, got {m_locked:?}"
    );
    assert_eq!(m_locked.denied_dirs_cached, 1);

    // 2. Duplicate dirty_dirs in a single batch must coalesce to a single directory enumeration.
    fs::write(normal.join("b.txt"), "world").unwrap();
    let n_str = normal.to_string_lossy().into_owned();
    let before_enum = live.metrics().dirs_enumerated;
    live.apply_fsevent_batch(&FsEventBatch {
        dirty_files: Vec::new(),
        dirty_dirs: vec![n_str; 100],
        must_rescan_roots: Vec::new(),
        full_rescan_needed: false,
        max_event_id: 70,
    })
    .unwrap();
    assert_eq!(
        live.metrics().dirs_enumerated - before_enum,
        1,
        "100 duplicate dirty_dirs in one batch must enumerate the directory exactly once"
    );
    let h_b = live.search("b.txt", QueryOptions::default(), SortSpec::default()).unwrap();
    assert_eq!(live.count(h_b), 1);
    live.close(h_b);

    // 3. Permission change (`chmod 000 -> 755`): `lstat` fingerprint change must immediately
    //    invalidate the denied cache and index newly created files!
    fs::set_permissions(&protected, fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(protected.join("unlocked.txt"), "now visible").unwrap();
    live.apply_fsevent_batch(&FsEventBatch {
        dirty_files: Vec::new(),
        dirty_dirs: Vec::new(),
        must_rescan_roots: Vec::new(),
        full_rescan_needed: false,
        max_event_id: 80,
    })
    .unwrap();

    let h_un = live
        .search("unlocked.txt", QueryOptions::default(), SortSpec::default())
        .unwrap();
    assert_eq!(
        live.count(h_un),
        1,
        "chmod 000 -> 755 must immediately invalidate denied cache and index unlocked.txt"
    );
    live.close(h_un);
    assert_eq!(live.metrics().denied_dirs_cached, 0);
    assert_eq!(live.last_fsevent_id(), 80);

    let _ = fs::remove_dir_all(&base_tmp);
}

#[test]
fn high_churn_coalescing_and_ignore_self_events() {
    let base_tmp = std::env::temp_dir().join(format!(
        "glint_churn_self_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&base_tmp);
    fs::create_dir_all(base_tmp.join("Churn")).unwrap();
    let root = fs::canonicalize(&base_tmp).unwrap();

    // 1. Self-generated events with `ignore_self = true`: writing files from this process
    //    must NOT generate an FSEvent loop back into the watcher!
    let self_watcher = FsEventWatcher::start(&root, None, 0.05, true).expect("start ignore_self watcher");
    for i in 0..25 {
        fs::write(root.join(format!("Churn/self_{i}.tmp")), format!("{i}")).unwrap();
    }
    let mut self_batches = 0usize;
    let deadline = Instant::now() + Duration::from_millis(350);
    while Instant::now() < deadline {
        if self_watcher
            .receiver()
            .recv_timeout(Duration::from_millis(50))
            .is_ok()
        {
            self_batches += 1;
        }
    }
    drop(self_watcher);
    assert_eq!(
        self_batches, 0,
        "ignore_self=true watcher must suppress self-generated file writes (got {self_batches} batches)"
    );

    // 2. High-churn burst (200 rapid file writes/updates/deletes) with `ignore_self = false`
    //    must coalesce cleanly into far fewer directory enumerations than individual mutations
    //    while converging to 100% disk accuracy.
    let w0 = walk::scan_root(root.as_os_str().as_encoded_bytes(), 4).unwrap();
    let snap = Arc::new(
        Snapshot::from_bytes(glint_core::build_snapshot_bytes(&w0, SnapshotBuildMeta::default()))
            .unwrap(),
    );
    let live = LiveIndex::new_for_root(snap, root.to_str().unwrap());
    let start_ev = current_event_id();
    let watcher = FsEventWatcher::start(&root, Some(start_ev), 0.15, false).expect("start watcher");

    for i in 0..100 {
        let p = root.join(format!("Churn/burst_{i:03}.txt"));
        fs::write(&p, format!("v1-{i}")).unwrap();
        fs::write(&p, format!("v2-{i}")).unwrap();
        if i % 2 == 0 {
            fs::remove_file(&p).unwrap();
        }
    }

    let deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < deadline {
        if let Ok(mut batch) = watcher.receiver().recv_timeout(Duration::from_millis(120)) {
            while let Ok(more) = watcher.receiver().try_recv() {
                batch.dirty_files.extend(more.dirty_files);
                batch.dirty_dirs.extend(more.dirty_dirs);
                batch.must_rescan_roots.extend(more.must_rescan_roots);
                batch.full_rescan_needed |= more.full_rescan_needed;
                batch.max_event_id = batch.max_event_id.max(more.max_event_id);
            }
            live.apply_fsevent_batch(&batch).unwrap();
            let h = live
                .search("burst_099.txt", QueryOptions::default(), SortSpec::default())
                .unwrap();
            let found = live.count(h) == 1;
            live.close(h);
            if found {
                break;
            }
        }
    }
    drop(watcher);

    let m = live.metrics();
    assert!(
        m.dirs_enumerated <= 10,
        "250 rapid file mutations in one dir should coalesce to <= 10 enumerations, got {m:?}"
    );
    let h_all = live.search("", QueryOptions::default(), SortSpec::default()).unwrap();
    let mut live_all = live.all_paths(h_all);
    live_all.sort();
    live.close(h_all);
    assert_eq!(live_all, fresh_disk_paths(&root), "index diverged after high-churn burst");

    let _ = fs::remove_dir_all(&base_tmp);
}
