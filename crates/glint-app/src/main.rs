//! Glint — Native Metal-accelerated GPUI desktop file search for macOS.
//!
//! Powered directly by `glint-core`'s `LiveIndex` (zero IPC/JSON/WebKit overhead) and
//! `longbridge/gpui-kit`'s 120 FPS virtualized `DataTable`.

extern crate gpui_kit as gpui;

mod history;
mod macos;
mod preview;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use glint_core::{
    FsEventWatcher, HighlightSpan, LiveIndex, QueryOptions, ResultRow, SearchHandle, Snapshot,
    SnapshotBuildMeta, SortDir, SortKey, SortSpec, current_event_id, volume_uuid_for_path, walk,
    write_walk_to_snapshot_atomic,
};
use gpui_kit::assets::Assets;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::resizable::{h_resizable, resizable_panel};
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::table::{
    Column, ColumnSort, DataTable, TableDelegate, TableEvent, TableState,
};
use gpui_kit::component::{
    ActiveTheme as _, Icon, IconName, Sizable as _, Theme, ThemeMode, h_flex, v_flex,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::history::{HistoryEntry, SearchHistory, format_relative_time};
use crate::macos::MacEvent;
use crate::preview::{CodeLang, PreviewContent, PreviewData, TokenKind, load_preview, tokenize_code_line};

actions!(
    glint,
    [
        Quit,
        FocusSearch,
        ToggleFocus,
        ToggleHistory,
        TogglePreview,
        HistoryPrev,
        HistoryNext,
        OpenSelected,
        RevealInFinder,
        CopySelectedPath,
        QuickLookSelected,
        ClearOrEscape,
    ]
);

const PAGE_WINDOW: usize = 256;
const HISTORY_VISIBLE_LIMIT: usize = 12;
const HISTORY_SETTLE_DELAY: Duration = Duration::from_millis(1500);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScopeFilter {
    All,
    Files,
    Folders,
}

impl ScopeFilter {
    fn next(self) -> Self {
        match self {
            ScopeFilter::All => ScopeFilter::Files,
            ScopeFilter::Files => ScopeFilter::Folders,
            ScopeFilter::Folders => ScopeFilter::All,
        }
    }

    fn label(self) -> &'static str {
        match self {
            ScopeFilter::All => "All",
            ScopeFilter::Files => "Files",
            ScopeFilter::Folders => "Folders",
        }
    }

    fn as_key(self) -> &'static str {
        match self {
            ScopeFilter::All => "all",
            ScopeFilter::Files => "files",
            ScopeFilter::Folders => "folders",
        }
    }

    fn from_key(s: &str) -> Self {
        match s {
            "files" => ScopeFilter::Files,
            "folders" => ScopeFilter::Folders,
            _ => ScopeFilter::All,
        }
    }

    fn query_prefix(self) -> &'static str {
        match self {
            ScopeFilter::All => "",
            ScopeFilter::Files => "file: ",
            ScopeFilter::Folders => "folder: ",
        }
    }
}

#[derive(Clone, Debug)]
enum EngineStatus {
    Loading(String),
    Live {
        total_indexed: usize,
    },
    Error(String),
}

struct SharedBackend {
    live: Option<Arc<LiveIndex>>,
    status: EngineStatus,
    needs_ui_refresh: bool,
    reindexing: Arc<AtomicBool>,
}

// --- Virtualized DataTable Delegate (13.6M+ rows via sliding 256-row window cache) ---

struct GlintTableDelegate {
    columns: Vec<Column>,
    live: Option<Arc<LiveIndex>>,
    handle: Option<SearchHandle>,
    total_rows: usize,
    sort: SortSpec,
    /// Sliding viewport page cache `[cache_offset .. cache_offset + cache_rows.len())`
    cache_offset: usize,
    cache_rows: Vec<ResultRow>,
    on_sort_changed: Box<dyn Fn(SortSpec) + 'static>,
}

impl GlintTableDelegate {
    fn new(on_sort_changed: impl Fn(SortSpec) + 'static) -> Self {
        let columns = vec![
            Column::new("name", "Name")
                .width(px(330.))
                .min_width(px(140.))
                .sortable(),
            Column::new("path", "Path")
                .width(px(520.))
                .min_width(px(180.))
                .sort(ColumnSort::Ascending),
            Column::new("size", "Size")
                .width(px(105.))
                .min_width(px(75.))
                .text_right()
                .sortable(),
            Column::new("mtime", "Date Modified")
                .width(px(155.))
                .min_width(px(120.))
                .text_right()
                .sortable(),
        ];
        Self {
            columns,
            live: None,
            handle: None,
            total_rows: 0,
            sort: SortSpec::default(),
            cache_offset: 0,
            cache_rows: Vec::new(),
            on_sort_changed: Box::new(on_sort_changed),
        }
    }

    fn set_results(
        &mut self,
        live: Arc<LiveIndex>,
        handle: SearchHandle,
        total_rows: usize,
        sort: SortSpec,
    ) {
        if let (Some(old_live), Some(old_h)) = (&self.live, self.handle) {
            old_live.close(old_h);
        }
        self.live = Some(live);
        self.handle = Some(handle);
        self.total_rows = total_rows;
        self.sort = sort;
        self.cache_offset = 0;
        self.cache_rows.clear();
        self.sync_column_sort_indicators();
    }

    fn sync_column_sort_indicators(&mut self) {
        let col_sort = match self.sort.dir {
            SortDir::Asc => ColumnSort::Ascending,
            SortDir::Desc => ColumnSort::Descending,
        };
        for (i, col) in self.columns.iter_mut().enumerate() {
            let active = matches!(
                (i, self.sort.key),
                (0, SortKey::Name) | (1, SortKey::Path) | (2, SortKey::Size) | (3, SortKey::Mtime)
            );
            col.sort = Some(if active { col_sort } else { ColumnSort::Default });
        }
    }

    fn get_row(&mut self, row_ix: usize) -> Option<&ResultRow> {
        if row_ix >= self.total_rows {
            return None;
        }
        let in_cache = row_ix >= self.cache_offset
            && row_ix < self.cache_offset + self.cache_rows.len();
        if !in_cache {
            let live = self.live.as_ref()?;
            let handle = self.handle?;
            let start = row_ix.saturating_sub(32);
            self.cache_rows = live.rows(handle, start, PAGE_WINDOW);
            self.cache_offset = start;
        }
        self.cache_rows.get(row_ix - self.cache_offset)
    }

    fn full_path_at(&mut self, row_ix: usize) -> Option<String> {
        let r = self.get_row(row_ix)?;
        Some(join_display_path(&r.dir_path, &r.filename))
    }
}

impl Drop for GlintTableDelegate {
    fn drop(&mut self) {
        if let (Some(live), Some(h)) = (&self.live, self.handle) {
            live.close(h);
        }
    }
}

impl TableDelegate for GlintTableDelegate {
    fn columns_count(&self, _: &App) -> usize {
        self.columns.len()
    }

    fn rows_count(&self, _: &App) -> usize {
        self.total_rows
    }

    fn column(&self, col_ix: usize, _: &App) -> Column {
        self.columns[col_ix].clone()
    }

    fn perform_sort(
        &mut self,
        col_ix: usize,
        sort: ColumnSort,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) {
        let key = match col_ix {
            0 => SortKey::Name,
            1 => SortKey::Path,
            2 => SortKey::Size,
            3 => SortKey::Mtime,
            _ => SortKey::Path,
        };
        let dir = match sort {
            ColumnSort::Descending => SortDir::Desc,
            ColumnSort::Ascending => SortDir::Asc,
            ColumnSort::Default => {
                // Default to Desc for Size/Mtime (largest/newest first!), Asc for Name/Path
                if matches!(key, SortKey::Size | SortKey::Mtime) {
                    SortDir::Desc
                } else {
                    SortDir::Asc
                }
            }
        };
        let spec = SortSpec { key, dir };
        self.sort = spec;
        self.sync_column_sort_indicators();
        if let (Some(live), Some(handle)) = (&self.live, self.handle) {
            live.sort(handle, spec);
            self.cache_rows.clear();
            self.cache_offset = 0;
        }
        (self.on_sort_changed)(spec);
        cx.notify();
    }

    fn render_td(
        &mut self,
        row_ix: usize,
        col_ix: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let accent = theme.primary;
        let hl_bg = theme.primary.opacity(0.18);

        let Some(row) = self.get_row(row_ix).cloned() else {
            return div().into_any_element();
        };

        match col_ix {
            // Column 0: Folder/File icon + Filename with UTF-16 highlight spans
            0 => {
                let icon_name = if row.is_dir {
                    IconName::Folder
                } else {
                    IconName::File
                };
                let icon_color = if row.is_dir { accent } else { muted };
                let name_color = if row.is_hidden { muted } else { fg };
                let styled = build_highlighted_text(
                    &row.filename,
                    &row.filename_highlights,
                    accent,
                    hl_bg,
                );
                h_flex()
                    .w_full()
                    .items_center()
                    .gap_2()
                    .overflow_hidden()
                    .child(Icon::new(icon_name).small().text_color(icon_color))
                    .child(
                        div()
                            .flex_1()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .text_sm()
                            .text_color(name_color)
                            .child(styled),
                    )
                    .into_any_element()
            }
            // Column 1: Directory Path with highlight spans
            1 => {
                let styled = build_highlighted_text(
                    &row.dir_path,
                    &row.dir_path_highlights,
                    accent,
                    hl_bg,
                );
                div()
                    .w_full()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .text_sm()
                    .text_color(muted)
                    .child(styled)
                    .into_any_element()
            }
            // Column 2: Human-readable Size
            2 => {
                let s = if row.is_dir {
                    "—".to_string()
                } else {
                    format_size(row.size)
                };
                div()
                    .w_full()
                    .text_right()
                    .text_sm()
                    .text_color(muted)
                    .child(s)
                    .into_any_element()
            }
            // Column 3: Local Date Modified
            3 => div()
                .w_full()
                .text_right()
                .text_sm()
                .text_color(muted)
                .child(format_timestamp(row.mtime))
                .into_any_element(),
            _ => div().into_any_element(),
        }
    }
}

// --- Main Application View ---

struct GlintApp {
    backend: Arc<Mutex<SharedBackend>>,
    input_state: Entity<InputState>,
    table_state: Entity<TableState<GlintTableDelegate>>,
    focus_handle: FocusHandle,
    match_path: bool,
    case_sensitive: bool,
    scope: ScopeFilter,
    sort_spec: Arc<Mutex<SortSpec>>,
    last_query: String,
    last_latency_ms: f64,
    last_hits: usize,
    last_error: Option<String>,
    selected_row: Option<usize>,
    selected_path: Option<String>,
    status_snapshot: EngineStatus,
    active_cancel: Option<Arc<AtomicBool>>,
    history: SearchHistory,
    history_open: bool,
    history_selected: usize,
    last_input_change: Option<Instant>,
    last_recorded_sig: Option<(String, bool, bool, ScopeFilter)>,
    preview_open: bool,
    preview_gen: u64,
    preview_loading_path: Option<String>,
    preview_data: Option<PreviewData>,
    mac_events: Arc<Mutex<Receiver<MacEvent>>>,
    _subscriptions: Vec<Subscription>,
}

impl GlintApp {
    fn new(
        backend: Arc<Mutex<SharedBackend>>,
        mac_events: Arc<Mutex<Receiver<MacEvent>>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let input_state = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder(format!(
                    "Search files… ({} summon · ⌘⇧H history · e.g. Contents/Resources .nib)",
                    macos::hotkey_display_label()
                ))
        });

        let sort_spec = Arc::new(Mutex::new(SortSpec::default()));
        let sort_shared = Arc::clone(&sort_spec);
        let delegate = GlintTableDelegate::new(move |spec| {
            *sort_shared.lock().unwrap() = spec;
        });
        let table_state = cx.new(|cx| {
            TableState::new(delegate, window, cx)
                .col_resizable(true)
                .sortable(true)
                .col_movable(false)
                .col_selectable(false)
        });

        // Focus search bar immediately on launch
        input_state.update(cx, |state, cx| {
            state.focus(window, cx);
        });

        let mut subscriptions = Vec::new();

        // Live keystroke search subscription
        subscriptions.push(cx.subscribe_in(&input_state, window, {
            let input_state = input_state.clone();
            move |this, _, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    let q = input_state.read(cx).value().to_string();
                    this.last_query = q;
                    this.last_input_change = Some(Instant::now());
                    this.history_selected = 0;
                    this.run_search(cx);
                }
                InputEvent::PressEnter { .. } => {
                    if this.history_open {
                        this.apply_selected_history(window, cx);
                    } else {
                        this.record_current_query(true);
                        this.open_selected(cx);
                    }
                }
                _ => {}
            }
        }));

        // Table selection & double-click subscription
        subscriptions.push(cx.subscribe_in(&table_state, window, {
            move |this, table, ev: &TableEvent, _window, cx| match ev {
                TableEvent::SelectRow(ix) => {
                    this.history_open = false;
                    this.selected_row = Some(*ix);
                    this.selected_path = table.update(cx, |t, _| t.delegate_mut().full_path_at(*ix));
                    this.refresh_preview(cx);
                    cx.notify();
                }
                TableEvent::DoubleClickedRow(ix) => {
                    this.history_open = false;
                    this.selected_row = Some(*ix);
                    this.record_current_query(true);
                    if let Some(path) = table.update(cx, |t, _| t.delegate_mut().full_path_at(*ix)) {
                        this.selected_path = Some(path.clone());
                        spawn_open(&path);
                    }
                    cx.notify();
                }
                _ => {}
            }
        }));

        // Poll macOS native events (50ms) + background indexer / settle history (250ms)
        cx.spawn_in(window, async move |this, cx| {
            let mut tick: u32 = 0;
            loop {
                cx.background_executor().timer(Duration::from_millis(50)).await;
                tick = tick.wrapping_add(1);
                let keep_going = this.update_in(cx, |app, window, cx| {
                    // 1. Drain native macOS hotkey / menu bar events immediately
                    let pending_events: Vec<MacEvent> = {
                        let rx = app.mac_events.lock().unwrap();
                        let mut out = Vec::new();
                        while let Ok(ev) = rx.try_recv() {
                            out.push(ev);
                        }
                        out
                    };
                    for ev in pending_events {
                        match ev {
                            MacEvent::FocusSearch => {
                                app.input_state.update(cx, |s, cx| s.focus(window, cx));
                                cx.notify();
                            }
                            MacEvent::ShowHistory => {
                                app.history_open = true;
                                app.history_selected = 0;
                                app.input_state.update(cx, |s, cx| s.focus(window, cx));
                                cx.notify();
                            }
                            MacEvent::TogglePreview => {
                                app.toggle_preview(cx);
                            }
                            MacEvent::Reindex => {
                                app.trigger_reindex();
                            }
                            MacEvent::Quit => {
                                cx.quit();
                                return;
                            }
                        }
                    }

                    // 2. Every 250ms: sync backend status + idle-settle search history
                    if tick % 5 == 0 {
                        let (status, should_refresh) = {
                            let mut guard = app.backend.lock().unwrap();
                            let refresh = guard.needs_ui_refresh;
                            guard.needs_ui_refresh = false;
                            (guard.status.clone(), refresh)
                        };
                        app.status_snapshot = status;

                        if let Some(t) = app.last_input_change {
                            if t.elapsed() >= HISTORY_SETTLE_DELAY && app.last_hits > 0 {
                                app.record_current_query(false);
                                app.last_input_change = None;
                            }
                        }

                        if should_refresh {
                            app.run_search(cx);
                        } else {
                            cx.notify();
                        }
                    }
                });
                if keep_going.is_err() {
                    break;
                }
            }
        })
        .detach();

        let status_snapshot = backend.lock().unwrap().status.clone();
        let mut app = Self {
            backend,
            input_state,
            table_state,
            focus_handle: cx.focus_handle(),
            match_path: true,
            case_sensitive: false,
            scope: ScopeFilter::All,
            sort_spec,
            last_query: String::new(),
            last_latency_ms: 0.0,
            last_hits: 0,
            last_error: None,
            selected_row: None,
            selected_path: None,
            status_snapshot,
            active_cancel: None,
            history: SearchHistory::load_default(),
            history_open: false,
            history_selected: 0,
            last_input_change: None,
            last_recorded_sig: None,
            preview_open: false,
            preview_gen: 0,
            preview_loading_path: None,
            preview_data: None,
            mac_events,
            _subscriptions: subscriptions,
        };
        app.run_search(cx);
        app
    }

    fn toggle_preview(&mut self, cx: &mut Context<Self>) {
        self.preview_open = !self.preview_open;
        if self.preview_open {
            self.refresh_preview(cx);
        }
        cx.notify();
    }

    fn refresh_preview(&mut self, cx: &mut Context<Self>) {
        if !self.preview_open {
            return;
        }
        let Some(path) = self.selected_path.clone() else {
            self.preview_gen = self.preview_gen.wrapping_add(1);
            self.preview_loading_path = None;
            self.preview_data = None;
            return;
        };
        if self.preview_data.as_ref().map(|d| d.path.as_str()) == Some(path.as_str())
            && self.preview_loading_path.is_none()
        {
            return;
        }
        if self.preview_loading_path.as_deref() == Some(path.as_str()) {
            return;
        }

        self.preview_gen = self.preview_gen.wrapping_add(1);
        let generation = self.preview_gen;
        self.preview_loading_path = Some(path.clone());
        let bg_path = path.clone();

        cx.spawn(async move |this, cx| {
            let data = cx
                .background_executor()
                .spawn(async move { load_preview(&bg_path) })
                .await;
            let _ = this.update(cx, |app, cx| {
                if app.preview_gen == generation {
                    app.preview_loading_path = None;
                    app.preview_data = Some(data);
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn record_current_query(&mut self, explicit: bool) {
        let trimmed = self.last_query.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        let sig = (trimmed.clone(), self.match_path, self.case_sensitive, self.scope);
        if !explicit && self.last_recorded_sig.as_ref() == Some(&sig) {
            return;
        }
        if self.history.record(
            &trimmed,
            self.match_path,
            self.case_sensitive,
            self.scope.as_key(),
            explicit,
        ) {
            self.last_recorded_sig = Some(sig);
        }
    }

    fn visible_history(&self) -> Vec<(usize, HistoryEntry)> {
        self.history
            .filtered(&self.last_query, HISTORY_VISIBLE_LIMIT)
            .into_iter()
            .map(|(idx, e)| (idx, e.clone()))
            .collect()
    }

    fn apply_history_entry(
        &mut self,
        entry: &HistoryEntry,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.match_path = entry.match_path;
        self.case_sensitive = entry.case_sensitive;
        self.scope = ScopeFilter::from_key(&entry.scope);
        self.last_query = entry.query.clone();
        self.history_open = false;
        self.history_selected = 0;
        self.last_input_change = None;
        self.input_state.update(cx, |s, cx| {
            s.set_value(entry.query.clone(), window, cx);
            s.focus(window, cx);
        });
        self.record_current_query(true);
        self.run_search(cx);
    }

    fn apply_selected_history(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let items = self.visible_history();
        if let Some((_, entry)) = items.get(self.history_selected).or_else(|| items.first()) {
            let entry = entry.clone();
            self.apply_history_entry(&entry, window, cx);
        } else {
            self.history_open = false;
            cx.notify();
        }
    }

    fn step_history(&mut self, delta: isize, window: &mut Window, cx: &mut Context<Self>) {
        let items = self.visible_history();
        if items.is_empty() {
            self.history_open = false;
            cx.notify();
            return;
        }
        if !self.history_open {
            self.history_open = true;
            self.history_selected = if delta < 0 { items.len() - 1 } else { 0 };
        } else {
            let len = items.len() as isize;
            self.history_selected = (self.history_selected as isize + delta).rem_euclid(len) as usize;
        }
        self.input_state.update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    fn effective_query(&self) -> String {
        let prefix = self.scope.query_prefix();
        if prefix.is_empty() {
            self.last_query.clone()
        } else if self.last_query.trim().is_empty() {
            prefix.trim().to_string()
        } else {
            format!("{prefix}{}", self.last_query)
        }
    }

    fn run_search(&mut self, cx: &mut Context<Self>) {
        if let Some(prev) = self.active_cancel.take() {
            prev.store(true, Ordering::Relaxed);
        }

        let live_opt = self.backend.lock().unwrap().live.clone();
        let Some(live) = live_opt else {
            return;
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));

        let query = self.effective_query();
        let opts = QueryOptions {
            match_path: self.match_path,
            case_sensitive: self.case_sensitive,
        };
        let sort = *self.sort_spec.lock().unwrap();

        let t0 = Instant::now();
        match live.search_cancellable(&query, opts, sort, Some(&cancel)) {
            Ok(handle) => {
                let hits = live.count(handle);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_hits = hits;
                self.last_latency_ms = ms;
                self.last_error = None;

                self.table_state.update(cx, |table, cx| {
                    table
                        .delegate_mut()
                        .set_results(Arc::clone(&live), handle, hits, sort);
                    table.refresh(cx);
                });

                // Default selection to row 0 if results exist
                if hits > 0 {
                    self.selected_row = Some(0);
                    self.selected_path = self
                        .table_state
                        .update(cx, |t, _| t.delegate_mut().full_path_at(0));
                } else {
                    self.selected_row = None;
                    self.selected_path = None;
                }
                self.refresh_preview(cx);
            }
            Err(e) => {
                if e.message != "search cancelled" {
                    self.last_error = Some(e.message);
                }
            }
        }
        cx.notify();
    }

    fn current_selected_path(&mut self, cx: &mut Context<Self>) -> Option<String> {
        let ix = self.selected_row.or(if self.last_hits > 0 { Some(0) } else { None })?;
        self.table_state
            .update(cx, |t, _| t.delegate_mut().full_path_at(ix))
    }

    fn open_selected(&mut self, cx: &mut Context<Self>) {
        self.record_current_query(true);
        if let Some(p) = self.current_selected_path(cx) {
            spawn_open(&p);
        }
    }

    fn reveal_selected(&mut self, cx: &mut Context<Self>) {
        self.record_current_query(true);
        if let Some(p) = self.current_selected_path(cx) {
            let _ = Command::new("open").arg("-R").arg(&p).spawn();
        }
    }

    fn copy_selected_path(&mut self, cx: &mut Context<Self>) {
        self.record_current_query(true);
        if let Some(p) = self.current_selected_path(cx) {
            cx.write_to_clipboard(ClipboardItem::new_string(p));
        }
    }

    fn quick_look_selected(&mut self, cx: &mut Context<Self>) {
        self.record_current_query(true);
        if let Some(p) = self.current_selected_path(cx) {
            let _ = Command::new("qlmanage").arg("-p").arg(&p).spawn();
        }
    }

    fn trigger_reindex(&self) {
        let backend = Arc::clone(&self.backend);
        std::thread::spawn(move || {
            run_full_reindex(&backend);
        });
    }

    fn render_preview_pane(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let bg = theme.background;
        let card_bg = theme.secondary;
        let border = theme.border;
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let primary = theme.primary;
        let is_dark = theme.mode.is_dark();

        let Some(ref data) = self.preview_data else {
            let msg = if self.preview_loading_path.is_some() {
                "Loading preview…"
            } else {
                "Select a file or folder to preview."
            };
            return v_flex()
                .size_full()
                .bg(bg)
                .border_l_1()
                .border_color(border)
                .items_center()
                .justify_center()
                .p_4()
                .child(div().text_sm().text_color(muted).child(msg))
                .into_any_element();
        };

        let is_stale_loading = self.preview_loading_path.is_some();
        let header_icon = if data.is_dir {
            IconName::Folder
        } else {
            IconName::File
        };

        // Main preview body (image / code / folder / dataless / binary)
        let body: AnyElement = match &data.content {
            PreviewContent::Image {
                path,
                dimensions,
                is_quicklook_thumb,
            } => {
                let caption = match (dimensions, *is_quicklook_thumb) {
                    (Some((w, h)), false) => format!("{w} × {h} px"),
                    (Some((w, h)), true) => format!("Quick Look preview · {w} × {h} px"),
                    (None, true) => "Quick Look preview".to_string(),
                    (None, false) => "Image preview".to_string(),
                };
                v_flex()
                    .w_full()
                    .gap_2()
                    .child(
                        div()
                            .w_full()
                            .h(px(300.))
                            .p_2()
                            .rounded_md()
                            .bg(card_bg)
                            .border_1()
                            .border_color(border)
                            .flex()
                            .items_center()
                            .justify_center()
                            .overflow_hidden()
                            .child(
                                img(path.clone())
                                    .max_w_full()
                                    .max_h(px(284.))
                                    .object_fit(ObjectFit::Contain),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(muted)
                            .text_center()
                            .child(caption),
                    )
                    .into_any_element()
            }
            PreviewContent::Text {
                lines,
                lang,
                truncated,
            } => {
                let mut code_box = v_flex()
                    .w_full()
                    .p_2()
                    .rounded_md()
                    .bg(card_bg)
                    .border_1()
                    .border_color(border)
                    .font_family("Menlo")
                    .text_xs();

                if lines.is_empty() {
                    code_box = code_box.child(
                        div()
                            .py_3()
                            .text_color(muted)
                            .child("(empty file)"),
                    );
                } else {
                    for (idx, line) in lines.iter().enumerate() {
                        let styled = build_syntax_highlighted_line(line, *lang, is_dark);
                        code_box = code_box.child(
                            h_flex()
                                .w_full()
                                .gap_2()
                                .items_start()
                                .child(
                                    div()
                                        .w(px(28.))
                                        .flex_shrink_0()
                                        .text_right()
                                        .text_color(muted.opacity(0.65))
                                        .child(format!("{}", idx + 1)),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .text_color(fg)
                                        .child(styled),
                                ),
                        );
                    }
                }

                let mut wrapper = v_flex().w_full().gap_1p5();
                wrapper = wrapper.child(
                    h_flex()
                        .w_full()
                        .items_center()
                        .justify_between()
                        .text_xs()
                        .text_color(muted)
                        .child(format!("{} · {} lines", lang.label(), lines.len()))
                        .when(*truncated, |el| el.child("Truncated at 64 KB / 240 lines")),
                );
                wrapper.child(code_box).into_any_element()
            }
            PreviewContent::Directory {
                total_items,
                capped,
                entries,
            } => {
                let count_label = if *capped {
                    format!("{total_items}+ items (showing first {})", entries.len())
                } else if entries.len() < *total_items {
                    format!("{total_items} items (showing first {})", entries.len())
                } else {
                    format!("{total_items} items")
                };
                let mut list = v_flex()
                    .w_full()
                    .rounded_md()
                    .bg(card_bg)
                    .border_1()
                    .border_color(border)
                    .py_1();
                if entries.is_empty() {
                    list = list.child(
                        div()
                            .px_3()
                            .py_3()
                            .text_xs()
                            .text_color(muted)
                            .child("Empty folder"),
                    );
                } else {
                    for child in entries {
                        let icon = if child.is_dir {
                            IconName::Folder
                        } else {
                            IconName::File
                        };
                        let sz = if child.is_dir {
                            "—".to_string()
                        } else {
                            format_size(child.size)
                        };
                        list = list.child(
                            h_flex()
                                .w_full()
                                .px_2p5()
                                .py_1()
                                .gap_2()
                                .items_center()
                                .child(
                                    Icon::new(icon)
                                        .xsmall()
                                        .text_color(if child.is_dir { primary } else { muted }),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .overflow_hidden()
                                        .text_ellipsis()
                                        .whitespace_nowrap()
                                        .text_xs()
                                        .text_color(fg)
                                        .child(child.name.clone()),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(muted)
                                        .flex_shrink_0()
                                        .child(sz),
                                ),
                        );
                    }
                }
                v_flex()
                    .w_full()
                    .gap_1p5()
                    .child(div().text_xs().text_color(muted).child(count_label))
                    .child(list)
                    .into_any_element()
            }
            PreviewContent::Dataless => v_flex()
                .w_full()
                .p_4()
                .gap_1()
                .rounded_md()
                .bg(card_bg)
                .border_1()
                .border_color(border)
                .items_center()
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(fg)
                        .child("iCloud Placeholder (Not Downloaded)"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(muted)
                        .text_center()
                        .child("Skipped reading content to avoid triggering an automatic iCloud download."),
                )
                .into_any_element(),
            PreviewContent::Binary { kind } => v_flex()
                .w_full()
                .p_4()
                .gap_1()
                .rounded_md()
                .bg(card_bg)
                .border_1()
                .border_color(border)
                .items_center()
                .child(Icon::new(IconName::File).text_color(muted))
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(fg)
                        .child(kind.clone()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(muted)
                        .child("Press ⌘Y for macOS Quick Look or ⏎ to open"),
                )
                .into_any_element(),
            PreviewContent::Error(err) => div()
                .w_full()
                .p_3()
                .rounded_md()
                .bg(card_bg)
                .border_1()
                .border_color(border)
                .text_xs()
                .text_color(muted)
                .child(err.clone())
                .into_any_element(),
        };

        let size_display = if data.is_dir {
            "—".to_string()
        } else {
            format!("{} ({} B)", format_size(data.size), format_number(data.size as usize))
        };

        let meta_row = |label: &'static str, value: String| {
            h_flex()
                .w_full()
                .gap_2()
                .items_start()
                .text_xs()
                .child(
                    div()
                        .w(px(76.))
                        .flex_shrink_0()
                        .text_color(muted)
                        .child(label),
                )
                .child(
                    div()
                        .flex_1()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .text_color(fg)
                        .child(value),
                )
        };

        v_flex()
            .id("preview-pane")
            .size_full()
            .bg(bg)
            .border_l_1()
            .border_color(border)
            // Preview Header
            .child(
                h_flex()
                    .w_full()
                    .px_3()
                    .py_2()
                    .gap_2()
                    .items_center()
                    .bg(card_bg)
                    .border_b_1()
                    .border_color(border)
                    .child(
                        Icon::new(header_icon)
                            .small()
                            .text_color(if data.is_dir { primary } else { muted }),
                    )
                    .child(
                        div()
                            .flex_1()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(fg)
                            .child(data.filename.clone()),
                    )
                    .child(
                        div()
                            .px_1p5()
                            .py_0p5()
                            .rounded_sm()
                            .bg(bg)
                            .border_1()
                            .border_color(border)
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(muted)
                            .child(if is_stale_loading {
                                "…".to_string()
                            } else {
                                data.badge.clone()
                            }),
                    )
                    .child(
                        Button::new("btn-close-preview")
                            .xsmall()
                            .ghost()
                            .icon(IconName::Close)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.preview_open = false;
                                cx.notify();
                            })),
                    ),
            )
            // Scrollable Preview Body + Metadata
            .child(
                div()
                    .id("preview-scroll")
                    .flex_1()
                    .w_full()
                    .overflow_y_scrollbar()
                    .child(
                        v_flex()
                            .w_full()
                            .p_3()
                            .gap_3()
                            .child(body)
                            .child(
                                v_flex()
                                    .w_full()
                                    .pt_2()
                                    .gap_1p5()
                                    .border_t_1()
                                    .border_color(border)
                                    .child(meta_row("Size", size_display))
                                    .child(meta_row("Modified", format_timestamp(data.mtime)))
                                    .child(meta_row("Created", format_timestamp(data.ctime)))
                                    .child(meta_row("Permissions", data.mode_str.clone()))
                                    .child(meta_row("Location", data.dir_path.clone()))
                                    .when(data.symlink_target.is_some(), |el| {
                                        el.child(meta_row(
                                            "Target",
                                            data.symlink_target.clone().unwrap_or_default(),
                                        ))
                                    }),
                            ),
                    ),
            )
            // Quick Action Footer
            .child(
                h_flex()
                    .w_full()
                    .px_3()
                    .py_2()
                    .gap_1p5()
                    .items_center()
                    .bg(card_bg)
                    .border_t_1()
                    .border_color(border)
                    .child(
                        Button::new("prev-open")
                            .xsmall()
                            .primary()
                            .label("Open")
                            .on_click(cx.listener(|this, _, _, cx| this.open_selected(cx))),
                    )
                    .child(
                        Button::new("prev-finder")
                            .xsmall()
                            .outline()
                            .label("Finder")
                            .on_click(cx.listener(|this, _, _, cx| this.reveal_selected(cx))),
                    )
                    .child(
                        Button::new("prev-ql")
                            .xsmall()
                            .outline()
                            .label("Quick Look")
                            .on_click(cx.listener(|this, _, _, cx| this.quick_look_selected(cx))),
                    )
                    .child(
                        Button::new("prev-copy")
                            .xsmall()
                            .ghost()
                            .label("Copy Path")
                            .on_click(cx.listener(|this, _, _, cx| this.copy_selected_path(cx))),
                    ),
            )
            .into_any_element()
    }
}

fn build_syntax_highlighted_line(line: &str, lang: CodeLang, is_dark: bool) -> StyledText {
    let tokens = tokenize_code_line(line, lang);
    if tokens.is_empty() {
        return StyledText::new(line.to_string());
    }
    let ranges: Vec<(std::ops::Range<usize>, HighlightStyle)> = tokens
        .into_iter()
        .map(|(range, kind)| {
            let color = match (kind, is_dark) {
                (TokenKind::Keyword, true) => hsla(0.83, 0.72, 0.74, 1.0),
                (TokenKind::Keyword, false) => hsla(0.83, 0.72, 0.40, 1.0),
                (TokenKind::String, true) => hsla(0.32, 0.60, 0.68, 1.0),
                (TokenKind::String, false) => hsla(0.35, 0.65, 0.32, 1.0),
                (TokenKind::Comment, true) => hsla(0.0, 0.0, 0.55, 1.0),
                (TokenKind::Comment, false) => hsla(0.0, 0.0, 0.46, 1.0),
                (TokenKind::Number, true) => hsla(0.09, 0.80, 0.70, 1.0),
                (TokenKind::Number, false) => hsla(0.08, 0.80, 0.40, 1.0),
                (TokenKind::Key, true) => hsla(0.56, 0.78, 0.72, 1.0),
                (TokenKind::Key, false) => hsla(0.58, 0.75, 0.36, 1.0),
                (TokenKind::Attr, true) => hsla(0.14, 0.75, 0.68, 1.0),
                (TokenKind::Attr, false) => hsla(0.10, 0.75, 0.38, 1.0),
            };
            let style = HighlightStyle {
                color: Some(color),
                font_weight: if matches!(kind, TokenKind::Keyword) {
                    Some(FontWeight::MEDIUM)
                } else {
                    None
                },
                ..Default::default()
            };
            (range, style)
        })
        .collect();
    StyledText::new(line.to_string()).with_highlights(ranges)
}

impl Focusable for GlintApp {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for GlintApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let bg = theme.background;
        let bar_bg = theme.secondary;
        let popover_bg = theme.popover;
        let accent_bg = theme.accent;
        let border = theme.border;
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let primary = theme.primary;
        let is_dark = theme.mode.is_dark();
        let history_items = if self.history_open {
            self.visible_history()
        } else {
            Vec::new()
        };
        let history_selected = self.history_selected;
        let history_count = self.history.len();
        let is_filtered_history = !self.last_query.trim().is_empty();

        let (dot_color, status_text) = match &self.status_snapshot {
            EngineStatus::Loading(msg) => (gpui::yellow(), msg.clone()),
            EngineStatus::Live { total_indexed } => (
                gpui::green(),
                format!("Live · {} indexed", format_number(*total_indexed)),
            ),
            EngineStatus::Error(err) => (gpui::red(), format!("Error: {err}")),
        };

        let hits_label = if let Some(ref err) = self.last_error {
            let one_line = err.split_whitespace().collect::<Vec<_>>().join(" ");
            format!("Query error: {one_line}")
        } else {
            format!(
                "{} results · {:.2} ms",
                format_number(self.last_hits),
                self.last_latency_ms
            )
        };

        let selected_preview = self.selected_path.clone().unwrap_or_else(|| {
            format!(
                "{} Summon · ⌘⇧H History · ⏎ Open · ⌘R Finder · ⌘⇧C Copy Path · ⌘Y Quick Look",
                macos::hotkey_display_label()
            )
        });

        v_flex()
            .key_context("GlintApp")
            .track_focus(&self.focus_handle)
            .relative()
            .size_full()
            .bg(bg)
            .text_color(fg)
            .on_action(cx.listener(|_, _: &Quit, _, cx| {
                cx.quit();
            }))
            .on_action(cx.listener(|this, _: &FocusSearch, window, cx| {
                this.input_state.update(cx, |s, cx| s.focus(window, cx));
            }))
            .on_action(cx.listener(|this, _: &ToggleFocus, window, cx| {
                this.history_open = false;
                let input_focused = this.input_state.read(cx).focus_handle(cx).is_focused(window);
                if input_focused {
                    this.table_state.update(cx, |t, cx| {
                        t.focus_handle(cx).focus(window, cx);
                    });
                } else {
                    this.input_state.update(cx, |s, cx| s.focus(window, cx));
                }
            }))
            .on_action(cx.listener(|this, _: &ToggleHistory, window, cx| {
                this.history_open = !this.history_open;
                this.history_selected = 0;
                this.input_state.update(cx, |s, cx| s.focus(window, cx));
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &TogglePreview, _, cx| {
                this.toggle_preview(cx);
            }))
            .on_action(cx.listener(|this, _: &HistoryPrev, window, cx| {
                this.step_history(-1, window, cx);
            }))
            .on_action(cx.listener(|this, _: &HistoryNext, window, cx| {
                this.step_history(1, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenSelected, _, cx| {
                this.open_selected(cx);
            }))
            .on_action(cx.listener(|this, _: &RevealInFinder, _, cx| {
                this.reveal_selected(cx);
            }))
            .on_action(cx.listener(|this, _: &CopySelectedPath, _, cx| {
                this.copy_selected_path(cx);
            }))
            .on_action(cx.listener(|this, _: &QuickLookSelected, _, cx| {
                this.quick_look_selected(cx);
            }))
            .on_action(cx.listener(|this, _: &ClearOrEscape, window, cx| {
                if this.history_open {
                    this.history_open = false;
                    this.input_state.update(cx, |s, cx| s.focus(window, cx));
                    cx.notify();
                } else if !this.last_query.is_empty() {
                    this.last_query.clear();
                    this.last_input_change = None;
                    this.input_state
                        .update(cx, |s, cx| s.set_value("", window, cx));
                    this.run_search(cx);
                    this.input_state.update(cx, |s, cx| s.focus(window, cx));
                } else {
                    macos::hide_to_menubar();
                }
            }))
            // --- Top Search & Filter Toolbar ---
            .child(
                h_flex()
                    .w_full()
                    .px_3()
                    .py_2p5()
                    .gap_2()
                    .items_center()
                    .bg(bar_bg)
                    .border_b_1()
                    .border_color(border)
                    // Brand badge
                    .child(
                        h_flex()
                            .items_center()
                            .gap_1p5()
                            .pr_1()
                            .child(Icon::new(IconName::Search).small().text_color(primary))
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(fg)
                                    .child("Glint"),
                            ),
                    )
                    // Instant Search Input
                    .child(
                        div()
                            .flex_1()
                            .child(Input::new(&self.input_state).cleanable(true).small()),
                    )
                    // Search History button (⌘⇧H / ⌥↓)
                    .child({
                        let btn = Button::new("btn-history")
                            .small()
                            .icon(IconName::Undo2)
                            .label("History")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.history_open = !this.history_open;
                                this.history_selected = 0;
                                this.input_state.update(cx, |s, cx| s.focus(window, cx));
                                cx.notify();
                            }));
                        if self.history_open {
                            btn.primary()
                        } else {
                            btn.outline()
                        }
                    })
                    // Match Path toggle (ON by default!)
                    .child({
                        let btn = Button::new("toggle-path")
                            .small()
                            .label("Path")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.match_path = !this.match_path;
                                this.run_search(cx);
                            }));
                        if self.match_path {
                            btn.primary()
                        } else {
                            btn.outline()
                        }
                    })
                    // Case Sensitive toggle
                    .child({
                        let btn = Button::new("toggle-case")
                            .small()
                            .label("Aa")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.case_sensitive = !this.case_sensitive;
                                this.run_search(cx);
                            }));
                        if self.case_sensitive {
                            btn.primary()
                        } else {
                            btn.outline()
                        }
                    })
                    // Scope cycle pill (All / Files / Folders)
                    .child({
                        let btn = Button::new("toggle-scope")
                            .small()
                            .label(self.scope.label())
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.scope = this.scope.next();
                                this.run_search(cx);
                            }));
                        if self.scope != ScopeFilter::All {
                            btn.primary()
                        } else {
                            btn.outline()
                        }
                    })
                    // Preview Pane toggle (⌘P / ⌥P)
                    .child({
                        let btn = Button::new("btn-preview")
                            .small()
                            .icon(if self.preview_open {
                                IconName::PanelRightOpen
                            } else {
                                IconName::PanelRight
                            })
                            .label("Preview")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_preview(cx);
                            }));
                        if self.preview_open {
                            btn.primary()
                        } else {
                            btn.outline()
                        }
                    })
                    // Re-index button
                    .child(
                        Button::new("btn-reindex")
                            .small()
                            .ghost()
                            .label("Reindex")
                            .on_click(cx.listener(|this, _, _, _| {
                                this.trigger_reindex();
                            })),
                    )
                    // Dark / Light mode toggle
                    .child(
                        Button::new("btn-theme")
                            .small()
                            .ghost()
                            .icon(if is_dark { IconName::Sun } else { IconName::Moon })
                            .on_click(move |_, window, cx| {
                                let next = if is_dark {
                                    ThemeMode::Light
                                } else {
                                    ThemeMode::Dark
                                };
                                Theme::change(next, Some(window), cx);
                            }),
                    ),
            )
            // --- Virtualized 120 FPS Results Table + Optional Resizable Preview Pane + Floating Search History ---
            .child(
                div()
                    .relative()
                    .flex_1()
                    .w_full()
                    .overflow_hidden()
                    .child(if self.preview_open {
                        let preview_el = self.render_preview_pane(cx);
                        h_resizable("main-split")
                            .child(
                                resizable_panel().child(
                                    div().size_full().overflow_hidden().child(
                                        DataTable::new(&self.table_state)
                                            .stripe(true)
                                            .bordered(true)
                                            .small(),
                                    ),
                                ),
                            )
                            .child(
                                resizable_panel()
                                    .size(px(390.))
                                    .size_range(px(270.)..px(700.))
                                    .child(preview_el),
                            )
                            .into_any_element()
                    } else {
                        div()
                            .size_full()
                            .overflow_hidden()
                            .child(
                                DataTable::new(&self.table_state)
                                    .stripe(true)
                                    .bordered(true)
                                    .small(),
                            )
                            .into_any_element()
                    })
                    .when(self.history_open, |parent| {
                        let header_title = if is_filtered_history {
                            format!("Matching History ({})", history_items.len())
                        } else {
                            format!("Recent Searches ({history_count})")
                        };
                        let mut list = v_flex().w_full().py_1();
                        if history_items.is_empty() {
                            list = list.child(
                                div()
                                    .px_3()
                                    .py_4()
                                    .text_sm()
                                    .text_color(muted)
                                    .child(if history_count == 0 {
                                        "No search history yet. Searches are saved when you press Enter or pause typing."
                                    } else {
                                        "No saved searches match your current query."
                                    }),
                            );
                        } else {
                            for (row_idx, (orig_idx, entry)) in history_items.into_iter().enumerate()
                            {
                                let is_sel = row_idx == history_selected;
                                let entry_for_click = entry.clone();
                                let rel_time = format_relative_time(entry.last_used_unix);
                                let mut badges = h_flex().items_center().gap_1().flex_shrink_0();
                                if !entry.match_path {
                                    badges = badges.child(
                                        div()
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(bar_bg)
                                            .border_1()
                                            .border_color(border)
                                            .text_xs()
                                            .text_color(muted)
                                            .child("Name"),
                                    );
                                }
                                if entry.case_sensitive {
                                    badges = badges.child(
                                        div()
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(bar_bg)
                                            .border_1()
                                            .border_color(border)
                                            .text_xs()
                                            .text_color(muted)
                                            .child("Aa"),
                                    );
                                }
                                if entry.scope != "all" {
                                    badges = badges.child(
                                        div()
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded_sm()
                                            .bg(bar_bg)
                                            .border_1()
                                            .border_color(border)
                                            .text_xs()
                                            .text_color(muted)
                                            .child(ScopeFilter::from_key(&entry.scope).label()),
                                    );
                                }
                                if entry.use_count > 1 {
                                    badges = badges.child(
                                        div()
                                            .text_xs()
                                            .text_color(muted)
                                            .child(format!("×{}", entry.use_count)),
                                    );
                                }

                                list = list.child(
                                    h_flex()
                                        .id(("history-row", row_idx))
                                        .w_full()
                                        .px_3()
                                        .py_1p5()
                                        .gap_2()
                                        .items_center()
                                        .cursor_pointer()
                                        .bg(if is_sel { accent_bg } else { popover_bg })
                                        .hover(|s| s.bg(accent_bg))
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.apply_history_entry(&entry_for_click, window, cx);
                                        }))
                                        .child(
                                            Icon::new(IconName::Search)
                                                .xsmall()
                                                .text_color(if is_sel { primary } else { muted }),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .overflow_hidden()
                                                .text_ellipsis()
                                                .whitespace_nowrap()
                                                .text_sm()
                                                .font_weight(if is_sel {
                                                    FontWeight::MEDIUM
                                                } else {
                                                    FontWeight::NORMAL
                                                })
                                                .text_color(fg)
                                                .child(entry.query.clone()),
                                        )
                                        .child(badges)
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(muted)
                                                .flex_shrink_0()
                                                .child(rel_time),
                                        )
                                        .child(
                                            Button::new(("history-del", row_idx))
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::Close)
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.history.remove_at(orig_idx);
                                                    let new_len = this.visible_history().len();
                                                    if this.history_selected >= new_len {
                                                        this.history_selected =
                                                            new_len.saturating_sub(1);
                                                    }
                                                    cx.notify();
                                                })),
                                        ),
                                );
                            }
                        }

                        parent.child(
                            div()
                                .id("history-popover")
                                .absolute()
                                .top(px(6.))
                                .left(px(74.))
                                .w(px(680.))
                                .bg(popover_bg)
                                .border_1()
                                .border_color(border)
                                .rounded_lg()
                                .shadow_lg()
                                .overflow_hidden()
                                .child(
                                    h_flex()
                                        .w_full()
                                        .px_3()
                                        .py_2()
                                        .items_center()
                                        .justify_between()
                                        .bg(bar_bg)
                                        .border_b_1()
                                        .border_color(border)
                                        .child(
                                            h_flex()
                                                .items_center()
                                                .gap_2()
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(fg)
                                                        .child(header_title),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(muted)
                                                        .child("⌥↑↓ navigate · ⏎ apply · Esc close"),
                                                ),
                                        )
                                        .when(history_count > 0, |hdr| {
                                            hdr.child(
                                                Button::new("btn-clear-history")
                                                    .xsmall()
                                                    .ghost()
                                                    .label("Clear All")
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.history.clear();
                                                        this.history_selected = 0;
                                                        cx.notify();
                                                    })),
                                            )
                                        }),
                                )
                                .child(list),
                        )
                    }),
            )
            // --- Compact Bottom Status Bar ---
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_3()
                    .gap_3()
                    .items_center()
                    .justify_between()
                    .bg(bar_bg)
                    .border_t_1()
                    .border_color(border)
                    .text_xs()
                    .text_color(muted)
                    .child(
                        h_flex()
                            .items_center()
                            .gap_2()
                            .flex_shrink_0()
                            .child(div().size(px(7.)).rounded_full().bg(dot_color))
                            .child(status_text)
                            .child("·")
                            .child(
                                div()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(fg)
                                    .child(hits_label),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .text_right()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .child(selected_preview),
                    ),
            )
    }
}

// --- Background Indexer, FSEvents Watcher & Compaction Driver ---

fn default_index_path() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache/glint/index.glt")
}

fn spawn_backend_driver(backend: Arc<Mutex<SharedBackend>>) {
    std::thread::spawn(move || {
        let db_path = default_index_path();
        let root = Path::new("/");
        let current_uuid = volume_uuid_for_path(root).unwrap_or([0u8; 16]);

        // 1. Try instant mmap load (~2 ms!) if existing snapshot matches this volume's UUID
        let loaded_live = if db_path.exists() {
            match Snapshot::open_mmap(&db_path) {
                Ok(snap) if snap.header.volume_uuid == current_uuid => {
                    let snap = Arc::new(snap);
                    let total = snap.num_entries();
                    let start_ev = snap.header.fsevent_id;
                    let live = Arc::new(LiveIndex::new(snap));
                    {
                        let mut g = backend.lock().unwrap();
                        g.live = Some(Arc::clone(&live));
                        g.status = EngineStatus::Live {
                            total_indexed: total,
                        };
                        g.needs_ui_refresh = true;
                    }
                    Some((live, Some(start_ev)))
                }
                _ => None,
            }
        } else {
            None
        };

        let (live, watcher) = match loaded_live {
            Some((live, since_ev)) => {
                let watcher = FsEventWatcher::start(root, since_ev, 0.2, true).ok();
                (live, watcher)
            }
            None => {
                // First run or volume UUID mismatch: start FSEvents BEFORE walking so zero events are missed!
                let start_ev = current_event_id();
                let watcher = FsEventWatcher::start(root, Some(start_ev), 0.2, true).ok();
                {
                    let mut g = backend.lock().unwrap();
                    g.status = EngineStatus::Loading("Indexing macOS filesystem…".to_string());
                }
                match walk::scan_root(b"/", 8) {
                    Ok(w) => {
                        let meta = SnapshotBuildMeta {
                            fsevent_id: start_ev,
                            generation: 1,
                            volume_uuid: current_uuid,
                        };
                        if let Err(e) = write_walk_to_snapshot_atomic(&db_path, &w, meta) {
                            let mut g = backend.lock().unwrap();
                            g.status = EngineStatus::Error(format!("save index: {e}"));
                            return;
                        }
                        match Snapshot::open_mmap(&db_path) {
                            Ok(snap) => {
                                let snap = Arc::new(snap);
                                let total = snap.num_entries();
                                let live = Arc::new(LiveIndex::new(snap));
                                {
                                    let mut g = backend.lock().unwrap();
                                    g.live = Some(Arc::clone(&live));
                                    g.status = EngineStatus::Live {
                                        total_indexed: total,
                                    };
                                    g.needs_ui_refresh = true;
                                }
                                (live, watcher)
                            }
                            Err(e) => {
                                let mut g = backend.lock().unwrap();
                                g.status = EngineStatus::Error(format!("open index: {e}"));
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        let mut g = backend.lock().unwrap();
                        g.status = EngineStatus::Error(format!("scan /: {e}"));
                        return;
                    }
                }
            }
        };

        // 2. Live FSEvents consumer loop + background compaction
        if let Some(watcher) = watcher {
            let rx = watcher.receiver();
            while let Ok(batch) = rx.recv() {
                if let Ok(rep) = live.apply_fsevent_batch(&batch) {
                    if rep.added > 0 || rep.removed > 0 || rep.modified > 0 {
                        let v = live.view();
                        let approx_total = v
                            .base
                            .num_entries()
                            .saturating_sub(v.overlay.tombstoned_count)
                            + v.overlay.alive_delta_count;
                        let mut g = backend.lock().unwrap();
                        g.status = EngineStatus::Live {
                            total_indexed: approx_total,
                        };
                        g.needs_ui_refresh = true;
                    }
                    if live.needs_compaction() {
                        if let Ok(new_snap) = live.compact_to_disk(&db_path) {
                            let mut g = backend.lock().unwrap();
                            g.status = EngineStatus::Live {
                                total_indexed: new_snap.num_entries(),
                            };
                            g.needs_ui_refresh = true;
                        }
                    }
                }
            }
        }
    });
}

fn run_full_reindex(backend: &Arc<Mutex<SharedBackend>>) {
    let flag = Arc::clone(&backend.lock().unwrap().reindexing);
    if flag.swap(true, Ordering::AcqRel) {
        return; // Reindex already in progress
    }
    struct ResetFlag(Arc<AtomicBool>);
    impl Drop for ResetFlag {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }
    let _guard = ResetFlag(flag);

    let db_path = default_index_path();
    let root = Path::new("/");
    let start_ev = current_event_id();
    let uuid = volume_uuid_for_path(root).unwrap_or([0u8; 16]);
    {
        let mut g = backend.lock().unwrap();
        g.status = EngineStatus::Loading("Re-indexing macOS filesystem…".to_string());
    }
    if let Ok(w) = walk::scan_root(b"/", 8) {
        let meta = SnapshotBuildMeta {
            fsevent_id: start_ev,
            generation: 1,
            volume_uuid: uuid,
        };
        if write_walk_to_snapshot_atomic(&db_path, &w, meta).is_ok() {
            if let Ok(snap) = Snapshot::open_mmap(&db_path) {
                let snap = Arc::new(snap);
                let total = snap.num_entries();
                let mut g = backend.lock().unwrap();
                if let Some(live) = &g.live {
                    let _ = live.swap_base_and_replay(Arc::clone(&snap), &[]);
                    g.status = EngineStatus::Live {
                        total_indexed: total,
                    };
                } else {
                    let live = Arc::new(LiveIndex::new(snap));
                    g.status = EngineStatus::Live {
                        total_indexed: total,
                    };
                    g.live = Some(live);
                }
                g.needs_ui_refresh = true;
            }
        }
    }
}

// --- Formatting & Highlight Helpers ---

fn build_highlighted_text(
    text: &str,
    spans: &[HighlightSpan],
    accent: Hsla,
    hl_bg: Hsla,
) -> StyledText {
    if spans.is_empty() || text.is_empty() {
        return StyledText::new(text.to_string());
    }
    let style = HighlightStyle {
        color: Some(accent),
        background_color: Some(hl_bg),
        font_weight: Some(FontWeight::SEMIBOLD),
        ..Default::default()
    };
    let mut raw: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for sp in spans {
        let s = utf16_to_utf8_byte_offset(text, sp.start_utf16 as usize);
        let e = utf16_to_utf8_byte_offset(text, sp.end_utf16 as usize);
        if s < e && e <= text.len() {
            raw.push((s, e));
        }
    }
    if raw.is_empty() {
        return StyledText::new(text.to_string());
    }
    raw.sort_unstable();
    let mut merged: Vec<(std::ops::Range<usize>, HighlightStyle)> = Vec::with_capacity(raw.len());
    for (s, e) in raw {
        if let Some((last_r, _)) = merged.last_mut() {
            if s <= last_r.end {
                last_r.end = last_r.end.max(e);
                continue;
            }
        }
        merged.push((s..e, style));
    }
    StyledText::new(text.to_string()).with_highlights(merged)
}

fn utf16_to_utf8_byte_offset(s: &str, target_utf16: usize) -> usize {
    let mut u16_pos = 0usize;
    for (byte_idx, ch) in s.char_indices() {
        if u16_pos >= target_utf16 {
            return byte_idx;
        }
        u16_pos += ch.len_utf16();
    }
    s.len()
}

fn join_display_path(dir: &str, name: &str) -> String {
    if dir == "/" {
        format!("/{name}")
    } else {
        format!("{dir}/{name}")
    }
}

fn spawn_open(path: &str) {
    let _ = Command::new("open").arg(path).spawn();
}

fn format_size(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MB {
        format!("{:.1} KB", b / KB)
    } else if b < GB {
        format!("{:.1} MB", b / MB)
    } else {
        format!("{:.2} GB", b / GB)
    }
}

fn format_timestamp(unix_secs: i64) -> String {
    if unix_secs <= 0 {
        return "—".to_string();
    }
    unsafe {
        let t = unix_secs as libc::time_t;
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return "—".to_string();
        }
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min
        )
    }
}

fn format_number(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn main() {
    let backend = Arc::new(Mutex::new(SharedBackend {
        live: None,
        status: EngineStatus::Loading("Opening index…".to_string()),
        needs_ui_refresh: false,
        reindexing: Arc::new(AtomicBool::new(false)),
    }));
    spawn_backend_driver(Arc::clone(&backend));

    gpui_kit::application()
        .with_assets(Assets)
        .run(move |cx| {
            gpui_kit::init(cx);
            let mac_events = Arc::new(Mutex::new(macos::init_macos_integration()));
            cx.on_action(|_: &Quit, cx| cx.quit());
            cx.on_window_closed(|cx, _| {
                if macos::is_driver_mode() && cx.windows().is_empty() {
                    cx.quit();
                }
            })
            .detach();

            cx.set_menus(vec![Menu {
                name: "Glint".into(),
                items: vec![
                    MenuItem::action("Search History…", ToggleHistory),
                    MenuItem::action("Toggle Preview Pane", TogglePreview),
                    MenuItem::separator(),
                    MenuItem::action("Quit Glint", Quit),
                ],
                disabled: false,
            }]);

            cx.bind_keys([
                KeyBinding::new("cmd-q", Quit, None),
                KeyBinding::new("cmd-f", FocusSearch, Some("GlintApp")),
                KeyBinding::new("tab", ToggleFocus, Some("GlintApp")),
                KeyBinding::new("cmd-shift-h", ToggleHistory, Some("GlintApp")),
                KeyBinding::new("cmd-p", TogglePreview, Some("GlintApp")),
                KeyBinding::new("alt-p", TogglePreview, Some("GlintApp")),
                KeyBinding::new("alt-up", HistoryPrev, Some("GlintApp")),
                KeyBinding::new("ctrl-p", HistoryPrev, Some("GlintApp")),
                KeyBinding::new("alt-down", HistoryNext, Some("GlintApp")),
                KeyBinding::new("ctrl-n", HistoryNext, Some("GlintApp")),
                KeyBinding::new("cmd-o", OpenSelected, Some("GlintApp")),
                KeyBinding::new("cmd-r", RevealInFinder, Some("GlintApp")),
                KeyBinding::new("cmd-shift-c", CopySelectedPath, Some("GlintApp")),
                KeyBinding::new("cmd-y", QuickLookSelected, Some("GlintApp")),
                KeyBinding::new("escape", ClearOrEscape, Some("GlintApp")),
            ]);

            let window_options = WindowOptions {
                window_bounds: Some(WindowBounds::centered(
                    None,
                    size(px(1160.), px(720.)),
                    cx,
                )),
                titlebar: Some(TitlebarOptions {
                    title: Some("Glint".into()),
                    appears_transparent: false,
                    ..Default::default()
                }),
                ..Default::default()
            };

            let backend_for_win = Arc::clone(&backend);
            let mac_events_for_win = Arc::clone(&mac_events);
            gpui_kit::open_window(window_options, cx, move |window, cx| {
                window.set_window_title("Glint");
                if !macos::is_driver_mode() {
                    // Clicking red close button hides Glint to the menu bar so the live
                    // 13M+ FSEvents index stays hot; use ⌘Q or Menu Bar → Quit to exit.
                    window.on_window_should_close(cx, |_, _| {
                        macos::hide_to_menubar();
                        false
                    });
                }
                cx.new(|cx| {
                    GlintApp::new(
                        Arc::clone(&backend_for_win),
                        Arc::clone(&mac_events_for_win),
                        window,
                        cx,
                    )
                })
            })
            .detach_and_log_err(cx);
            cx.activate(true);
            macos::show_and_focus();
        });
}
