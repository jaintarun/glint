//! Glint — Native Metal-accelerated GPUI desktop file search for macOS.
//!
//! Powered directly by `glint-core`'s `LiveIndex` (zero IPC/JSON/WebKit overhead) and
//! `longbridge/gpui-kit`'s 120 FPS virtualized `DataTable`.

extern crate gpui_kit as gpui;

mod history;
mod macos;
mod preview;
mod settings;
mod theme;

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_channel::{Receiver, Sender};
use glint_core::{
    FsEventWatcher, HighlightSpan, LiveIndex, QueryOptions, ResultRow, SearchHandle, Snapshot,
    SnapshotBuildMeta, SortDir, SortKey, SortSpec, current_event_id, current_process_stats,
    release_unused_memory, volume_uuid_for_path, walk, write_walk_to_snapshot_atomic,
};
use gpui_kit::assets::Assets;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::resizable::{h_resizable, resizable_panel};
use gpui_kit::component::scroll::{ScrollableElement as _, Scrollbar};
use gpui_kit::component::table::{
    Column, ColumnSort, DataTable, TableDelegate, TableEvent, TableState,
};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::component::{
    ActiveTheme as _, Icon, IconName, Sizable as _, Size as ComponentSize, Theme, ThemeMode,
    ThemeStyled as _, h_flex, v_flex,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use crate::history::{HistoryEntry, SearchHistory, format_relative_time};
use crate::macos::MacEvent;
use crate::preview::{
    CodeLang, PreviewContent, PreviewData, TokenKind, load_preview_with_page, tokenize_code_line,
};
use crate::settings::{AppSettings, HotkeySpec, PRESET_HOTKEYS};
use crate::theme::{apply_glint_theme, palette, tabular_nums};

actions!(
    glint,
    [
        Quit,
        HideWindow,
        OpenSettings,
        FocusSearch,
        ToggleFocus,
        ToggleHistory,
        TogglePreview,
        PreviewZoomIn,
        PreviewZoomOut,
        PreviewZoomReset,
        PreviewPrevPage,
        PreviewNextPage,
        HistoryPrev,
        HistoryNext,
        OpenSelected,
        RevealInFinder,
        CopySelectedPath,
        QuickLookSelected,
        ClearOrEscape,
    ]
);

#[derive(Clone, Copy, Debug, PartialEq)]
enum PreviewZoom {
    Fit,
    Scale(f32),
}

impl PreviewZoom {
    fn zoom_in(self) -> Self {
        let cur = match self {
            PreviewZoom::Fit => 1.0,
            PreviewZoom::Scale(s) => s,
        };
        let next = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
            .into_iter()
            .find(|&step| step > cur + 0.01)
            .unwrap_or(3.0);
        PreviewZoom::Scale(next)
    }

    fn zoom_out(self) -> Self {
        let cur = match self {
            PreviewZoom::Fit => 1.0,
            PreviewZoom::Scale(s) => s,
        };
        let next = [3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
            .into_iter()
            .find(|&step| step < cur - 0.01)
            .unwrap_or(0.5);
        PreviewZoom::Scale(next)
    }

    fn label(self) -> String {
        match self {
            PreviewZoom::Fit => "Fit".to_string(),
            PreviewZoom::Scale(s) => format!("{}%", (s * 100.0).round() as i32),
        }
    }
}

const PAGE_WINDOW: usize = 256;
const HISTORY_VISIBLE_LIMIT: usize = 30;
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

#[derive(Clone, Debug, PartialEq, Eq)]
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
    ui_wake_tx: Sender<()>,
}

impl SharedBackend {
    #[inline]
    fn notify_ui(&self) {
        let _ = self.ui_wake_tx.try_send(());
    }
}

fn trace_stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("GLINT_TRACE_STATS").is_ok_and(|v| v == "1"))
}

fn log_trace_stats(tag: &str, live: Option<&LiveIndex>) {
    if !trace_stats_enabled() {
        return;
    }
    if let Some(st) = current_process_stats() {
        let m = live.map(|l| l.metrics());
        eprintln!(
            "[glint-stats:{tag}] footprint={:.1}MB rss={:.1}MB cpu_user={}ms cpu_sys={}ms idle_wkups={} batches={} dirs={} files_stat={} debounced={} denials={} denied_hits={}",
            st.phys_footprint_bytes as f64 / (1024.0 * 1024.0),
            st.resident_bytes as f64 / (1024.0 * 1024.0),
            st.cpu_user_ms,
            st.cpu_sys_ms,
            st.idle_wakeups,
            m.as_ref().map_or(0, |x| x.batches_applied),
            m.as_ref().map_or(0, |x| x.dirs_enumerated),
            m.as_ref().map_or(0, |x| x.files_stat_updated),
            m.as_ref().map_or(0, |x| x.large_dir_debounced),
            m.as_ref().map_or(0, |x| x.permission_denials),
            m.as_ref().map_or(0, |x| x.denied_cache_hits),
        );
    }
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
        let zero_pad = Edges::all(px(0.));
        let columns = vec![
            Column::new("name", "Name")
                .width(px(330.))
                .min_width(px(140.))
                .paddings(zero_pad)
                .sortable(),
            Column::new("path", "Path")
                .width(px(592.))
                .min_width(px(180.))
                .paddings(zero_pad)
                .sort(ColumnSort::Ascending),
            Column::new("size", "Size")
                .width(px(90.))
                .min_width(px(72.))
                .paddings(zero_pad)
                .text_right()
                .sortable(),
            Column::new("mtime", "Date Modified")
                .width(px(148.))
                .min_width(px(124.))
                .paddings(zero_pad)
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

    fn set_column_widths(&mut self, name_w: f32, path_w: f32, size_w: f32, mtime_w: f32) {
        self.columns[0].width = px(name_w);
        self.columns[1].width = px(path_w);
        self.columns[2].width = px(size_w);
        self.columns[3].width = px(mtime_w);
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

    fn clear_row_cache(&mut self) {
        self.cache_offset = 0;
        self.cache_rows.clear();
        self.cache_rows.shrink_to_fit();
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

    /// Locate `target_path` near `approx_ix` in the current result handle (O(1) fast path
    /// when unchanged, bounded `±radius` window scan when rows were inserted/deleted above).
    fn find_row_near(&mut self, approx_ix: usize, target_path: &str, radius: usize) -> Option<usize> {
        if self.total_rows == 0 {
            return None;
        }
        let clamped = approx_ix.min(self.total_rows - 1);
        if self.full_path_at(clamped).as_deref() == Some(target_path) {
            return Some(clamped);
        }
        let start = clamped.saturating_sub(radius);
        let end = (clamped + radius + 1).min(self.total_rows);
        for ix in start..end {
            if ix == clamped {
                continue;
            }
            if self.full_path_at(ix).as_deref() == Some(target_path) {
                return Some(ix);
            }
        }
        None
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

    fn render_th(
        &mut self,
        col_ix: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let active = matches!(
            (col_ix, self.sort.key),
            (0, SortKey::Name) | (1, SortKey::Path) | (2, SortKey::Size) | (3, SortKey::Mtime)
        );
        let is_right = matches!(col_ix, 2 | 3);
        div()
            .w_full()
            .h_full()
            .px(px(10.))
            .flex()
            .items_center()
            .when(is_right, |el| el.justify_end())
            .text_size(px(12.))
            .line_height(px(16.))
            .font_weight(if active {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::MEDIUM
            })
            .text_color(if active {
                theme.foreground
            } else {
                theme.table_head_foreground
            })
            .child(self.columns[col_ix].name.clone())
    }

    fn render_td(
        &mut self,
        row_ix: usize,
        col_ix: usize,
        _: &mut Window,
        cx: &mut Context<TableState<Self>>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let pal = palette(theme.mode.is_dark());
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let grid_border = theme.table_row_border;

        let Some(row) = self.get_row(row_ix).cloned() else {
            return div().into_any_element();
        };

        match col_ix {
            // Column 0: macOS blue folder / muted file icon + Filename (13/18) + amber match highlight
            0 => {
                let icon_el = if row.is_dir {
                    Icon::new(IconName::Folder)
                        .size(px(15.))
                        .text_color(pal.folder_icon)
                } else {
                    Icon::new(IconName::File)
                        .size(px(14.))
                        .text_color(pal.file_icon)
                };
                let name_color = if row.is_hidden { muted } else { fg };
                let name_weight = if row.is_dir {
                    FontWeight::MEDIUM
                } else {
                    FontWeight::NORMAL
                };
                let styled = build_highlighted_text(
                    &row.filename,
                    &row.filename_highlights,
                    pal.match_name_fg,
                    Some(pal.match_name_bg),
                    FontWeight::SEMIBOLD,
                );
                let full_name_tip = row.filename.clone();
                h_flex()
                    .id(("cell-name", row_ix))
                    .w_full()
                    .h_full()
                    .px(px(10.))
                    .border_r_1()
                    .border_color(grid_border)
                    .items_center()
                    .gap(px(7.))
                    .overflow_hidden()
                    .tooltip(move |window, cx| Tooltip::new(full_name_tip.clone()).build(window, cx))
                    .child(icon_el)
                    .child(
                        div()
                            .flex_1()
                            .overflow_hidden()
                            .text_ellipsis_middle()
                            .whitespace_nowrap()
                            .text_size(px(13.))
                            .line_height(px(18.))
                            .font_weight(name_weight)
                            .text_color(name_color)
                            .child(styled),
                    )
                    .into_any_element()
            }
            // Column 1: Directory Path (12/17 NORMAL) with amber foreground match (no background block!)
            1 => {
                let full_dir_tip = row.dir_path.clone();
                let styled = build_highlighted_text(
                    &row.dir_path,
                    &row.dir_path_highlights,
                    pal.match_path_fg,
                    None,
                    FontWeight::MEDIUM,
                );
                div()
                    .id(("cell-path", row_ix))
                    .w_full()
                    .h_full()
                    .px(px(10.))
                    .border_r_1()
                    .border_color(grid_border)
                    .flex()
                    .items_center()
                    .overflow_hidden()
                    .tooltip(move |window, cx| Tooltip::new(full_dir_tip.clone()).build(window, cx))
                    .child(
                        div()
                            .w_full()
                            .overflow_hidden()
                            .text_ellipsis_middle()
                            .whitespace_nowrap()
                            .text_size(px(12.))
                            .line_height(px(17.))
                            .font_weight(FontWeight::NORMAL)
                            .text_color(muted)
                            .child(styled),
                    )
                    .into_any_element()
            }
            // Column 2: Human-readable Size (12/17 NORMAL, tabular numerals)
            2 => {
                let s = if row.is_dir {
                    "—".to_string()
                } else {
                    format_size(row.size)
                };
                div()
                    .w_full()
                    .h_full()
                    .px(px(10.))
                    .border_r_1()
                    .border_color(grid_border)
                    .flex()
                    .items_center()
                    .justify_end()
                    .text_size(px(12.))
                    .line_height(px(17.))
                    .font_weight(FontWeight::NORMAL)
                    .font_features(tabular_nums())
                    .text_color(muted)
                    .child(s)
                    .into_any_element()
            }
            // Column 3: Local Date Modified (12/17 NORMAL, tabular numerals)
            3 => div()
                .w_full()
                .h_full()
                .px(px(10.))
                .flex()
                .items_center()
                .justify_end()
                .text_size(px(12.))
                .line_height(px(17.))
                .font_weight(FontWeight::NORMAL)
                .font_features(tabular_nums())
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
    last_applied_sort: SortSpec,
    last_query: String,
    last_latency_ms: f64,
    last_hits: usize,
    last_error: Option<String>,
    selected_row: Option<usize>,
    selected_path: Option<String>,
    status_snapshot: EngineStatus,
    ui_refresh_pending: bool,
    last_live_refresh: Option<Instant>,
    live_refresh_timer_armed: bool,
    active_cancel: Option<Arc<AtomicBool>>,
    history: SearchHistory,
    history_open: bool,
    history_selected: usize,
    history_scroll: ScrollHandle,
    history_settle_gen: u64,
    last_recorded_sig: Option<(String, bool, bool, ScopeFilter)>,
    preview_open: bool,
    preview_gen: u64,
    preview_loading_path: Option<String>,
    preview_data: Option<PreviewData>,
    preview_zoom: PreviewZoom,
    preview_pdf_page: usize,
    preview_code_font_px: f32,
    preview_code_wrap: bool,
    preview_info_expanded: bool,
    settings: AppSettings,
    settings_open: bool,
    recording_hotkey: bool,
    hotkey_feedback: Option<(bool, String)>,
    suppress_blur_hide: bool,
    suppress_select_close_history: bool,
    last_table_width_px: i32,
    search_bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
    table_bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
    _subscriptions: Vec<Subscription>,
}

impl GlintApp {
    fn new(
        backend: Arc<Mutex<SharedBackend>>,
        backend_wake_rx: Receiver<()>,
        mac_events: Receiver<MacEvent>,
        settings: AppSettings,
        initial_hotkey_err: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let input_state = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Search files and folders…")
        });

        let sort_spec = Arc::new(Mutex::new(SortSpec::default()));
        let sort_shared = Arc::clone(&sort_spec);
        let (sort_tx, sort_rx) = async_channel::bounded::<SortSpec>(4);
        let delegate = GlintTableDelegate::new(move |spec| {
            *sort_shared.lock().unwrap() = spec;
            let _ = sort_tx.try_send(spec);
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

        // Live keystroke search subscription + one-shot debounced history settle timer (0 idle timers!)
        subscriptions.push(cx.subscribe_in(&input_state, window, {
            let input_state = input_state.clone();
            move |this, _, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    let q = input_state.read(cx).value().to_string();
                    this.last_query = q;
                    this.history_settle_gen = this.history_settle_gen.wrapping_add(1);
                    let settle_gen = this.history_settle_gen;
                    this.history_selected = 0;
                    this.run_search(cx);
                    if !this.last_query.trim().is_empty() {
                        cx.spawn(async move |this, cx| {
                            cx.background_executor().timer(HISTORY_SETTLE_DELAY).await;
                            let _ = this.update(cx, |app, _| {
                                if app.history_settle_gen == settle_gen && app.last_hits > 0 {
                                    app.record_current_query(false);
                                }
                            });
                        })
                        .detach();
                    }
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
            move |this, table, ev: &TableEvent, window, cx| match ev {
                TableEvent::SelectRow(ix) => {
                    if !this.suppress_select_close_history
                        && !this.input_state.read(cx).focus_handle(cx).is_focused(window)
                    {
                        this.history_open = false;
                    }
                    this.suppress_select_close_history = false;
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
                        if this.settings.hide_on_open {
                            this.hide_window(cx);
                        }
                    }
                    cx.notify();
                }
                _ => {}
            }
        }));

        // Instant Spotlight/Raycast auto-hide + idle memory trimming on window deactivation
        subscriptions.push(cx.observe_window_activation(window, |this, window, cx| {
            if !window.is_window_active() {
                if this.recording_hotkey {
                    this.cancel_hotkey_recording(cx);
                }
                if !macos::is_driver_mode() && !this.settings_open && !this.suppress_blur_hide {
                    if this.settings.hide_on_blur {
                        this.history_open = false;
                        macos::hide_to_menubar();
                    }
                    if this.settings.hide_on_blur || macos::is_hidden() {
                        this.trim_memory_while_hidden(cx);
                    }
                }
                this.suppress_blur_hide = false;
            } else {
                macos::enforce_accessory_and_launcher_windows();
                if this.ui_refresh_pending {
                    this.ui_refresh_pending = false;
                    this.last_live_refresh = Some(Instant::now());
                    this.run_search_live(cx);
                } else if this.preview_open
                    && this.preview_data.is_none()
                    && this.selected_path.is_some()
                {
                    this.refresh_preview(cx);
                }
            }
        }));

        // Global Shortcut Recorder & Option-key shortcut interceptor
        // (intercepting `⌥P` here prevents macOS IME from typing `π` into the search field!)
        let weak_for_rec = cx.weak_entity();
        subscriptions.push(cx.intercept_keystrokes(move |ev: &KeystrokeEvent, window, cx| {
            let Some(entity) = weak_for_rec.upgrade() else {
                return;
            };
            let (settings_open, is_recording) = {
                let r = entity.read(cx);
                (r.settings_open, r.recording_hotkey && r.settings_open)
            };
            let ks = &ev.keystroke;
            if is_recording {
                cx.stop_propagation();
                let ks = ks.clone();
                entity.update(cx, |this, cx| {
                    this.handle_recorded_keystroke(&ks, window, cx);
                });
                return;
            }
            if !settings_open
                && ks.modifiers.alt
                && !ks.modifiers.platform
                && !ks.modifiers.control
                && !ks.modifiers.shift
                && (ks.key.eq_ignore_ascii_case("p") || ks.key == "π")
            {
                cx.stop_propagation();
                entity.update(cx, |this, cx| {
                    this.toggle_preview(cx);
                });
            }
        }));

        // 1. Event-driven macOS hotkey / menu bar receiver (0 idle wakeups/sec, 0ms latency!)
        cx.spawn_in(window, async move |this, cx| {
            while let Ok(first) = mac_events.recv().await {
                let mut batch = vec![first];
                while let Ok(ev) = mac_events.try_recv() {
                    batch.push(ev);
                }
                let keep_going = this.update_in(cx, |app, window, cx| {
                    app.handle_mac_events(batch, window, cx);
                });
                if keep_going.is_err() {
                    break;
                }
            }
        })
        .detach();

        // 2. Event-driven table column-sort preview sync (0 polling!)
        cx.spawn_in(window, async move |this, cx| {
            while let Ok(spec) = sort_rx.recv().await {
                let mut latest = spec;
                while let Ok(more) = sort_rx.try_recv() {
                    latest = more;
                }
                let keep_going = this.update_in(cx, |app, _, cx| {
                    if latest != app.last_applied_sort {
                        app.last_applied_sort = latest;
                        if let Some(ix) = app.selected_row {
                            let new_path = app
                                .table_state
                                .update(cx, |t, _| t.delegate_mut().full_path_at(ix));
                            if new_path != app.selected_path {
                                app.selected_path = new_path;
                                app.refresh_preview(cx);
                                cx.notify();
                            }
                        }
                    }
                });
                if keep_going.is_err() {
                    break;
                }
            }
        })
        .detach();

        // 3. Event-driven background indexer & live FSEvents wakeup receiver (0 idle wakeups/sec!)
        cx.spawn_in(window, async move |this, cx| {
            while backend_wake_rx.recv().await.is_ok() {
                let keep_going = this.update_in(cx, |app, window, cx| {
                    app.handle_backend_wake(window, cx);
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
            last_applied_sort: SortSpec::default(),
            last_query: String::new(),
            last_latency_ms: 0.0,
            last_hits: 0,
            last_error: None,
            selected_row: None,
            selected_path: None,
            status_snapshot,
            ui_refresh_pending: false,
            last_live_refresh: None,
            live_refresh_timer_armed: false,
            active_cancel: None,
            history: SearchHistory::load_default(),
            history_open: false,
            history_selected: 0,
            history_scroll: ScrollHandle::new(),
            history_settle_gen: 0,
            last_recorded_sig: None,
            preview_open: false,
            preview_gen: 0,
            preview_loading_path: None,
            preview_data: None,
            preview_zoom: PreviewZoom::Fit,
            preview_pdf_page: 1,
            preview_code_font_px: 12.0,
            preview_code_wrap: false,
            preview_info_expanded: false,
            settings,
            settings_open: false,
            recording_hotkey: false,
            hotkey_feedback: initial_hotkey_err.map(|e| (false, e)),
            suppress_blur_hide: false,
            suppress_select_close_history: false,
            last_table_width_px: 0,
            search_bounds: Rc::new(Cell::new(None)),
            table_bounds: Rc::new(Cell::new(None)),
            _subscriptions: subscriptions,
        };
        app.run_search(cx);
        app
    }

    fn handle_mac_events(
        &mut self,
        events: Vec<MacEvent>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        for ev in events {
            match ev {
                MacEvent::FocusSearch => {
                    self.input_state.update(cx, |s, cx| s.focus(window, cx));
                    if self.ui_refresh_pending {
                        self.ui_refresh_pending = false;
                        self.last_live_refresh = Some(Instant::now());
                        self.run_search_live(cx);
                    } else {
                        if self.preview_open
                            && self.preview_data.is_none()
                            && self.selected_path.is_some()
                        {
                            self.refresh_preview(cx);
                        }
                        cx.notify();
                    }
                }
                MacEvent::ShowHistory => {
                    self.history_open = true;
                    self.history_selected = 0;
                    self.input_state.update(cx, |s, cx| s.focus(window, cx));
                    cx.notify();
                }
                MacEvent::TogglePreview => {
                    self.toggle_preview(cx);
                }
                MacEvent::OpenSettings => {
                    self.open_settings_modal(cx);
                }
                MacEvent::Reindex => {
                    self.trigger_reindex();
                }
                MacEvent::Quit => {
                    cx.quit();
                    return;
                }
            }
        }
    }

    fn handle_backend_wake(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (status, should_refresh) = {
            let mut guard = self.backend.lock().unwrap();
            let refresh = guard.needs_ui_refresh;
            guard.needs_ui_refresh = false;
            (guard.status.clone(), refresh)
        };
        let status_changed = status != self.status_snapshot;
        if status_changed {
            self.status_snapshot = status;
        }
        if should_refresh {
            self.ui_refresh_pending = true;
        }

        let is_active = window.is_window_active();
        let initial_populate = self.last_hits == 0 && self.last_query.is_empty();

        if self.ui_refresh_pending && (is_active || initial_populate) {
            let throttle_ok = initial_populate
                || self
                    .last_live_refresh
                    .is_none_or(|t| t.elapsed() >= Duration::from_secs(1));
            if throttle_ok {
                self.ui_refresh_pending = false;
                self.last_live_refresh = Some(Instant::now());
                self.run_search_live(cx);
            } else if !self.live_refresh_timer_armed {
                // Coalesce bursty FSEvents to at most 1 live UI refresh/sec while window is visible;
                // zero timers exist once the burst settles or while hidden!
                self.live_refresh_timer_armed = true;
                let wait = Duration::from_secs(1)
                    .saturating_sub(self.last_live_refresh.unwrap().elapsed());
                cx.spawn_in(window, async move |this, cx| {
                    cx.background_executor().timer(wait).await;
                    let _ = this.update_in(cx, |app, window, cx| {
                        app.live_refresh_timer_armed = false;
                        if app.ui_refresh_pending && window.is_window_active() {
                            app.ui_refresh_pending = false;
                            app.last_live_refresh = Some(Instant::now());
                            app.run_search_live(cx);
                        }
                    });
                })
                .detach();
            }
        } else if status_changed && is_active {
            cx.notify();
        }
    }

    fn hide_window(&mut self, cx: &mut Context<Self>) {
        self.history_open = false;
        macos::hide_to_menubar();
        self.trim_memory_while_hidden(cx);
    }

    /// Free transient UI/preview/search caches and return dirty malloc pages to macOS when hidden.
    /// Zero flicker on re-show: selection, scroll position, and active query stay intact, and
    /// an open preview reloads asynchronously in ~5ms on activation.
    fn trim_memory_while_hidden(&mut self, cx: &mut Context<Self>) {
        // 1. Drop decoded preview bitmap/text & release Metal atlas texture
        if self.preview_data.is_some() || self.preview_loading_path.is_some() {
            self.preview_gen = self.preview_gen.wrapping_add(1);
            self.preview_loading_path = None;
            self.set_preview_data(None, cx);
        }
        // 2. Shrink sliding 256-row table cache
        self.table_state.update(cx, |table, _| {
            table.delegate_mut().clear_row_cache();
        });
        // 3. Clear SearchEngine's TermCache (up to 64 MiB) & return freed malloc arenas to macOS
        let live_opt = self.backend.lock().unwrap().live.clone();
        if let Some(ref live) = live_opt {
            live.trim_idle_caches();
        }
        release_unused_memory();
        log_trace_stats("hide", live_opt.as_deref());
    }

    fn sync_responsive_columns(&mut self, window: &Window, cx: &mut Context<Self>) {
        // Prefer actual measured split table width (updates live during manual divider drags!)
        let avail: f32 = if let Some(b) = self.table_bounds.get() {
            let w: f32 = b.size.width.into();
            if w > 200.0 {
                w
            } else {
                let viewport_w: f32 = window.viewport_size().width.into();
                let preview_w = if self.preview_open {
                    (viewport_w * 0.32).clamp(340.0, 440.0)
                } else {
                    0.0
                };
                (viewport_w - preview_w).max(520.0)
            }
        } else {
            let viewport_w: f32 = window.viewport_size().width.into();
            let preview_w = if self.preview_open {
                (viewport_w * 0.32).clamp(340.0, 440.0)
            } else {
                0.0
            };
            (viewport_w - preview_w).max(520.0)
        };
        let bucket = (avail / 8.0).round() as i32;
        if bucket == self.last_table_width_px {
            return;
        }
        self.last_table_width_px = bucket;

        let (name_w, size_w, mtime_w) = if avail >= 1050.0 {
            (330.0, 90.0, 148.0)
        } else if avail >= 820.0 {
            (240.0, 84.0, 144.0)
        } else {
            (210.0, 82.0, 140.0)
        };
        let path_w = (avail - name_w - size_w - mtime_w - 8.0).max(160.0);

        self.table_state.update(cx, |table, cx| {
            table
                .delegate_mut()
                .set_column_widths(name_w, path_w, size_w, mtime_w);
            table.refresh(cx);
        });
    }

    fn toggle_preview(&mut self, cx: &mut Context<Self>) {
        self.preview_open = !self.preview_open;
        if self.preview_open {
            self.refresh_preview(cx);
        }
        cx.notify();
    }

    fn preview_zoom_in(&mut self, cx: &mut Context<Self>) {
        if !self.preview_open {
            return;
        }
        if matches!(
            self.preview_data.as_ref().map(|d| &d.content),
            Some(PreviewContent::Text { .. })
        ) {
            self.preview_code_font_px = (self.preview_code_font_px + 1.0).min(20.0);
        } else {
            self.preview_zoom = self.preview_zoom.zoom_in();
        }
        cx.notify();
    }

    fn preview_zoom_out(&mut self, cx: &mut Context<Self>) {
        if !self.preview_open {
            return;
        }
        if matches!(
            self.preview_data.as_ref().map(|d| &d.content),
            Some(PreviewContent::Text { .. })
        ) {
            self.preview_code_font_px = (self.preview_code_font_px - 1.0).max(10.0);
        } else {
            self.preview_zoom = self.preview_zoom.zoom_out();
        }
        cx.notify();
    }

    fn preview_zoom_reset(&mut self, cx: &mut Context<Self>) {
        if !self.preview_open {
            return;
        }
        if matches!(
            self.preview_data.as_ref().map(|d| &d.content),
            Some(PreviewContent::Text { .. })
        ) {
            self.preview_code_font_px = 12.0;
        } else {
            self.preview_zoom = PreviewZoom::Fit;
        }
        cx.notify();
    }

    fn preview_step_pdf_page(&mut self, delta: isize, cx: &mut Context<Self>) {
        if !self.preview_open {
            return;
        }
        let Some(PreviewContent::Pdf {
            page, total_pages, ..
        }) = self.preview_data.as_ref().map(|d| &d.content)
        else {
            return;
        };
        let next = (*page as isize + delta).clamp(1, *total_pages as isize) as usize;
        if next != *page {
            self.preview_pdf_page = next;
            self.load_preview_async(true, cx);
        }
    }

    fn set_preview_data(&mut self, next: Option<PreviewData>, cx: &mut Context<Self>) {
        if let Some(old) = std::mem::replace(&mut self.preview_data, next) {
            if let Some(old_img) = old.content.render_image() {
                cx.drop_image(old_img, None);
            }
        }
    }

    fn refresh_preview(&mut self, cx: &mut Context<Self>) {
        self.load_preview_async(false, cx);
    }

    fn load_preview_async(&mut self, force_reload: bool, cx: &mut Context<Self>) {
        if !self.preview_open {
            return;
        }
        let Some(path) = self.selected_path.clone() else {
            self.preview_gen = self.preview_gen.wrapping_add(1);
            self.preview_loading_path = None;
            self.set_preview_data(None, cx);
            return;
        };

        let same_path = self.preview_data.as_ref().map(|d| d.path.as_str()) == Some(path.as_str());
        if !same_path {
            // Reset per-file page & zoom cleanly when selecting a different file
            self.preview_pdf_page = 1;
            self.preview_zoom = PreviewZoom::Fit;
        }
        if !force_reload && same_path && self.preview_loading_path.is_none() {
            return;
        }
        if !force_reload && self.preview_loading_path.as_deref() == Some(path.as_str()) {
            return;
        }

        self.preview_gen = self.preview_gen.wrapping_add(1);
        let generation = self.preview_gen;
        self.preview_loading_path = Some(path.clone());
        let bg_path = path.clone();
        let page = self.preview_pdf_page;

        cx.spawn(async move |this, cx| {
            let data = cx
                .background_executor()
                .spawn(async move { load_preview_with_page(&bg_path, page) })
                .await;
            let _ = this.update(cx, |app, cx| {
                if app.preview_gen == generation {
                    app.preview_loading_path = None;
                    app.set_preview_data(Some(data), cx);
                    cx.notify();
                } else if let Some(stale_img) = data.content.render_image() {
                    cx.drop_image(stale_img, None);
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
        self.history_settle_gen = self.history_settle_gen.wrapping_add(1);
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
        self.scroll_selected_history_into_view();
        self.input_state.update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    fn scroll_selected_history_into_view(&self) {
        const ROW_H: f32 = 34.0;
        const PAD_Y: f32 = 4.0;
        const VIEW_H: f32 = 280.0;
        let row_top = PAD_Y + (self.history_selected as f32) * ROW_H;
        let row_bottom = row_top + ROW_H;
        let cur_y = (-f32::from(self.history_scroll.offset().y)).max(0.0);
        let new_y = if row_top < cur_y + PAD_Y {
            (row_top - PAD_Y).max(0.0)
        } else if row_bottom > cur_y + VIEW_H - PAD_Y {
            (row_bottom - VIEW_H + PAD_Y).max(0.0)
        } else {
            cur_y
        };
        if (new_y - cur_y).abs() > 0.5 {
            self.history_scroll.set_offset(point(px(0.), px(-new_y)));
        }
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
        self.run_search_inner(false, cx);
    }

    fn run_search_live(&mut self, cx: &mut Context<Self>) {
        self.run_search_inner(true, cx);
    }

    fn run_search_inner(&mut self, preserve_selection: bool, cx: &mut Context<Self>) {
        if let Some(prev) = self.active_cancel.take() {
            prev.store(true, Ordering::Relaxed);
        }

        let live_opt = self.backend.lock().unwrap().live.clone();
        let Some(live) = live_opt else {
            return;
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.active_cancel = Some(Arc::clone(&cancel));

        let prev_row = self.selected_row;
        let prev_path = self.selected_path.clone();

        let query = self.effective_query();
        let opts = QueryOptions {
            match_path: self.match_path,
            case_sensitive: self.case_sensitive,
        };
        let sort = *self.sort_spec.lock().unwrap();
        self.last_applied_sort = sort;

        let t0 = Instant::now();
        match live.search_cancellable(&query, opts, sort, Some(&cancel)) {
            Ok(handle) => {
                let hits = live.count(handle);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                self.last_hits = hits;
                self.last_latency_ms = ms;
                self.last_error = None;

                // Update delegate results without calling `table.refresh(cx)`, which would
                // rebuild col_groups and wipe out user-resized column widths.
                self.table_state.update(cx, |table, cx| {
                    table
                        .delegate_mut()
                        .set_results(Arc::clone(&live), handle, hits, sort);
                    cx.notify();
                });

                if hits == 0 {
                    self.selected_row = None;
                    self.selected_path = None;
                    self.table_state.update(cx, |table, cx| {
                        table.clear_selection(cx);
                    });
                    self.refresh_preview(cx);
                } else if preserve_selection {
                    if let Some(ref target_path) = prev_path {
                        let approx = prev_row.unwrap_or(0);
                        let found_ix = self.table_state.update(cx, |t, _| {
                            t.delegate_mut().find_row_near(approx, target_path, 64)
                        });
                        if let Some(new_ix) = found_ix {
                            // Keep exact same file selected, scroll position untouched, and
                            // never cancel/flicker the active preview!
                            self.selected_row = Some(new_ix);
                            self.selected_path = Some(target_path.clone());
                            if self.table_state.read(cx).selected_row() != Some(new_ix) {
                                self.suppress_select_close_history = true;
                                self.table_state.update(cx, |table, cx| {
                                    table.set_selected_row(new_ix, cx);
                                });
                            }
                        } else {
                            // Previously selected file disappeared or moved far away; clamp
                            // near previous row instead of jumping back to row 0.
                            let next_ix = approx.min(hits - 1);
                            self.selected_row = Some(next_ix);
                            self.selected_path = self
                                .table_state
                                .update(cx, |t, _| t.delegate_mut().full_path_at(next_ix));
                            self.suppress_select_close_history = true;
                            self.table_state.update(cx, |table, cx| {
                                table.set_selected_row(next_ix, cx);
                            });
                            if self.selected_path != prev_path {
                                self.refresh_preview(cx);
                            }
                        }
                    } else {
                        // First time results became non-empty (e.g., initial index load finished)
                        self.selected_row = Some(0);
                        self.selected_path = self
                            .table_state
                            .update(cx, |t, _| t.delegate_mut().full_path_at(0));
                        self.suppress_select_close_history = true;
                        self.table_state.update(cx, |table, cx| {
                            table.set_selected_row(0, cx);
                        });
                        self.refresh_preview(cx);
                    }
                } else {
                    // Explicit user query / filter change: jump cleanly to row 0
                    self.selected_row = Some(0);
                    self.selected_path = self
                        .table_state
                        .update(cx, |t, _| t.delegate_mut().full_path_at(0));
                    self.suppress_select_close_history = true;
                    self.table_state.update(cx, |table, cx| {
                        table.set_selected_row(0, cx);
                        table.scroll_to_row(0, cx);
                    });
                    self.refresh_preview(cx);
                }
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
            if self.settings.hide_on_open {
                self.hide_window(cx);
            }
        }
    }

    fn reveal_selected(&mut self, cx: &mut Context<Self>) {
        self.record_current_query(true);
        if let Some(p) = self.current_selected_path(cx) {
            let _ = Command::new("open").arg("-R").arg(&p).spawn();
            if self.settings.hide_on_open {
                self.hide_window(cx);
            }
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
            // Quick Look opens an external panel that temporarily steals window focus.
            self.suppress_blur_hide = true;
            let _ = Command::new("qlmanage").arg("-p").arg(&p).spawn();
        }
    }

    // --- Global Shortcut & Launcher Settings State Machine ---

    fn open_settings_modal(&mut self, cx: &mut Context<Self>) {
        self.history_open = false;
        self.settings_open = true;
        self.recording_hotkey = false;
        cx.notify();
    }

    fn close_settings_modal(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.recording_hotkey {
            self.cancel_hotkey_recording(cx);
        }
        self.settings_open = false;
        self.hotkey_feedback = None;
        self.input_state.update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    fn start_hotkey_recording(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.recording_hotkey = true;
        self.hotkey_feedback = None;
        // Suspend current Carbon hotkey so pressing it doesn't hide Glint mid-recording!
        macos::suspend_global_hotkey();
        // Move focus off search input so typed characters never leak into the query box.
        window.focus(&self.focus_handle, cx);
        cx.notify();
    }

    fn cancel_hotkey_recording(&mut self, cx: &mut Context<Self>) {
        if !self.recording_hotkey {
            return;
        }
        self.recording_hotkey = false;
        // Restore previously active Carbon hotkey cleanly.
        let _ = macos::update_global_hotkey(self.settings.global_hotkey);
        cx.notify();
    }

    fn apply_global_hotkey(&mut self, new_spec: Option<HotkeySpec>, cx: &mut Context<Self>) {
        if let Some(spec) = new_spec {
            if let Err(msg) = spec.validate() {
                self.hotkey_feedback = Some((false, msg.to_string()));
                cx.notify();
                return;
            }
        }
        match macos::update_global_hotkey(new_spec) {
            Ok(()) => {
                self.settings.global_hotkey = new_spec;
                self.settings.save_default();
                self.recording_hotkey = false;
                let msg = match new_spec {
                    Some(s) => format!("Global shortcut updated to {}.", s.display_label()),
                    None => "Global shortcut disabled. Use the menu bar icon to open Glint."
                        .to_string(),
                };
                self.hotkey_feedback = Some((true, msg));
            }
            Err(err) => {
                self.recording_hotkey = false;
                self.hotkey_feedback = Some((false, err));
            }
        }
        cx.notify();
    }

    fn handle_recorded_keystroke(
        &mut self,
        ks: &Keystroke,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let no_mods = !ks.modifiers.control
            && !ks.modifiers.alt
            && !ks.modifiers.shift
            && !ks.modifiers.platform;
        let key_lower = ks.key.to_ascii_lowercase();

        if no_mods && key_lower == "escape" {
            self.cancel_hotkey_recording(cx);
            window.focus(&self.focus_handle, cx);
            return;
        }
        if no_mods && (key_lower == "backspace" || key_lower == "delete") {
            self.apply_global_hotkey(None, cx);
            return;
        }
        let Some(spec) = HotkeySpec::from_gpui_keystroke(ks) else {
            // Lone modifier press or unsupported key — keep waiting for the full chord.
            return;
        };
        if let Err(msg) = spec.validate() {
            // Stay in recording mode so the user can immediately try another shortcut.
            self.hotkey_feedback = Some((false, msg.to_string()));
            cx.notify();
            return;
        }
        self.apply_global_hotkey(Some(spec), cx);
    }

    fn render_settings_modal(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let is_dark = theme.mode.is_dark();
        let pal = palette(is_dark);
        let bg = theme.background;
        let surface = theme.secondary;
        let border = theme.border;
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let primary = theme.primary;
        let primary_fg = theme.primary_foreground;
        let primary_hover = theme.primary_hover;
        let primary_active = theme.primary_active;
        let sec_active = theme.secondary_active;
        let ring = theme.ring;

        let active_hotkey = self.settings.global_hotkey;
        let recording = self.recording_hotkey;
        let is_default = active_hotkey == Some(HotkeySpec::DEFAULT);

        let keycap_bg = if is_dark {
            hsla(0.0, 0.0, 0.22, 1.0)
        } else {
            hsla(0.0, 0.0, 1.0, 1.0)
        };
        let keycap_border = if is_dark {
            hsla(0.0, 0.0, 0.32, 1.0)
        } else {
            hsla(214.0 / 360.0, 0.16, 0.80, 1.0)
        };
        let backdrop_bg = if is_dark {
            hsla(0.0, 0.0, 0.0, 0.56)
        } else {
            hsla(0.0, 0.0, 0.0, 0.24)
        };
        let ok_bg = if is_dark {
            hsla(142.0 / 360.0, 0.45, 0.20, 0.42)
        } else {
            hsla(142.0 / 360.0, 0.55, 0.93, 1.0)
        };
        let ok_fg = if is_dark {
            hsla(142.0 / 360.0, 0.70, 0.68, 1.0)
        } else {
            hsla(142.0 / 360.0, 0.65, 0.28, 1.0)
        };
        let err_bg = if is_dark {
            hsla(0.0, 0.50, 0.22, 0.45)
        } else {
            hsla(0.0, 0.75, 0.95, 1.0)
        };
        let err_fg = if is_dark {
            hsla(0.0, 0.85, 0.72, 1.0)
        } else {
            hsla(0.0, 0.70, 0.40, 1.0)
        };

        // Native-looking macOS pill switch builder
        let make_switch = move |id: &'static str, label: &'static str, on: bool| {
            let track_bg = if on { primary } else { border };
            div()
                .id(id)
                .test_support()
                .role(Role::Switch)
                .aria_label(label)
                .w(px(34.))
                .h(px(20.))
                .p(px(2.))
                .rounded_full()
                .bg(track_bg)
                .cursor_pointer()
                .flex()
                .items_center()
                .when(on, |el| el.justify_end())
                .when(!on, |el| el.justify_start())
                .child(
                    div()
                        .size(px(16.))
                        .rounded_full()
                        .bg(gpui::white())
                        .shadow_sm(),
                )
        };

        // Recorder inner content: live keycaps or active recording prompt
        let recorder_left: AnyElement = if recording {
            h_flex()
                .items_center()
                .gap(px(8.))
                .child(div().size(px(8.)).rounded_full().bg(primary))
                .child(
                    div()
                        .text_size(px(13.))
                        .line_height(px(18.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(primary)
                        .child("Press your new shortcut…"),
                )
                .into_any_element()
        } else if let Some(spec) = active_hotkey {
            let mut row = h_flex().items_center().gap(px(5.));
            for cap in spec.keycaps() {
                row = row.child(
                    div()
                        .min_w(px(26.))
                        .h(px(26.))
                        .px(px(8.))
                        .rounded(px(6.))
                        .bg(keycap_bg)
                        .border_1()
                        .border_color(keycap_border)
                        .shadow_xs()
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_size(px(13.))
                        .line_height(px(16.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(fg)
                        .child(cap),
                );
            }
            row.into_any_element()
        } else {
            div()
                .text_size(px(13.))
                .line_height(px(18.))
                .font_weight(FontWeight::NORMAL)
                .text_color(muted)
                .child("No shortcut assigned")
                .into_any_element()
        };

        let recorder_right_label = if recording {
            "Esc cancel · ⌫ disable"
        } else {
            "Click to record"
        };

        let mut presets_row = h_flex().items_center().gap(px(6.)).flex_wrap();
        for &(label, spec) in PRESET_HOTKEYS {
            let is_active = active_hotkey == Some(spec);
            let pill_bg = if is_active {
                pal.active_toggle_bg
            } else {
                surface
            };
            let pill_border = if is_active { ring } else { border };
            let pill_fg = if is_active { pal.active_toggle_fg } else { fg };
            presets_row = presets_row.child(
                div()
                    .id(SharedString::from(format!("preset-hk-{label}")))
                    .test_support()
                    .role(Role::Button)
                    .aria_label(format!("Use preset {label}"))
                    .h(px(26.))
                    .px(px(10.))
                    .rounded(px(6.))
                    .bg(pill_bg)
                    .border_1()
                    .border_color(pill_border)
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .text_size(px(12.))
                    .line_height(px(16.))
                    .font_weight(if is_active {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::MEDIUM
                    })
                    .text_color(pill_fg)
                    .when(!is_active, move |el| {
                        el.hover(move |s| s.bg(pal.hover_row_bg))
                            .active(move |s| s.bg(sec_active))
                    })
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.apply_global_hotkey(Some(spec), cx);
                    }))
                    .child(if spec == HotkeySpec::DEFAULT {
                        format!("{label} (Default)")
                    } else {
                        label.to_string()
                    }),
            );
        }

        div()
            .id("settings-backdrop")
            .absolute()
            .inset_0()
            .bg(backdrop_bg)
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(MouseButton::Left, cx.listener(|this, _, window, cx| {
                this.close_settings_modal(window, cx);
            }))
            .child(
                v_flex()
                    .id("settings-modal")
                    .w(px(500.))
                    .bg(bg)
                    .border_1()
                    .border_color(border)
                    .rounded(px(14.))
                    .shadow_2xl()
                    .overflow_hidden()
                    // Stop backdrop click from dismissing when clicking inside modal card
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    // Modal Header
                    .child(
                        h_flex()
                            .w_full()
                            .px(px(20.))
                            .py(px(16.))
                            .items_center()
                            .justify_between()
                            .bg(surface)
                            .border_b_1()
                            .border_color(border)
                            .child(
                                v_flex()
                                    .gap(px(2.))
                                    .child(
                                        div()
                                            .text_size(px(15.))
                                            .line_height(px(20.))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(fg)
                                            .child("Global Shortcut & Launcher"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .line_height(px(16.))
                                            .font_weight(FontWeight::NORMAL)
                                            .text_color(muted)
                                            .child("Summon and dismiss Glint from anywhere on macOS"),
                                    ),
                            )
                            .child(
                                div()
                                    .id("btn-close-settings")
                                    .test_support()
                                    .role(Role::Button)
                                    .aria_label("Close Settings")
                                    .size(px(26.))
                                    .rounded(px(6.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor_pointer()
                                    .text_color(muted)
                                    .hover(move |s| s.bg(pal.hover_row_bg).text_color(fg))
                                    .active(move |s| s.bg(sec_active).text_color(fg))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.close_settings_modal(window, cx);
                                    }))
                                    .child(Icon::new(IconName::Close).size(px(14.))),
                            ),
                    )
                    // Modal Body
                    .child(
                        v_flex()
                            .w_full()
                            .p(px(20.))
                            .gap(px(18.))
                            // Section 1: Global Hotkey Recorder
                            .child(
                                v_flex()
                                    .w_full()
                                    .gap(px(10.))
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_size(px(12.))
                                                    .line_height(px(16.))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(fg)
                                                    .child("GLOBAL SHORTCUT"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .line_height(px(15.))
                                                    .text_color(muted)
                                                    .child("Works in any app & full-screen Space"),
                                            ),
                                    )
                                    // Interactive Recorder Box
                                    .child(
                                        h_flex()
                                            .id("btn-record-hotkey")
                                            .test_support()
                                            .role(Role::Button)
                                            .aria_label(if recording {
                                                "Recording Global Shortcut"
                                            } else {
                                                "Record New Global Shortcut"
                                            })
                                            .w_full()
                                            .h(px(48.))
                                            .px(px(14.))
                                            .rounded(px(10.))
                                            .bg(if recording {
                                                pal.active_toggle_bg
                                            } else {
                                                surface
                                            })
                                            .border_1()
                                            .border_color(if recording { ring } else { border })
                                            .items_center()
                                            .justify_between()
                                            .cursor_pointer()
                                            .when(!recording, move |el| {
                                                el.hover(move |s| s.border_color(ring))
                                            })
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                if this.recording_hotkey {
                                                    this.cancel_hotkey_recording(cx);
                                                } else {
                                                    this.start_hotkey_recording(window, cx);
                                                }
                                            }))
                                            .child(recorder_left)
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .line_height(px(15.))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(if recording { primary } else { muted })
                                                    .child(recorder_right_label),
                                            ),
                                    )
                                    // Inline validation / live registration feedback
                                    .when_some(self.hotkey_feedback.clone(), |el, (ok, msg)| {
                                        el.child(
                                            div()
                                                .w_full()
                                                .px(px(10.))
                                                .py(px(7.))
                                                .rounded(px(7.))
                                                .bg(if ok { ok_bg } else { err_bg })
                                                .text_size(px(12.))
                                                .line_height(px(16.))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(if ok { ok_fg } else { err_fg })
                                                .child(msg),
                                        )
                                    })
                                    // Quick Preset Chips
                                    .child(
                                        v_flex()
                                            .gap(px(6.))
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .line_height(px(15.))
                                                    .text_color(muted)
                                                    .child("Quick presets"),
                                            )
                                            .child(presets_row),
                                    )
                                    // Reset / Disable actions
                                    .child(
                                        h_flex()
                                            .items_center()
                                            .gap(px(8.))
                                            .pt(px(2.))
                                            .child(
                                                div()
                                                    .id("btn-reset-hotkey")
                                                    .test_support()
                                                    .role(Role::Button)
                                                    .aria_label("Reset to Default Shortcut")
                                                    .h(px(26.))
                                                    .px(px(10.))
                                                    .rounded(px(6.))
                                                    .bg(surface)
                                                    .border_1()
                                                    .border_color(border)
                                                    .flex()
                                                    .items_center()
                                                    .text_size(px(12.))
                                                    .line_height(px(16.))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(if is_default { muted } else { fg })
                                                    .when(!is_default, |el| {
                                                        el.cursor_pointer()
                                                            .hover(move |s| s.bg(pal.hover_row_bg))
                                                            .active(move |s| s.bg(sec_active))
                                                            .on_click(cx.listener(|this, _, _, cx| {
                                                                this.apply_global_hotkey(
                                                                    Some(HotkeySpec::DEFAULT),
                                                                    cx,
                                                                );
                                                            }))
                                                    })
                                                    .child("Reset to Default (⌃⌥⌘Space)"),
                                            )
                                            .child(
                                                div()
                                                    .id("btn-disable-hotkey")
                                                    .test_support()
                                                    .role(Role::Button)
                                                    .aria_label("Disable Global Shortcut")
                                                    .h(px(26.))
                                                    .px(px(10.))
                                                    .rounded(px(6.))
                                                    .bg(surface)
                                                    .border_1()
                                                    .border_color(border)
                                                    .flex()
                                                    .items_center()
                                                    .text_size(px(12.))
                                                    .line_height(px(16.))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(if active_hotkey.is_none() {
                                                        muted
                                                    } else {
                                                        fg
                                                    })
                                                    .when(active_hotkey.is_some(), |el| {
                                                        el.cursor_pointer()
                                                            .hover(move |s| s.bg(pal.hover_row_bg))
                                                            .active(move |s| s.bg(sec_active))
                                                            .on_click(cx.listener(|this, _, _, cx| {
                                                                this.apply_global_hotkey(None, cx);
                                                            }))
                                                    })
                                                    .child("Disable"),
                                            ),
                                    ),
                            )
                            // Divider
                            .child(div().w_full().h(px(1.)).bg(border))
                            // Section 2: Launcher Behavior
                            .child(
                                v_flex()
                                    .w_full()
                                    .gap(px(12.))
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .line_height(px(16.))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(fg)
                                            .child("LAUNCHER BEHAVIOR"),
                                    )
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(12.))
                                            .child(
                                                v_flex()
                                                    .gap(px(2.))
                                                    .child(
                                                        div()
                                                            .text_size(px(13.))
                                                            .line_height(px(18.))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(fg)
                                                            .child("Escape hides Glint"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(11.))
                                                            .line_height(px(15.))
                                                            .text_color(muted)
                                                            .child("Pressing Esc immediately hides the Glint window."),
                                                    ),
                                            )
                                            .child(
                                                make_switch(
                                                    "toggle-escape-hides",
                                                    "Escape hides Glint",
                                                    self.settings.escape_hides_window,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.settings.escape_hides_window =
                                                        !this.settings.escape_hides_window;
                                                    this.settings.save_default();
                                                    cx.notify();
                                                })),
                                            ),
                                    )
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(12.))
                                            .child(
                                                v_flex()
                                                    .gap(px(2.))
                                                    .child(
                                                        div()
                                                            .text_size(px(13.))
                                                            .line_height(px(18.))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(fg)
                                                            .child("Hide when clicking outside"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(11.))
                                                            .line_height(px(15.))
                                                            .text_color(muted)
                                                            .child("Dismiss Glint completely when you switch to another app."),
                                                    ),
                                            )
                                            .child(
                                                make_switch(
                                                    "toggle-hide-on-blur",
                                                    "Hide when clicking outside",
                                                    self.settings.hide_on_blur,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.settings.hide_on_blur =
                                                        !this.settings.hide_on_blur;
                                                    this.settings.save_default();
                                                    cx.notify();
                                                })),
                                            ),
                                    )
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(12.))
                                            .child(
                                                v_flex()
                                                    .gap(px(2.))
                                                    .child(
                                                        div()
                                                            .text_size(px(13.))
                                                            .line_height(px(18.))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(fg)
                                                            .child("Hide after opening a file"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(11.))
                                                            .line_height(px(15.))
                                                            .text_color(muted)
                                                            .child("Close Glint automatically on Enter, ⌘O, or double-click."),
                                                    ),
                                            )
                                            .child(
                                                make_switch(
                                                    "toggle-hide-on-open",
                                                    "Hide after opening a file",
                                                    self.settings.hide_on_open,
                                                )
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.settings.hide_on_open =
                                                        !this.settings.hide_on_open;
                                                    this.settings.save_default();
                                                    cx.notify();
                                                })),
                                            ),
                                    ),
                            ),
                    )
                    // Modal Footer
                    .child(
                        h_flex()
                            .w_full()
                            .px(px(20.))
                            .py(px(12.))
                            .items_center()
                            .justify_between()
                            .bg(surface)
                            .border_t_1()
                            .border_color(border)
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .line_height(px(15.))
                                    .text_color(muted)
                                    .child("Menu bar accessory · Hidden from Dock & ⌘Tab"),
                            )
                            .child(
                                div()
                                    .id("btn-settings-done")
                                    .test_support()
                                    .role(Role::Button)
                                    .aria_label("Done")
                                    .h(px(28.))
                                    .px(px(14.))
                                    .rounded(px(7.))
                                    .bg(primary)
                                    .text_color(primary_fg)
                                    .flex()
                                    .items_center()
                                    .cursor_pointer()
                                    .text_size(px(12.))
                                    .line_height(px(16.))
                                    .font_weight(FontWeight::MEDIUM)
                                    .hover(move |s| s.bg(primary_hover))
                                    .active(move |s| s.bg(primary_active))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.close_settings_modal(window, cx);
                                    }))
                                    .child("Done"),
                            ),
                    ),
            )
            .into_any_element()
    }

    fn trigger_reindex(&self) {
        let backend = Arc::clone(&self.backend);
        std::thread::spawn(move || {
            run_full_reindex(&backend);
        });
    }

    fn render_preview_pane(&self, cx: &mut Context<Self>) -> AnyElement {
        let theme = cx.theme();
        let is_dark = theme.mode.is_dark();
        let pal = palette(is_dark);
        let bg = theme.background;
        let bar_bg = theme.secondary;
        let border = theme.border;
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let primary = theme.primary;
        let primary_hover = theme.primary_hover;
        let primary_active = theme.primary_active;
        let primary_fg = theme.primary_foreground;
        let sec_hover = theme.secondary_hover;
        let sec_active = theme.secondary_active;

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
                .p(px(14.))
                .child(
                    div()
                        .text_size(px(12.))
                        .line_height(px(17.))
                        .font_weight(FontWeight::NORMAL)
                        .text_color(muted)
                        .child(msg),
                )
                .into_any_element();
        };

        let is_stale_loading = self.preview_loading_path.is_some();
        let header_icon = if data.is_dir {
            Icon::new(IconName::Folder)
                .size(px(15.))
                .text_color(pal.folder_icon)
        } else {
            Icon::new(IconName::File)
                .size(px(14.))
                .text_color(pal.file_icon)
        };

        // Helper for compact format-toolbar control buttons (22px tall)
        let ctrl_btn = |id: &'static str, label: &'static str, active: bool, disabled: bool| {
            let txt = if disabled {
                muted.opacity(0.4)
            } else if active {
                pal.active_toggle_fg
            } else {
                fg
            };
            div()
                .id(id)
                .test_support()
                .role(Role::Button)
                .aria_label(label)
                .h(px(22.))
                .px(px(6.))
                .rounded(px(5.))
                .flex()
                .items_center()
                .justify_center()
                .when(!disabled, |el| el.cursor_pointer())
                .bg(if active {
                    pal.active_toggle_bg
                } else {
                    rgba(0x00000000).into()
                })
                .when(!disabled && !active, |el| {
                    el.hover(move |s| s.bg(sec_hover))
                        .active(move |s| s.bg(sec_active))
                })
                .text_size(px(11.))
                .line_height(px(15.))
                .font_weight(FontWeight::MEDIUM)
                .font_features(tabular_nums())
                .text_color(txt)
        };

        let zoom_state = self.preview_zoom;
        let is_fit = matches!(zoom_state, PreviewZoom::Fit);
        let is_100 = matches!(zoom_state, PreviewZoom::Scale(s) if (s - 1.0).abs() < 0.01);
        let info_always_open = matches!(
            data.content,
            PreviewContent::Binary { .. } | PreviewContent::Dataless | PreviewContent::Error(_)
        );
        let show_full_info = info_always_open || self.preview_info_expanded;

        // Format-specific controls bar (34px): PDF pagination + Zoom (Fit / 100% / +/-), Image Zoom, Code font/Wrap, Info toggle
        let mut controls_left = h_flex().items_center().gap(px(4.));
        let mut controls_right = h_flex().items_center().gap(px(4.));

        match &data.content {
            PreviewContent::Pdf {
                page, total_pages, ..
            } => {
                let at_first = *page <= 1;
                let at_last = *page >= *total_pages;
                controls_left = controls_left
                    .child(
                        ctrl_btn("prev-pdf-prev", "Previous Page", false, at_first)
                            .tooltip(|w, cx| Tooltip::new("Previous Page (⌘[)").build(w, cx))
                            .when(!at_first, |el| {
                                el.on_click(cx.listener(|this, _, _, cx| {
                                    this.preview_step_pdf_page(-1, cx);
                                }))
                            })
                            .child(Icon::new(IconName::ChevronLeft).size(px(13.))),
                    )
                    .child(
                        div()
                            .px(px(4.))
                            .text_size(px(11.))
                            .line_height(px(15.))
                            .font_weight(FontWeight::MEDIUM)
                            .font_features(tabular_nums())
                            .text_color(fg)
                            .child(format!("{page} / {total_pages}")),
                    )
                    .child(
                        ctrl_btn("prev-pdf-next", "Next Page", false, at_last)
                            .tooltip(|w, cx| Tooltip::new("Next Page (⌘])").build(w, cx))
                            .when(!at_last, |el| {
                                el.on_click(cx.listener(|this, _, _, cx| {
                                    this.preview_step_pdf_page(1, cx);
                                }))
                            })
                            .child(Icon::new(IconName::ChevronRight).size(px(13.))),
                    );

                controls_right = controls_right
                    .child(
                        ctrl_btn("prev-zoom-out", "Zoom Out", false, false)
                            .tooltip(|w, cx| Tooltip::new("Zoom Out (⌘-)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| this.preview_zoom_out(cx)))
                            .child(Icon::new(IconName::Minus).size(px(12.))),
                    )
                    .child(
                        ctrl_btn("prev-zoom-fit", "Fit", is_fit, false)
                            .tooltip(|w, cx| Tooltip::new("Fit to Pane (⌘0)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.preview_zoom = PreviewZoom::Fit;
                                cx.notify();
                            }))
                            .child("Fit"),
                    )
                    .child(
                        ctrl_btn("prev-zoom-100", "100%", !is_fit, false)
                            .tooltip(|w, cx| Tooltip::new("Actual Size (100%)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.preview_zoom = PreviewZoom::Scale(1.0);
                                cx.notify();
                            }))
                            .child(if is_fit || is_100 {
                                "100%".to_string()
                            } else {
                                zoom_state.label()
                            }),
                    )
                    .child(
                        ctrl_btn("prev-zoom-in", "Zoom In", false, false)
                            .tooltip(|w, cx| Tooltip::new("Zoom In (⌘+)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| this.preview_zoom_in(cx)))
                            .child(Icon::new(IconName::Plus).size(px(12.))),
                    );
            }
            PreviewContent::Image { dimensions, .. } => {
                if let Some((w, h)) = dimensions {
                    controls_left = controls_left.child(
                        div()
                            .text_size(px(11.))
                            .line_height(px(15.))
                            .font_weight(FontWeight::NORMAL)
                            .font_features(tabular_nums())
                            .text_color(muted)
                            .child(format!("{w} × {h} px")),
                    );
                }
                controls_right = controls_right
                    .child(
                        ctrl_btn("prev-zoom-out", "Zoom Out", false, false)
                            .tooltip(|w, cx| Tooltip::new("Zoom Out (⌘-)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| this.preview_zoom_out(cx)))
                            .child(Icon::new(IconName::Minus).size(px(12.))),
                    )
                    .child(
                        ctrl_btn("prev-zoom-fit", "Fit", is_fit, false)
                            .tooltip(|w, cx| Tooltip::new("Fit to Pane (⌘0)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.preview_zoom = PreviewZoom::Fit;
                                cx.notify();
                            }))
                            .child("Fit"),
                    )
                    .child(
                        ctrl_btn("prev-zoom-100", "100%", !is_fit, false)
                            .tooltip(|w, cx| Tooltip::new("Actual Size (100%)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.preview_zoom = PreviewZoom::Scale(1.0);
                                cx.notify();
                            }))
                            .child(if is_fit || is_100 {
                                "100%".to_string()
                            } else {
                                zoom_state.label()
                            }),
                    )
                    .child(
                        ctrl_btn("prev-zoom-in", "Zoom In", false, false)
                            .tooltip(|w, cx| Tooltip::new("Zoom In (⌘+)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| this.preview_zoom_in(cx)))
                            .child(Icon::new(IconName::Plus).size(px(12.))),
                    );
            }
            PreviewContent::Text {
                lines,
                lang,
                truncated,
            } => {
                let code_px = self.preview_code_font_px.round() as i32;
                controls_left = controls_left.child(
                    div()
                        .text_size(px(11.))
                        .line_height(px(15.))
                        .font_weight(FontWeight::NORMAL)
                        .font_features(tabular_nums())
                        .text_color(muted)
                        .child(if *truncated {
                            format!("{} · {}+ lines", lang.label(), lines.len())
                        } else {
                            format!("{} · {} lines", lang.label(), lines.len())
                        }),
                );
                controls_right = controls_right
                    .child(
                        ctrl_btn("prev-font-dec", "Decrease Font Size", false, code_px <= 10)
                            .tooltip(|w, cx| Tooltip::new("Smaller Text (⌘-)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| this.preview_zoom_out(cx)))
                            .child("A−"),
                    )
                    .child(
                        div()
                            .px(px(2.))
                            .text_size(px(11.))
                            .line_height(px(15.))
                            .font_features(tabular_nums())
                            .text_color(muted)
                            .child(format!("{code_px}px")),
                    )
                    .child(
                        ctrl_btn("prev-font-inc", "Increase Font Size", false, code_px >= 20)
                            .tooltip(|w, cx| Tooltip::new("Larger Text (⌘+)").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| this.preview_zoom_in(cx)))
                            .child("A+"),
                    )
                    .child(
                        ctrl_btn("prev-code-wrap", "Wrap", self.preview_code_wrap, false)
                            .tooltip(|w, cx| Tooltip::new("Toggle Line Wrapping").build(w, cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.preview_code_wrap = !this.preview_code_wrap;
                                cx.notify();
                            }))
                            .child("Wrap"),
                    );
            }
            PreviewContent::Directory {
                total_items,
                capped,
                entries,
            } => {
                let count_label = if *capped {
                    format!("{total_items}+ items (first {})", entries.len())
                } else if entries.len() < *total_items {
                    format!("{total_items} items (first {})", entries.len())
                } else if *total_items == 1 {
                    "1 item".to_string()
                } else {
                    format!("{total_items} items")
                };
                controls_left = controls_left.child(
                    div()
                        .text_size(px(11.))
                        .line_height(px(15.))
                        .font_weight(FontWeight::NORMAL)
                        .font_features(tabular_nums())
                        .text_color(muted)
                        .child(count_label),
                );
            }
            _ => {}
        }

        if !info_always_open {
            controls_right = controls_right
                .child(div().w(px(1.)).h(px(14.)).mx(px(2.)).bg(border))
                .child(
                    ctrl_btn("prev-toggle-info", "Info", self.preview_info_expanded, false)
                        .tooltip(|w, cx| Tooltip::new("Toggle File Details").build(w, cx))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.preview_info_expanded = !this.preview_info_expanded;
                            cx.notify();
                        }))
                        .child(
                            h_flex()
                                .items_center()
                                .gap(px(4.))
                                .child(Icon::new(IconName::Info).size(px(12.)))
                                .child("Info"),
                        ),
                );
        }

        // Full-bleed expanding preview stage (`flex_1().min_h_0().w_full()` — ZERO wasted space!)
        let stage: AnyElement = match &data.content {
            PreviewContent::Pdf {
                image,
                point_dims,
                ..
            } => match zoom_state {
                PreviewZoom::Fit => div()
                    .id("preview-pdf-fit")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .p(px(10.))
                    .bg(pal.image_stage_bg)
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .child(
                        img(image.clone())
                            .size_full()
                            .object_fit(ObjectFit::Contain),
                    )
                    .into_any_element(),
                PreviewZoom::Scale(scale) => {
                    let w = (point_dims.0 * scale).max(64.0);
                    let h = (point_dims.1 * scale).max(64.0);
                    div()
                        .id("preview-pdf-zoom")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .bg(pal.image_stage_bg)
                        .overflow_scrollbar()
                        .child(
                            div()
                                .min_w_full()
                                .min_h_full()
                                .p(px(14.))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(
                                    div()
                                        .w(px(w))
                                        .h(px(h))
                                        .flex_shrink_0()
                                        .shadow_md()
                                        .bg(gpui::white())
                                        .child(
                                            img(image.clone())
                                                .w(px(w))
                                                .h(px(h))
                                                .object_fit(ObjectFit::Contain),
                                        ),
                                ),
                        )
                        .into_any_element()
                }
            },
            PreviewContent::Image {
                image,
                dimensions,
                is_quicklook_thumb,
            } => match zoom_state {
                PreviewZoom::Fit => {
                    // Fill the full canvas for photos/docs; cap tiny icons (<256px) at 2x so they stay crisp!
                    let tiny_cap = match (dimensions, *is_quicklook_thumb) {
                        (Some((w, h)), false) if (*w).max(*h) < 256 => {
                            Some(((*w as f32 * 2.0).max(96.0), (*h as f32 * 2.0).max(96.0)))
                        }
                        _ => None,
                    };
                    div()
                        .id("preview-img-fit")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .p(px(10.))
                        .bg(pal.image_stage_bg)
                        .flex()
                        .items_center()
                        .justify_center()
                        .overflow_hidden()
                        .child(match tiny_cap {
                            Some((cw, ch)) => img(image.clone())
                                .max_w(px(cw))
                                .max_h(px(ch))
                                .object_fit(ObjectFit::Contain),
                            None => img(image.clone())
                                .size_full()
                                .object_fit(ObjectFit::Contain),
                        })
                        .into_any_element()
                }
                PreviewZoom::Scale(scale) => {
                    let (bw, bh) = dimensions
                        .map(|(w, h)| (w as f32, h as f32))
                        .unwrap_or((640.0, 640.0));
                    let w = (bw * scale).max(32.0);
                    let h = (bh * scale).max(32.0);
                    div()
                        .id("preview-img-zoom")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .bg(pal.image_stage_bg)
                        .overflow_scrollbar()
                        .child(
                            div()
                                .min_w_full()
                                .min_h_full()
                                .p(px(14.))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(
                                    img(image.clone())
                                        .w(px(w))
                                        .h(px(h))
                                        .flex_shrink_0()
                                        .object_fit(ObjectFit::Contain),
                                ),
                        )
                        .into_any_element()
                }
            },
            PreviewContent::Text { lines, lang, .. } => {
                let code_px = self.preview_code_font_px;
                let line_h = code_px + 6.0;
                let num_px = (code_px - 1.0).max(9.0);
                let wrap = self.preview_code_wrap;

                let mut code_lines = v_flex()
                    .when(wrap, |el| el.w_full())
                    .when(!wrap, |el| el.min_w_full())
                    .p(px(12.))
                    .font_family("Menlo");

                if lines.is_empty() {
                    code_lines = code_lines.child(
                        div()
                            .py_3()
                            .text_size(px(12.))
                            .line_height(px(17.))
                            .font_weight(FontWeight::NORMAL)
                            .text_color(muted)
                            .child("(empty file)"),
                    );
                } else {
                    for (idx, line) in lines.iter().enumerate() {
                        let styled = build_syntax_highlighted_line(line, *lang, is_dark, pal);
                        code_lines = code_lines.child(
                            h_flex()
                                .gap(px(10.))
                                .items_start()
                                .when(wrap, |el| el.w_full())
                                .child(
                                    div()
                                        .w(px(30.))
                                        .flex_shrink_0()
                                        .text_right()
                                        .text_size(px(num_px))
                                        .line_height(px(line_h))
                                        .font_weight(FontWeight::NORMAL)
                                        .text_color(pal.code_line_num)
                                        .child(format!("{}", idx + 1)),
                                )
                                .child(
                                    div()
                                        .when(wrap, |el| el.flex_1().min_w_0())
                                        .when(!wrap, |el| el.flex_shrink_0().whitespace_nowrap())
                                        .text_size(px(code_px))
                                        .line_height(px(line_h))
                                        .font_weight(FontWeight::NORMAL)
                                        .text_color(fg)
                                        .child(styled),
                                ),
                        );
                    }
                }

                if wrap {
                    div()
                        .id("preview-code-wrap-scroll")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .overflow_y_scrollbar()
                        .child(code_lines)
                        .into_any_element()
                } else {
                    div()
                        .id("preview-code-scroll-xy")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .overflow_scrollbar()
                        .child(code_lines)
                        .into_any_element()
                }
            }
            PreviewContent::Directory { entries, .. } => {
                let mut list = v_flex().w_full().p(px(12.));
                if entries.is_empty() {
                    list = list.child(
                        div()
                            .py_3()
                            .text_size(px(12.))
                            .line_height(px(17.))
                            .font_weight(FontWeight::NORMAL)
                            .text_color(muted)
                            .child("Empty folder"),
                    );
                } else {
                    for child in entries {
                        let icon_el = if child.is_dir {
                            Icon::new(IconName::Folder)
                                .size(px(15.))
                                .text_color(pal.folder_icon)
                        } else {
                            Icon::new(IconName::File)
                                .size(px(14.))
                                .text_color(pal.file_icon)
                        };
                        let sz = if child.is_dir {
                            "—".to_string()
                        } else {
                            format_size(child.size)
                        };
                        list = list.child(
                            h_flex()
                                .w_full()
                                .h(px(26.))
                                .gap(px(7.))
                                .items_center()
                                .child(icon_el)
                                .child(
                                    div()
                                        .flex_1()
                                        .overflow_hidden()
                                        .text_ellipsis_middle()
                                        .whitespace_nowrap()
                                        .text_size(px(13.))
                                        .line_height(px(18.))
                                        .font_weight(FontWeight::NORMAL)
                                        .text_color(fg)
                                        .child(child.name.clone()),
                                )
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .line_height(px(18.))
                                        .font_weight(FontWeight::NORMAL)
                                        .font_features(tabular_nums())
                                        .text_color(muted)
                                        .flex_shrink_0()
                                        .child(sz),
                                ),
                        );
                    }
                }
                div()
                    .id("preview-dir-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scrollbar()
                    .child(list)
                    .into_any_element()
            }
            PreviewContent::Dataless => v_flex()
                .flex_1()
                .min_h_0()
                .w_full()
                .p(px(20.))
                .gap(px(6.))
                .items_center()
                .justify_center()
                .child(
                    div()
                        .text_size(px(13.))
                        .line_height(px(18.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(fg)
                        .child("iCloud Placeholder (Not Downloaded)"),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .line_height(px(17.))
                        .font_weight(FontWeight::NORMAL)
                        .text_color(muted)
                        .text_center()
                        .child("Skipped reading content to avoid triggering an automatic iCloud download."),
                )
                .into_any_element(),
            PreviewContent::Binary { kind } => v_flex()
                .flex_1()
                .min_h_0()
                .w_full()
                .p(px(20.))
                .gap(px(6.))
                .items_center()
                .justify_center()
                .child(Icon::new(IconName::File).size(px(22.)).text_color(pal.file_icon))
                .child(
                    div()
                        .text_size(px(13.))
                        .line_height(px(18.))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(fg)
                        .child(kind.clone()),
                )
                .child(
                    div()
                        .text_size(px(12.))
                        .line_height(px(17.))
                        .font_weight(FontWeight::NORMAL)
                        .text_color(muted)
                        .child("Press ⌘Y for macOS Quick Look or ⏎ to open"),
                )
                .into_any_element(),
            PreviewContent::Error(err) => v_flex()
                .flex_1()
                .min_h_0()
                .w_full()
                .p(px(20.))
                .items_center()
                .justify_center()
                .child(
                    div()
                        .text_size(px(12.))
                        .line_height(px(17.))
                        .font_weight(FontWeight::NORMAL)
                        .text_color(muted)
                        .child(err.clone()),
                )
                .into_any_element(),
        };

        let size_display = if data.is_dir {
            "—".to_string()
        } else {
            format!("{} ({} B)", format_size(data.size), format_number(data.size as usize))
        };
        let compact_meta = if data.is_dir {
            format!("Modified {} · {}", format_timestamp(data.mtime), data.mode_str)
        } else {
            format!(
                "{} · {} · {}",
                format_size(data.size),
                format_timestamp(data.mtime),
                data.mode_str
            )
        };

        let meta_row = |id: &'static str,
                        label: &'static str,
                        value: String,
                        is_numeric: bool,
                        is_mono: bool,
                        middle_clip: bool| {
            let tip_value = value.clone();
            h_flex()
                .w_full()
                .gap(px(8.))
                .items_start()
                .child(
                    div()
                        .w(px(80.))
                        .flex_shrink_0()
                        .text_size(px(11.))
                        .line_height(px(16.))
                        .font_weight(FontWeight::NORMAL)
                        .text_color(muted)
                        .child(label),
                )
                .child(
                    div()
                        .id(id)
                        .flex_1()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .when(middle_clip, |el| {
                            el.text_ellipsis_middle().tooltip(move |window, cx| {
                                Tooltip::new(tip_value.clone()).build(window, cx)
                            })
                        })
                        .when(!middle_clip, |el| el.text_ellipsis())
                        .when(is_mono, |el| {
                            el.font_family("Menlo")
                                .text_size(px(11.))
                                .line_height(px(16.))
                        })
                        .when(!is_mono, |el| {
                            el.text_size(px(12.)).line_height(px(16.))
                        })
                        .font_weight(FontWeight::NORMAL)
                        .when(is_numeric, |el| el.font_features(tabular_nums()))
                        .text_color(fg)
                        .child(value),
                )
        };

        let neutral_action = |id: &'static str, label: &'static str| {
            div()
                .id(id)
                .test_support()
                .role(Role::Button)
                .aria_label(label)
                .h(px(24.))
                .px(px(8.))
                .rounded(px(6.))
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .bg(pal.badge_bg)
                .hover(move |s| s.bg(sec_hover))
                .active(move |s| s.bg(sec_active))
                .text_size(px(12.))
                .line_height(px(16.))
                .font_weight(FontWeight::NORMAL)
                .text_color(fg)
                .child(label)
        };

        let preview_title_tip = data.filename.clone();
        v_flex()
            .id("preview-pane")
            .size_full()
            .bg(bg)
            .border_l_1()
            .border_color(border)
            // Preview Header (40px)
            .child(
                h_flex()
                    .w_full()
                    .h(px(40.))
                    .px(px(14.))
                    .gap(px(8.))
                    .items_center()
                    .flex_shrink_0()
                    .bg(bar_bg)
                    .border_b_1()
                    .border_color(border)
                    .child(header_icon)
                    .child(
                        div()
                            .id("preview-header-title")
                            .flex_1()
                            .overflow_hidden()
                            .text_ellipsis_middle()
                            .whitespace_nowrap()
                            .text_size(px(14.))
                            .line_height(px(20.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(fg)
                            .tooltip(move |window, cx| {
                                Tooltip::new(preview_title_tip.clone()).build(window, cx)
                            })
                            .child(data.filename.clone()),
                    )
                    .child(
                        div()
                            .h(px(18.))
                            .px(px(5.))
                            .rounded(px(4.))
                            .bg(pal.badge_bg)
                            .flex()
                            .items_center()
                            .text_size(px(10.))
                            .line_height(px(14.))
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
            // Format Controls Bar (32px: PDF page nav, Zoom Fit/100%/+/-, Code size/Wrap, Info toggle)
            .when(!info_always_open, |pane| {
                pane.child(
                    h_flex()
                        .w_full()
                        .h(px(32.))
                        .px(px(10.))
                        .items_center()
                        .justify_between()
                        .flex_shrink_0()
                        .bg(bg)
                        .border_b_1()
                        .border_color(border)
                        .child(controls_left)
                        .child(controls_right),
                )
            })
            // Full-Space Preview Stage (takes 100% of remaining vertical & horizontal space!)
            .child(stage)
            // Collapsible Full Metadata Drawer OR sleek 26px single-line metadata summary
            .child(if show_full_info {
                v_flex()
                    .w_full()
                    .flex_shrink_0()
                    .px(px(14.))
                    .py(px(10.))
                    .gap(px(5.))
                    .bg(bg)
                    .border_t_1()
                    .border_color(border)
                    .child(meta_row("meta-size", "Size", size_display, true, false, false))
                    .child(meta_row("meta-mtime", "Modified", format_timestamp(data.mtime), true, false, false))
                    .child(meta_row("meta-ctime", "Created", format_timestamp(data.ctime), true, false, false))
                    .child(meta_row("meta-mode", "Permissions", data.mode_str.clone(), false, true, false))
                    .child(meta_row("meta-loc", "Location", data.dir_path.clone(), false, false, true))
                    .when(data.symlink_target.is_some(), |el| {
                        el.child(meta_row(
                            "meta-target",
                            "Target",
                            data.symlink_target.clone().unwrap_or_default(),
                            false,
                            false,
                            true,
                        ))
                    })
                    .into_any_element()
            } else {
                h_flex()
                    .w_full()
                    .h(px(26.))
                    .px(px(14.))
                    .flex_shrink_0()
                    .items_center()
                    .justify_between()
                    .bg(bg)
                    .border_t_1()
                    .border_color(border)
                    .text_size(px(11.))
                    .line_height(px(15.))
                    .font_weight(FontWeight::NORMAL)
                    .font_features(tabular_nums())
                    .text_color(muted)
                    .child(compact_meta)
                    .into_any_element()
            })
            // Quick Action Footer (40px): solid macOS blue Open + uniform neutral actions
            .child(
                h_flex()
                    .w_full()
                    .h(px(40.))
                    .px(px(14.))
                    .gap(px(6.))
                    .items_center()
                    .bg(bar_bg)
                    .border_t_1()
                    .border_color(border)
                    .child(
                        div()
                            .id("prev-open")
                            .test_support()
                            .role(Role::Button)
                            .aria_label("Open")
                            .h(px(24.))
                            .px(px(10.))
                            .rounded(px(6.))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .bg(primary)
                            .hover(move |s| s.bg(primary_hover))
                            .active(move |s| s.bg(primary_active))
                            .text_size(px(12.))
                            .line_height(px(16.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(primary_fg)
                            .on_click(cx.listener(|this, _, _, cx| this.open_selected(cx)))
                            .child("Open"),
                    )
                    .child(
                        neutral_action("prev-finder", "Finder")
                            .on_click(cx.listener(|this, _, _, cx| this.reveal_selected(cx))),
                    )
                    .child(
                        neutral_action("prev-ql", "Quick Look")
                            .on_click(cx.listener(|this, _, _, cx| this.quick_look_selected(cx))),
                    )
                    .child(
                        neutral_action("prev-copy", "Copy Path")
                            .on_click(cx.listener(|this, _, _, cx| this.copy_selected_path(cx))),
                    ),
            )
            .into_any_element()
    }
}

fn build_syntax_highlighted_line(
    line: &str,
    lang: CodeLang,
    is_dark: bool,
    pal: crate::theme::GlintPalette,
) -> StyledText {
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
                (TokenKind::Comment, _) => pal.code_comment,
                (TokenKind::Number, true) => hsla(0.09, 0.80, 0.70, 1.0),
                (TokenKind::Number, false) => hsla(0.08, 0.80, 0.40, 1.0),
                (TokenKind::Key, true) => hsla(0.56, 0.78, 0.72, 1.0),
                (TokenKind::Key, false) => hsla(0.58, 0.75, 0.36, 1.0),
                (TokenKind::Attr, true) => hsla(0.14, 0.75, 0.68, 1.0),
                (TokenKind::Attr, false) => hsla(0.10, 0.75, 0.38, 1.0),
            };
            // Keep code uniformly NORMAL weight (per macOS typography spec)
            let style = HighlightStyle {
                color: Some(color),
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
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_responsive_columns(window, cx);

        let theme = cx.theme();
        let is_dark = theme.mode.is_dark();
        let pal = palette(is_dark);
        let bg = theme.background;
        let bar_bg = theme.secondary;
        let popover_bg = theme.popover;
        let accent_bg = theme.accent;
        let border = theme.border;
        let ring = theme.ring;
        let fg = theme.foreground;
        let muted = theme.muted_foreground;
        let primary = theme.primary;
        let sec_active = theme.secondary_active;
        let input_focused = self.input_state.read(cx).focus_handle(cx).is_focused(window);
        let viewport_w: f32 = window.viewport_size().width.into();
        let default_preview_w = (viewport_w * 0.38).clamp(380.0, 680.0);
        let max_preview_w = (viewport_w * 0.72).max(700.0);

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
                pal.live_dot,
                format!("Live · {} indexed", format_number(*total_indexed)),
            ),
            EngineStatus::Error(err) => (gpui::red(), format!("Error: {err}")),
        };

        let result_count_label = if self.last_hits == 1 {
            "1 result".to_string()
        } else {
            format!("{} results", format_number(self.last_hits))
        };
        let latency_label = format!("{:.2} ms", self.last_latency_ms);
        let error_label = self.last_error.as_ref().map(|err| {
            let one_line = err.split_whitespace().collect::<Vec<_>>().join(" ");
            format!("Query error: {one_line}")
        });

        let selected_preview = self.selected_path.clone().unwrap_or_else(|| {
            let hk = self
                .settings
                .global_hotkey
                .map(|h| format!("{} Summon · ", h.display_label()))
                .unwrap_or_default();
            format!("{hk}⌘, Shortcut · ⌘⇧H History · ⌘P Preview · ⏎ Open")
        });

        let search_bounds_slot = Rc::clone(&self.search_bounds);
        let table_bounds_slot = Rc::clone(&self.table_bounds);
        let measured_search = self.search_bounds.get();

        let make_toggle = |id: &'static str,
                           label: &'static str,
                           tip: &'static str,
                           icon: Option<IconName>,
                           active: bool,
                           weight: FontWeight| {
            let text_col = if active {
                pal.active_toggle_fg
            } else {
                muted
            };
            h_flex()
                .id(id)
                .test_support()
                .role(Role::Button)
                .aria_label(label)
                .h(px(26.))
                .px(px(8.))
                .gap(px(5.))
                .rounded(px(6.))
                .items_center()
                .justify_center()
                .cursor_pointer()
                .bg(if active {
                    pal.active_toggle_bg
                } else {
                    rgba(0x00000000).into()
                })
                .hover(move |s| {
                    if active {
                        s.bg(pal.active_toggle_bg)
                    } else {
                        s.bg(pal.hover_row_bg).text_color(fg)
                    }
                })
                .active(move |s| {
                    if active {
                        s.bg(pal.active_toggle_bg.opacity(0.85))
                    } else {
                        s.bg(sec_active).text_color(fg)
                    }
                })
                .tooltip(move |window, cx| Tooltip::new(tip).build(window, cx))
                .text_size(px(12.))
                .line_height(px(16.))
                .font_weight(weight)
                .text_color(text_col)
                .when_some(icon, |el, ic| {
                    el.child(Icon::new(ic).size(px(13.)).text_color(text_col))
                })
                .child(label)
        };

        let make_table = || {
            let slot = Rc::clone(&table_bounds_slot);
            div()
                .relative()
                .size_full()
                .overflow_hidden()
                .child(
                    DataTable::new(&self.table_state)
                        .stripe(false)
                        .bordered(false)
                        .with_size(ComponentSize::Size(px(28.)))
                        .header_row_height(px(26.)),
                )
                .child(
                    canvas(
                        move |bounds, _, _| {
                            slot.set(Some(bounds));
                        },
                        |_, _, _, _| {},
                    )
                    .absolute()
                    .inset_0(),
                )
        };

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
            .on_action(cx.listener(|this, _: &PreviewZoomIn, _, cx| {
                this.preview_zoom_in(cx);
            }))
            .on_action(cx.listener(|this, _: &PreviewZoomOut, _, cx| {
                this.preview_zoom_out(cx);
            }))
            .on_action(cx.listener(|this, _: &PreviewZoomReset, _, cx| {
                this.preview_zoom_reset(cx);
            }))
            .on_action(cx.listener(|this, _: &PreviewPrevPage, _, cx| {
                this.preview_step_pdf_page(-1, cx);
            }))
            .on_action(cx.listener(|this, _: &PreviewNextPage, _, cx| {
                this.preview_step_pdf_page(1, cx);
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
            .on_action(cx.listener(|this, _: &HideWindow, window, cx| {
                if this.settings_open {
                    this.close_settings_modal(window, cx);
                } else {
                    this.hide_window(cx);
                }
            }))
            .on_action(cx.listener(|this, _: &OpenSettings, window, cx| {
                if this.settings_open {
                    this.close_settings_modal(window, cx);
                } else {
                    this.open_settings_modal(cx);
                }
            }))
            .on_action(cx.listener(|this, _: &ClearOrEscape, window, cx| {
                if this.settings_open {
                    if this.recording_hotkey {
                        this.cancel_hotkey_recording(cx);
                    } else {
                        this.close_settings_modal(window, cx);
                    }
                } else if this.history_open {
                    this.history_open = false;
                    this.input_state.update(cx, |s, cx| s.focus(window, cx));
                    cx.notify();
                } else if this.settings.escape_hides_window {
                    this.hide_window(cx);
                } else if !this.last_query.is_empty() {
                    this.last_query.clear();
                    this.history_settle_gen = this.history_settle_gen.wrapping_add(1);
                    this.input_state
                        .update(cx, |s, cx| s.set_value("", window, cx));
                    this.run_search(cx);
                    this.input_state.update(cx, |s, cx| s.focus(window, cx));
                }
            }))
            // --- Top Search & Filter Toolbar (52px, 14px inset, 6px gaps) ---
            .child(
                h_flex()
                    .w_full()
                    .h(px(52.))
                    .px(px(14.))
                    .gap(px(6.))
                    .items_center()
                    .bg(bar_bg)
                    .border_b_1()
                    .border_color(border)
                    // Brand wordmark (15/20 SEMIBOLD)
                    .child(
                        h_flex()
                            .items_center()
                            .gap(px(6.))
                            .pr(px(6.))
                            .child(Icon::new(IconName::Search).size(px(15.)).text_color(primary))
                            .child(
                                div()
                                    .text_size(px(15.))
                                    .line_height(px(20.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(fg)
                                    .child("Glint"),
                            ),
                    )
                    // Primary Search Field (32px height, 8px radius, 16/22 NORMAL, subtle blue focus ring)
                    .child(
                        div()
                            .relative()
                            .flex_1()
                            .h(px(32.))
                            .px(px(10.))
                            .rounded(px(8.))
                            .bg(pal.search_bg)
                            .border_1()
                            .border_color(if input_focused { ring } else { border })
                            .flex()
                            .items_center()
                            .child(
                                div()
                                    .w_full()
                                    .text_size(px(16.))
                                    .line_height(px(22.))
                                    .font_weight(FontWeight::NORMAL)
                                    .child(
                                        Input::new(&self.input_state)
                                            .appearance(false)
                                            .cleanable(true)
                                            .text_size(px(16.))
                                            .line_height(px(22.)),
                                    ),
                            )
                            .child(
                                canvas(
                                    move |bounds, _, _| {
                                        search_bounds_slot.set(Some(bounds));
                                    },
                                    |_, _, _, _| {},
                                )
                                .absolute()
                                .inset_0(),
                            ),
                    )
                    // Search History toggle (12/16 MEDIUM, pale blue when active)
                    .child(
                        make_toggle(
                            "btn-history",
                            "History",
                            "Search History (⌘⇧H or ⌥↓)",
                            Some(IconName::Undo2),
                            self.history_open,
                            FontWeight::MEDIUM,
                        )
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.history_open = !this.history_open;
                            this.history_selected = 0;
                            this.history_scroll.set_offset(point(px(0.), px(0.)));
                            this.input_state.update(cx, |s, cx| s.focus(window, cx));
                            cx.notify();
                        })),
                    )
                    // Match Path toggle (ON by default)
                    .child(
                        make_toggle(
                            "toggle-path",
                            "Path",
                            "Match anywhere in full path",
                            None,
                            self.match_path,
                            FontWeight::MEDIUM,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.match_path = !this.match_path;
                            this.run_search(cx);
                        })),
                    )
                    // Case Sensitive toggle
                    .child(
                        make_toggle(
                            "toggle-case",
                            "Aa",
                            "Case-sensitive matching",
                            None,
                            self.case_sensitive,
                            FontWeight::MEDIUM,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.case_sensitive = !this.case_sensitive;
                            this.run_search(cx);
                        })),
                    )
                    // Scope cycle pill (All / Files / Folders)
                    .child(
                        make_toggle(
                            "toggle-scope",
                            self.scope.label(),
                            "Cycle scope: All / Files / Folders",
                            None,
                            self.scope != ScopeFilter::All,
                            FontWeight::MEDIUM,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.scope = this.scope.next();
                            this.run_search(cx);
                        })),
                    )
                    // Preview Pane toggle (⌥P / ⌘P) with inline `⌥P` hint
                    .child(
                        make_toggle(
                            "btn-preview",
                            "Preview",
                            "Toggle Preview Pane (⌥P or ⌘P)",
                            Some(if self.preview_open {
                                IconName::PanelRightOpen
                            } else {
                                IconName::PanelRight
                            }),
                            self.preview_open,
                            FontWeight::MEDIUM,
                        )
                        .child(
                            div()
                                .ml(px(2.))
                                .text_size(px(10.))
                                .line_height(px(14.))
                                .font_weight(FontWeight::NORMAL)
                                .text_color(if self.preview_open {
                                    pal.active_toggle_fg
                                } else {
                                    muted
                                })
                                .opacity(0.75)
                                .child("⌥P"),
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.toggle_preview(cx);
                        })),
                    )
                    // Subtle divider before secondary utilities
                    .child(div().w(px(1.)).h(px(16.)).mx(px(2.)).bg(border))
                    // Global Shortcut badge & Launcher Settings button (⌘,)
                    .child({
                        let hk_label = self
                            .settings
                            .global_hotkey
                            .map(|h| h.display_label())
                            .unwrap_or_else(|| "Shortcut".to_string());
                        let is_open = self.settings_open;
                        let pill_bg = if is_open {
                            pal.active_toggle_bg
                        } else {
                            pal.search_bg
                        };
                        let pill_border = if is_open { ring } else { border };
                        let pill_fg = if is_open { pal.active_toggle_fg } else { muted };
                        div()
                            .id("btn-shortcut-settings")
                            .test_support()
                            .role(Role::Button)
                            .aria_label("Shortcut Settings")
                            .h(px(26.))
                            .px(px(8.))
                            .rounded(px(6.))
                            .bg(pill_bg)
                            .border_1()
                            .border_color(pill_border)
                            .flex()
                            .items_center()
                            .cursor_pointer()
                            .text_size(px(11.))
                            .line_height(px(15.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(pill_fg)
                            .when(!is_open, move |el| {
                                el.hover(move |s| s.bg(pal.hover_row_bg).text_color(fg))
                                    .active(move |s| s.bg(sec_active).text_color(fg))
                            })
                            .tooltip(|w, cx| {
                                Tooltip::new("Global Shortcut & Launcher Settings (⌘,)").build(w, cx)
                            })
                            .on_click(cx.listener(|this, _, window, cx| {
                                if this.settings_open {
                                    this.close_settings_modal(window, cx);
                                } else {
                                    this.open_settings_modal(cx);
                                }
                            }))
                            .child(hk_label)
                    })
                    // Re-index utility (12/16 NORMAL — visibly secondary)
                    .child(
                        make_toggle(
                            "btn-reindex",
                            "Reindex",
                            "Rebuild full macOS filesystem index",
                            None,
                            false,
                            FontWeight::NORMAL,
                        )
                        .on_click(cx.listener(|this, _, _, _| {
                            this.trigger_reindex();
                        })),
                    )
                    // Dark / Light mode toggle
                    .child(
                        div()
                            .id("btn-theme")
                            .test_support()
                            .role(Role::Button)
                            .aria_label("Toggle Theme")
                            .size(px(26.))
                            .rounded(px(6.))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .text_color(muted)
                            .hover(move |s| s.bg(pal.hover_row_bg).text_color(fg))
                            .active(move |s| s.bg(sec_active).text_color(fg))
                            .tooltip(move |window, cx| {
                                Tooltip::new(if is_dark {
                                    "Switch to Light Mode"
                                } else {
                                    "Switch to Dark Mode"
                                })
                                .build(window, cx)
                            })
                            .on_click(cx.listener(move |this, _, window, cx| {
                                let next = if is_dark {
                                    ThemeMode::Light
                                } else {
                                    ThemeMode::Dark
                                };
                                Theme::change(next, Some(window), cx);
                                apply_glint_theme(cx);
                                this.input_state.update(cx, |s, cx| s.focus(window, cx));
                            }))
                            .child(
                                Icon::new(if is_dark { IconName::Sun } else { IconName::Moon })
                                    .size(px(14.)),
                            ),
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
                                    div().size_full().overflow_hidden().child(make_table()),
                                ),
                            )
                            .child(
                                resizable_panel()
                                    .size(px(default_preview_w))
                                    .size_range(px(300.)..px(max_preview_w))
                                    .child(preview_el),
                            )
                            .into_any_element()
                    } else {
                        div()
                            .size_full()
                            .overflow_hidden()
                            .child(make_table())
                            .into_any_element()
                    })
                    .when(self.history_open, |parent| {
                        let header_title = if is_filtered_history {
                            format!("Matching History ({})", history_items.len())
                        } else {
                            format!("Recent Searches ({history_count})")
                        };
                        let (pop_left, pop_width) = match measured_search {
                            Some(b) => (b.origin.x, b.size.width.min(px(620.)).max(px(360.))),
                            None => (px(78.), px(580.)),
                        };

                        let mut list = v_flex().w_full().py(px(4.));
                        if history_items.is_empty() {
                            list = list.child(
                                div()
                                    .px(px(12.))
                                    .py(px(16.))
                                    .text_size(px(13.))
                                    .line_height(px(18.))
                                    .font_weight(FontWeight::NORMAL)
                                    .text_color(muted)
                                    .child(if history_count == 0 {
                                        "No search history yet. Searches save when you press Enter or pause typing."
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
                                let mut badges = h_flex().items_center().gap(px(4.)).flex_shrink_0();
                                let make_badge = |text: &'static str| {
                                    div()
                                        .h(px(18.))
                                        .px(px(5.))
                                        .rounded(px(4.))
                                        .bg(pal.badge_bg)
                                        .flex()
                                        .items_center()
                                        .text_size(px(10.))
                                        .line_height(px(14.))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(muted)
                                        .child(text)
                                };
                                if !entry.match_path {
                                    badges = badges.child(make_badge("Name"));
                                }
                                if entry.case_sensitive {
                                    badges = badges.child(make_badge("Aa"));
                                }
                                if entry.scope != "all" {
                                    badges = badges
                                        .child(make_badge(ScopeFilter::from_key(&entry.scope).label()));
                                }
                                if entry.use_count > 1 {
                                    badges = badges.child(
                                        div()
                                            .pl(px(2.))
                                            .text_size(px(11.))
                                            .line_height(px(15.))
                                            .font_weight(FontWeight::NORMAL)
                                            .font_features(tabular_nums())
                                            .text_color(muted)
                                            .child(format!("×{}", entry.use_count)),
                                    );
                                }

                                list = list.child(
                                    h_flex()
                                        .id(("history-row", row_idx))
                                        .h(px(34.))
                                        .mx(px(4.))
                                        .px(px(8.))
                                        .rounded(px(6.))
                                        .gap(px(8.))
                                        .items_center()
                                        .cursor_pointer()
                                        .bg(if is_sel {
                                            accent_bg
                                        } else {
                                            rgba(0x00000000).into()
                                        })
                                        .hover(move |s| {
                                            if is_sel {
                                                s.bg(accent_bg)
                                            } else {
                                                s.bg(pal.hover_row_bg)
                                            }
                                        })
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.apply_history_entry(&entry_for_click, window, cx);
                                        }))
                                        .child(
                                            Icon::new(IconName::Search)
                                                .size(px(13.))
                                                .text_color(if is_sel {
                                                    pal.active_toggle_fg
                                                } else {
                                                    muted
                                                }),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .overflow_hidden()
                                                .text_ellipsis()
                                                .whitespace_nowrap()
                                                .text_size(px(13.))
                                                .line_height(px(18.))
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
                                                .text_size(px(11.))
                                                .line_height(px(15.))
                                                .font_weight(FontWeight::NORMAL)
                                                .font_features(tabular_nums())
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
                                .left(pop_left)
                                .w(pop_width)
                                .popover_style(cx)
                                .bg(popover_bg)
                                .rounded(px(12.))
                                .overflow_hidden()
                                // Popover header (36px)
                                .child(
                                    h_flex()
                                        .w_full()
                                        .h(px(36.))
                                        .px(px(12.))
                                        .items_center()
                                        .justify_between()
                                        .border_b_1()
                                        .border_color(border)
                                        .child(
                                            h_flex()
                                                .items_center()
                                                .gap(px(8.))
                                                .child(
                                                    div()
                                                        .text_size(px(13.))
                                                        .line_height(px(18.))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(fg)
                                                        .child(header_title),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(11.))
                                                        .line_height(px(15.))
                                                        .font_weight(FontWeight::NORMAL)
                                                        .text_color(muted)
                                                        .child("⌥↑↓ navigate · ⏎ apply · Esc close"),
                                                ),
                                        )
                                        .when(history_count > 0, |hdr| {
                                            hdr.child(
                                                div()
                                                    .id("btn-clear-history")
                                                    .test_support()
                                                    .role(Role::Button)
                                                    .aria_label("Clear All")
                                                    .px(px(6.))
                                                    .py(px(2.))
                                                    .rounded(px(4.))
                                                    .cursor_pointer()
                                                    .hover(move |s| s.bg(pal.hover_row_bg).text_color(fg))
                                                    .text_size(px(12.))
                                                    .line_height(px(16.))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(muted)
                                                    .on_click(cx.listener(|this, _, _, cx| {
                                                        this.history.clear();
                                                        this.history_selected = 0;
                                                        cx.notify();
                                                    }))
                                                    .child("Clear All"),
                                            )
                                        }),
                                )
                                // Max 8 visible rows (8 * 34 + 8 = 280px) with tracked keyboard scroll + vertical scrollbar
                                .child(
                                    div()
                                        .relative()
                                        .w_full()
                                        .max_h(px(280.))
                                        .child(
                                            div()
                                                .id("history-list-scroll")
                                                .w_full()
                                                .max_h(px(280.))
                                                .overflow_y_scroll()
                                                .track_scroll(&self.history_scroll)
                                                .child(list),
                                        )
                                        .child(Scrollbar::vertical(&self.history_scroll)),
                                ),
                        )
                    }),
            )
            // --- Compact Bottom Status Bar (24px, 6px dot, 11/15 tabular numerals) ---
            .child(
                h_flex()
                    .w_full()
                    .h(px(24.))
                    .px(px(14.))
                    .gap(px(12.))
                    .items_center()
                    .justify_between()
                    .bg(bar_bg)
                    .border_t_1()
                    .border_color(border)
                    .text_size(px(11.))
                    .line_height(px(15.))
                    .font_weight(FontWeight::NORMAL)
                    .text_color(muted)
                    .child(
                        h_flex()
                            .items_center()
                            .gap(px(6.))
                            .flex_shrink_0()
                            .font_features(tabular_nums())
                            .child(div().size(px(6.)).rounded_full().bg(dot_color))
                            .child(status_text)
                            .child("·")
                            .when_some(error_label, |el, msg| {
                                el.child(
                                    div()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(gpui::red())
                                        .child(msg),
                                )
                            })
                            .when(self.last_error.is_none(), |el| {
                                el.child(
                                    div()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(fg)
                                        .child(result_count_label),
                                )
                                .child("·")
                                .child(latency_label)
                            }),
                    )
                    .child(
                        div()
                            .flex_1()
                            .text_right()
                            .overflow_hidden()
                            .text_ellipsis_middle()
                            .whitespace_nowrap()
                            .child(selected_preview),
                    ),
            )
            // --- Global Shortcut & Launcher Settings Modal ---
            .when(self.settings_open, |root| {
                root.child(self.render_settings_modal(cx))
            })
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
                        g.notify_ui();
                    }
                    release_unused_memory();
                    log_trace_stats("startup-mmap", Some(&live));
                    Some((live, Some(start_ev)))
                }
                _ => None,
            }
        } else {
            None
        };

        // 1.0s FSEvents coalescing halves idle kernel wakeups while keeping live search <1s fresh.
        let (live, watcher) = match loaded_live {
            Some((live, since_ev)) => {
                let watcher = FsEventWatcher::start(root, since_ev, 1.0, true).ok();
                (live, watcher)
            }
            None => {
                // First run or volume UUID mismatch: start FSEvents BEFORE walking so zero events are missed!
                let start_ev = current_event_id();
                let watcher = FsEventWatcher::start(root, Some(start_ev), 1.0, true).ok();
                {
                    let mut g = backend.lock().unwrap();
                    g.status = EngineStatus::Loading("Indexing macOS filesystem…".to_string());
                    g.notify_ui();
                }
                match walk::scan_root(b"/", 8) {
                    Ok(w) => {
                        let meta = SnapshotBuildMeta {
                            fsevent_id: start_ev,
                            generation: 1,
                            volume_uuid: current_uuid,
                        };
                        let write_res = write_walk_to_snapshot_atomic(&db_path, &w, meta);
                        drop(w);
                        release_unused_memory();
                        if let Err(e) = write_res {
                            let mut g = backend.lock().unwrap();
                            g.status = EngineStatus::Error(format!("save index: {e}"));
                            g.notify_ui();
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
                                    g.notify_ui();
                                }
                                log_trace_stats("startup-walk", Some(&live));
                                (live, watcher)
                            }
                            Err(e) => {
                                let mut g = backend.lock().unwrap();
                                g.status = EngineStatus::Error(format!("open index: {e}"));
                                g.notify_ui();
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        let mut g = backend.lock().unwrap();
                        g.status = EngineStatus::Error(format!("scan /: {e}"));
                        g.notify_ui();
                        return;
                    }
                }
            }
        };

        // 2. Live FSEvents consumer loop + background compaction
        if let Some(watcher) = watcher {
            let glint_cache_prefix = {
                let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
                format!("{home}/.cache/glint")
            };
            let rx = watcher.receiver();
            let mut last_pressure_relief = Instant::now();
            let mut first_catchup_relieved = false;
            while let Ok(mut batch) = rx.recv() {
                // Drain any immediately queued batches into one coalesced batch to avoid redundant work.
                while let Ok(more) = rx.try_recv() {
                    batch.dirty_files.extend(more.dirty_files);
                    batch.dirty_dirs.extend(more.dirty_dirs);
                    batch.must_rescan_roots.extend(more.must_rescan_roots);
                    batch.full_rescan_needed |= more.full_rescan_needed;
                    if more.max_event_id > batch.max_event_id {
                        batch.max_event_id = more.max_event_id;
                    }
                }
                let batch_size = batch.dirty_files.len()
                    + batch.dirty_dirs.len()
                    + batch.must_rescan_roots.len();
                let only_glint_cache = !batch.full_rescan_needed
                    && batch
                        .must_rescan_roots
                        .iter()
                        .all(|p| p.starts_with(&glint_cache_prefix))
                    && batch
                        .dirty_files
                        .iter()
                        .all(|p| p.starts_with(&glint_cache_prefix))
                    && batch
                        .dirty_dirs
                        .iter()
                        .all(|p| p.starts_with(&glint_cache_prefix));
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
                        if !only_glint_cache {
                            g.needs_ui_refresh = true;
                            g.notify_ui();
                        }
                    }
                    if (!first_catchup_relieved && batch_size >= 8)
                        || (batch_size >= 128 && last_pressure_relief.elapsed() >= Duration::from_secs(30))
                    {
                        first_catchup_relieved = true;
                        last_pressure_relief = Instant::now();
                        release_unused_memory();
                    }
                    if live.needs_full_rescan() {
                        run_full_reindex(&backend);
                        // Drain any stale queued batches already covered by the fresh walk watermark.
                        let fresh_ev = live.last_fsevent_id();
                        while let Ok(stale) = rx.try_recv() {
                            if stale.max_event_id > fresh_ev && !stale.full_rescan_needed {
                                let _ = live.apply_fsevent_batch(&stale);
                            }
                        }
                    } else if live.needs_compaction() {
                        if let Ok(new_snap) = live.compact_to_disk(&db_path) {
                            let mut g = backend.lock().unwrap();
                            g.status = EngineStatus::Live {
                                total_indexed: new_snap.num_entries(),
                            };
                            g.needs_ui_refresh = true;
                            g.notify_ui();
                            log_trace_stats("compact", Some(&live));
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
        g.notify_ui();
    }
    if let Ok(w) = walk::scan_root(b"/", 8) {
        let meta = SnapshotBuildMeta {
            fsevent_id: start_ev,
            generation: 1,
            volume_uuid: uuid,
        };
        let wrote_ok = write_walk_to_snapshot_atomic(&db_path, &w, meta).is_ok();
        drop(w);
        release_unused_memory();
        if wrote_ok {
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
                g.notify_ui();
                log_trace_stats("reindex", g.live.as_deref());
            }
        }
    }
}

// --- Formatting & Highlight Helpers ---

fn build_highlighted_text(
    text: &str,
    spans: &[HighlightSpan],
    fg: Hsla,
    bg: Option<Hsla>,
    weight: FontWeight,
) -> StyledText {
    if spans.is_empty() || text.is_empty() {
        return StyledText::new(text.to_string());
    }
    let style = HighlightStyle {
        color: Some(fg),
        background_color: bg,
        font_weight: Some(weight),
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
    let (ui_wake_tx, ui_wake_rx) = async_channel::bounded::<()>(1);
    let backend = Arc::new(Mutex::new(SharedBackend {
        live: None,
        status: EngineStatus::Loading("Opening index…".to_string()),
        needs_ui_refresh: false,
        reindexing: Arc::new(AtomicBool::new(false)),
        ui_wake_tx,
    }));
    spawn_backend_driver(Arc::clone(&backend));

    // Start in macOS Accessory policy (`WindowingRequest::Headless`) so Glint NEVER flashes
    // a Dock icon or enters `⌘Tab` / running-apps taskbar, just like Spotlight/Raycast.
    let mut app = gpui_kit::application().with_assets(Assets);
    if !macos::is_driver_mode() {
        app = app.with_windowing(WindowingRequest::Headless);
    }

    app.run(move |cx| {
        if !macos::is_driver_mode() {
            cx.set_activation_policy(ActivationPolicy::Accessory);
        }
        gpui_kit::init(cx);
        apply_glint_theme(cx);

        let settings = AppSettings::load_default();
        let (mac_rx, initial_hotkey_err) = macos::init_macos_integration(settings.global_hotkey);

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
                MenuItem::action("Shortcut & Launcher Settings…", OpenSettings),
                MenuItem::action("Search History…", ToggleHistory),
                MenuItem::action("Toggle Preview Pane", TogglePreview),
                MenuItem::separator(),
                MenuItem::action("Hide Glint", HideWindow),
                MenuItem::action("Quit Glint", Quit),
            ],
            disabled: false,
        }]);

        cx.bind_keys([
            KeyBinding::new("cmd-q", Quit, None),
            KeyBinding::new("cmd-w", HideWindow, Some("GlintApp")),
            KeyBinding::new("cmd-,", OpenSettings, Some("GlintApp")),
            KeyBinding::new("cmd-f", FocusSearch, Some("GlintApp")),
            KeyBinding::new("tab", ToggleFocus, Some("GlintApp")),
            KeyBinding::new("cmd-shift-h", ToggleHistory, Some("GlintApp")),
            KeyBinding::new("cmd-p", TogglePreview, Some("GlintApp")),
            KeyBinding::new("alt-p", TogglePreview, Some("GlintApp")),
            KeyBinding::new("cmd-=", PreviewZoomIn, Some("GlintApp")),
            KeyBinding::new("cmd-+", PreviewZoomIn, Some("GlintApp")),
            KeyBinding::new("cmd--", PreviewZoomOut, Some("GlintApp")),
            KeyBinding::new("cmd-0", PreviewZoomReset, Some("GlintApp")),
            KeyBinding::new("cmd-[", PreviewPrevPage, Some("GlintApp")),
            KeyBinding::new("cmd-]", PreviewNextPage, Some("GlintApp")),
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
        let wake_rx_for_win = ui_wake_rx.clone();
        let mac_rx_for_win = mac_rx.clone();
        gpui_kit::open_window(window_options, cx, move |window, cx| {
            window.set_window_title("Glint");
            if !macos::is_driver_mode() {
                // Clicking red close button hides Glint completely while keeping the
                // live 13M+ FSEvents index warm; use ⌘Q or Menu Bar → Quit to exit.
                window.on_window_should_close(cx, |_, _| {
                    macos::hide_to_menubar();
                    false
                });
            }
            cx.new(|cx| {
                GlintApp::new(
                    Arc::clone(&backend_for_win),
                    wake_rx_for_win.clone(),
                    mac_rx_for_win.clone(),
                    settings,
                    initial_hotkey_err,
                    window,
                    cx,
                )
            })
        })
        .detach_and_log_err(cx);

        if !macos::is_driver_mode() {
            cx.set_activation_policy(ActivationPolicy::Accessory);
            macos::enforce_accessory_and_launcher_windows();
            macos::show_and_focus();
        } else {
            cx.activate(true);
        }
    });
}
