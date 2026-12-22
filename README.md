# Glint

A lightning-fast, low-memory, Everything-Search-compatible macOS file search engine and native Metal-accelerated GPUI desktop app written in Rust.

## Features

- **Everything Search semantics (`Match Path` ON by default):** space-separated `AND` terms match anywhere across the full path — plus `|` (`OR`), `!` (`NOT`), `< >` grouping (with literal `(` and `)`), `"..."` literal phrases, slash anchoring (`Contents/Resources`, `/prefix`, `suffix/`, `a/**/b`), and filters (`file:`, `folder:`, `ext:`, `size:`, `dm:`, `dc:`, `in:`, `parent:`, `regex:`, `case:`, `nocase:`, `path:`, `nopath:`).
- **Zero-copy `GLT1` v2 `mmap` snapshot:** 16 KiB-aligned columnar format (~53 B/entry on real macOS corpora) opening in **~2 ms** with full deep structural validation and private `0600` atomic publication.
- **64-plane bit-sliced SIMD filter + Leaf-Bitmap & Direct CSR executor:** sub-millisecond to single-digit-millisecond search and Parallel Top-K sorting across **13M–30M+ files**, with `< 0.2 ms` viewport paging and Unicode-accurate UTF-16 highlight spans.
- **Live macOS `FSEvents` + Delta Overlay:** native `CoreServices` `FSEventStream` with volume UUID verification, firmlink-safe `getattrlistbulk(2)` single-directory reconciliation, two-way merged total-order paging, and atomic background compaction.
- **Native Rust GPU Desktop UI (`glint-app`):** built on [`gpui-kit`](https://github.com/longbridge/gpui-kit) — runs as a true macOS **Menu Bar Accessory launcher** (never in the Dock or `⌘Tab`, pops over any active Space/full-screen app, and auto-dismisses cleanly on `Esc`, clicking outside, or opening a file) with a customizable **Global Shortcut Recorder (`⌘,`)**, 120 FPS virtualized data table, persistent **Search History**, resizable **Built-in Preview Pane** (native high-DPI multi-page PDFs, images, syntax-highlighted code, Quick Look, folders), Finder reveal, and light/dark themes.

## Workspace Layout

```text
crates/
├── glint-core   # Core engine: getattrlistbulk walker, GLT1 mmap snapshot, SIMD bit-sliced search, live FSEvents overlay
├── glint-cli    # CLI indexer, live search, and 14M / 30M benchmark runner
└── glint-app    # Native GPUI desktop application (gpui-kit)
```

## Benchmarks (Apple Silicon, 13.6M real macOS files)

| Query / Operation | Hits | Latency (warm) |
|---|---:|---:|
| `mmap` cold open (trusted) | 13,610,694 | **2.1 ms** |
| `"ScanSnap Online"` | 752 | **0.28 ms** |
| `e` (`PathAsc`) | 13,609,787 | **0.42 ms** |
| `Library` (`NameAsc`, `LiveIndex`) | 3,489,394 | **0.77 ms** |
| `Library` (`SizeDesc`, `LiveIndex` Top-K) | 3,489,394 | **6.35 ms** |
| `Contents/Resources` | 499,849 | **1.43 ms** |
| Live typing (`scansn` → `scansnap`) | 14,964 | **0.20–0.23 ms** |
| 100-row viewport page + UTF-16 highlights | 100 | **0.03–0.16 ms** |

## Quick Start

```bash
# Run the full test suite (10,000-query differential oracle + live FSEvents overlay + corruption tests)
MallocScribble=1 cargo test --release -p glint-core -p glint-cli

# Launch the native GPUI desktop app
cargo run --release -p glint-app

# Or package and install /Applications/Glint.app (menu bar app with ⌃⌥⌘Space global hotkey)
./scripts/bundle-macos.sh --install

# Or use the CLI directly
cargo build --release -p glint-cli
./target/release/glint-cli index / ~/.cache/glint/index.glt
./target/release/glint-cli search ~/.cache/glint/index.glt "Contents/Resources .nib"
```

## Keyboard Shortcuts (`glint-app`)

| Shortcut | Action |
|---|---|
| `⌃⌥⌘Space` *(global, customizable)* | Summon or dismiss Glint from any macOS app or Space (rebind live via `⌘,` or toolbar shortcut badge) |
| `⌘,` | Open Global Shortcut & Launcher Settings (interactive shortcut recorder, presets, auto-hide & Esc toggles) |
| `⌘W` | Hide Glint completely (keeps live index running in menu bar) |
| `⌘F` | Focus search bar |
| `⌘⇧H` | Toggle Search History dropdown |
| `⌘P` / `⌥P` | Toggle resizable built-in Preview Pane (high-DPI multi-page PDF, images, code, folders) |
| `⌘+` / `⌘-` / `⌘0` | Zoom in / zoom out / Fit (or adjust code font size) in Preview Pane |
| `⌘[` / `⌘]` | Previous / next page for multi-page PDFs in Preview Pane |
| `⌥↑` / `⌥↓` *(or `⌃P` / `⌃N`)* | Open & navigate Search History (`⏎` to apply) |
| `Tab` | Switch focus between search bar and results table |
| `⏎` / `⌘O` / Double-click | Open selected file or folder |
| `⌘R` | Reveal selected item in Finder |
| `⌘⇧C` | Copy full path to clipboard |
| `⌘Y` | Quick Look preview |
| `Esc` | Close modal/history, or immediately hide Glint (configurable in `⌘,` Settings) |
| `⌘Q` | Quit Glint |

## Permissions (macOS)

To index your entire Mac (including `~/Library`, `~/Documents`, and `~/Desktop`), grant **Full Disk Access** to Glint (or your terminal when running via CLI) in **System Settings → Privacy & Security → Full Disk Access**.

## License

[MIT](LICENSE)
