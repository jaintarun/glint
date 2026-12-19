//! Fast, async-safe file preview loader and lightweight syntax highlighter for Glint.
//!
//! Supports:
//! - Native GPU image previews (PNG, JPEG, GIF, WebP, BMP, ICO) with zero-decode dimension sniff
//! - Universal macOS QuickLook thumbnails (PDF, HEIC, MP4/MOV, Office/iWork, Fonts, PSD, ICNS, SVG)
//!   cached privately in `~/.cache/glint/thumbs/`
//! - Syntax-highlighted text & source code (up to 64 KiB / 240 lines) with line numbers
//! - Folder child previews (folders-first, capped for instant latency)
//! - macOS iCloud `SF_DATALESS` detection (never triggers unwanted cloud downloads!)

use std::ffi::CString;
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use gpui_kit::gpui::RenderImage;

const MAX_TEXT_READ_BYTES: usize = 64 * 1024;
const MAX_TEXT_LINES: usize = 240;
const MAX_DIR_SCAN: usize = 500;
const MAX_DIR_SHOW: usize = 30;
const SF_DATALESS: u32 = 0x4000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodeLang {
    Rust,
    JsTs,
    Python,
    Swift,
    CStyle,
    Json,
    Toml,
    Yaml,
    Markdown,
    Shell,
    Plain,
}

impl CodeLang {
    pub fn label(self) -> &'static str {
        match self {
            CodeLang::Rust => "Rust",
            CodeLang::JsTs => "JS/TS",
            CodeLang::Python => "Python",
            CodeLang::Swift => "Swift",
            CodeLang::CStyle => "C/C++/Go",
            CodeLang::Json => "JSON",
            CodeLang::Toml => "TOML",
            CodeLang::Yaml => "YAML",
            CodeLang::Markdown => "Markdown",
            CodeLang::Shell => "Shell",
            CodeLang::Plain => "Text",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Keyword,
    String,
    Comment,
    Number,
    Key,
    Attr,
}

#[derive(Clone, Debug)]
pub struct DirChildPreview {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
}

#[derive(Clone)]
pub enum PreviewContent {
    Text {
        lines: Vec<String>,
        lang: CodeLang,
        truncated: bool,
    },
    Image {
        image: Arc<RenderImage>,
        dimensions: Option<(u32, u32)>,
        is_quicklook_thumb: bool,
    },
    Pdf {
        image: Arc<RenderImage>,
        page: usize,
        total_pages: usize,
        point_dims: (f32, f32),
    },
    Directory {
        total_items: usize,
        capped: bool,
        entries: Vec<DirChildPreview>,
    },
    Dataless,
    Binary {
        kind: String,
    },
    Error(String),
}

impl fmt::Debug for PreviewContent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PreviewContent::Text { lines, lang, truncated } => f
                .debug_struct("Text")
                .field("lines", &lines.len())
                .field("lang", lang)
                .field("truncated", truncated)
                .finish(),
            PreviewContent::Image { dimensions, is_quicklook_thumb, .. } => f
                .debug_struct("Image")
                .field("dimensions", dimensions)
                .field("is_quicklook_thumb", is_quicklook_thumb)
                .finish(),
            PreviewContent::Pdf { page, total_pages, point_dims, .. } => f
                .debug_struct("Pdf")
                .field("page", page)
                .field("total_pages", total_pages)
                .field("point_dims", point_dims)
                .finish(),
            PreviewContent::Directory { total_items, capped, entries } => f
                .debug_struct("Directory")
                .field("total_items", total_items)
                .field("capped", capped)
                .field("entries", &entries.len())
                .finish(),
            PreviewContent::Dataless => write!(f, "Dataless"),
            PreviewContent::Binary { kind } => f.debug_struct("Binary").field("kind", kind).finish(),
            PreviewContent::Error(e) => f.debug_tuple("Error").field(e).finish(),
        }
    }
}

impl PreviewContent {
    pub fn render_image(&self) -> Option<Arc<RenderImage>> {
        match self {
            PreviewContent::Pdf { image, .. } | PreviewContent::Image { image, .. } => {
                Some(Arc::clone(image))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PreviewData {
    pub path: String,
    pub filename: String,
    pub dir_path: String,
    pub badge: String,
    pub is_dir: bool,
    pub symlink_target: Option<String>,
    pub size: u64,
    pub mtime: i64,
    pub ctime: i64,
    pub mode_str: String,
    pub content: PreviewContent,
}

#[cfg(test)]
pub fn load_preview(path_str: &str) -> PreviewData {
    load_preview_with_page(path_str, 1)
}

pub fn load_preview_with_page(path_str: &str, pdf_page: usize) -> PreviewData {
    let path = Path::new(path_str);
    let filename = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path_str.to_string());
    let dir_path = path
        .parent()
        .map(|p| {
            let s = p.to_string_lossy();
            if s.is_empty() { "/".to_string() } else { s.into_owned() }
        })
        .unwrap_or_else(|| "/".to_string());

    let ext_lower = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    let Some(st) = lstat_path(path) else {
        return PreviewData {
            path: path_str.to_string(),
            filename,
            dir_path,
            badge: "UNAVAILABLE".to_string(),
            is_dir: false,
            symlink_target: None,
            size: 0,
            mtime: 0,
            ctime: 0,
            mode_str: "---------".to_string(),
            content: PreviewContent::Error("File no longer exists or cannot be accessed.".to_string()),
        };
    };

    let file_type = st.st_mode & libc::S_IFMT;
    let is_dir = file_type == libc::S_IFDIR;
    let is_symlink = file_type == libc::S_IFLNK;
    let is_reg = file_type == libc::S_IFREG;
    let size = st.st_size.max(0) as u64;
    let mtime = st.st_mtime as i64;
    #[cfg(target_os = "macos")]
    let ctime = st.st_birthtime as i64;
    #[cfg(not(target_os = "macos"))]
    let ctime = st.st_ctime as i64;
    let mode_str = format_unix_mode(st.st_mode as u32);
    let symlink_target = if is_symlink {
        fs::read_link(path).ok().map(|p| p.to_string_lossy().into_owned())
    } else {
        None
    };

    let badge = if is_dir {
        if ext_lower == "app" {
            "APP".to_string()
        } else {
            "FOLDER".to_string()
        }
    } else if is_symlink {
        "SYMLINK".to_string()
    } else if !ext_lower.is_empty() {
        ext_lower.to_ascii_uppercase()
    } else {
        "FILE".to_string()
    };

    // Guard against iCloud dataless files so preview never triggers multi-GB downloads!
    #[cfg(target_os = "macos")]
    if (st.st_flags & SF_DATALESS) != 0 {
        return PreviewData {
            path: path_str.to_string(),
            filename,
            dir_path,
            badge,
            is_dir,
            symlink_target,
            size,
            mtime,
            ctime,
            mode_str,
            content: PreviewContent::Dataless,
        };
    }

    let content = if is_dir {
        load_dir_preview(path)
    } else if is_symlink {
        PreviewContent::Binary {
            kind: match &symlink_target {
                Some(t) => format!("Symbolic link → {t}"),
                None => "Symbolic link".to_string(),
            },
        }
    } else if !is_reg {
        PreviewContent::Binary {
            kind: "Special filesystem object".to_string(),
        }
    } else if ext_lower == "pdf" {
        if let Some(pdf_content) = render_pdf_page(path, pdf_page.max(1)) {
            pdf_content
        } else if let Some((thumb_path, dims)) = generate_quicklook_thumbnail(path, mtime, size) {
            if let Some((img, dec_dims)) = decode_file_to_render_image(&thumb_path) {
                PreviewContent::Image {
                    image: img,
                    dimensions: dims.or(Some(dec_dims)),
                    is_quicklook_thumb: true,
                }
            } else {
                PreviewContent::Binary {
                    kind: "PDF document".to_string(),
                }
            }
        } else {
            PreviewContent::Binary {
                kind: "PDF document".to_string(),
            }
        }
    } else if is_direct_gpu_image(&ext_lower) {
        let sniffed = sniff_image_dimensions(path, &ext_lower);
        if let Some((img, dec_dims)) = decode_file_to_render_image(path) {
            PreviewContent::Image {
                image: img,
                dimensions: sniffed.or(Some(dec_dims)),
                is_quicklook_thumb: false,
            }
        } else {
            PreviewContent::Binary {
                kind: describe_binary_ext(&ext_lower),
            }
        }
    } else if let Some(lang) = detect_known_text_lang(&filename, &ext_lower) {
        load_text_preview(path, lang, size)
    } else if is_quicklook_thumb_ext(&ext_lower) {
        if let Some((thumb_path, dims)) = generate_quicklook_thumbnail(path, mtime, size) {
            if let Some((img, dec_dims)) = decode_file_to_render_image(&thumb_path) {
                PreviewContent::Image {
                    image: img,
                    dimensions: dims.or(Some(dec_dims)),
                    is_quicklook_thumb: true,
                }
            } else {
                PreviewContent::Binary {
                    kind: describe_binary_ext(&ext_lower),
                }
            }
        } else {
            PreviewContent::Binary {
                kind: describe_binary_ext(&ext_lower),
            }
        }
    } else if size > 0 && size <= 512 * 1024 {
        // Sniff small unknown files to see if they are clean UTF-8 text
        load_sniffed_text_or_binary(path, &ext_lower, size)
    } else {
        PreviewContent::Binary {
            kind: describe_binary_ext(&ext_lower),
        }
    };

    PreviewData {
        path: path_str.to_string(),
        filename,
        dir_path,
        badge,
        is_dir,
        symlink_target,
        size,
        mtime,
        ctime,
        mode_str,
        content,
    }
}

fn lstat_path(path: &Path) -> Option<libc::stat> {
    let c = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::lstat(c.as_ptr(), &mut st) };
    if rc == 0 { Some(st) } else { None }
}

fn format_unix_mode(mode: u32) -> String {
    let bits = [
        (0o400, 'r'),
        (0o200, 'w'),
        (0o100, 'x'),
        (0o040, 'r'),
        (0o020, 'w'),
        (0o010, 'x'),
        (0o004, 'r'),
        (0o002, 'w'),
        (0o001, 'x'),
    ];
    bits.iter()
        .map(|&(mask, ch)| if (mode & mask) != 0 { ch } else { '-' })
        .collect()
}

fn is_direct_gpu_image(ext: &str) -> bool {
    matches!(ext, "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "ico")
}

fn is_quicklook_thumb_ext(ext: &str) -> bool {
    matches!(
        ext,
        "pdf"
            | "heic"
            | "heif"
            | "tif"
            | "tiff"
            | "icns"
            | "svg"
            | "psd"
            | "mp4"
            | "mov"
            | "m4v"
            | "mkv"
            | "webm"
            | "docx"
            | "xlsx"
            | "pptx"
            | "pages"
            | "numbers"
            | "key"
            | "rtf"
            | "ttf"
            | "otf"
            | "ttc"
            | "epub"
    )
}

fn detect_known_text_lang(filename: &str, ext: &str) -> Option<CodeLang> {
    match ext {
        "rs" => return Some(CodeLang::Rust),
        "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" => return Some(CodeLang::JsTs),
        "py" | "pyi" => return Some(CodeLang::Python),
        "swift" => return Some(CodeLang::Swift),
        "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "m" | "mm" | "go" | "java" | "kt" | "cs" => {
            return Some(CodeLang::CStyle);
        }
        "json" | "jsonc" => return Some(CodeLang::Json),
        "toml" | "ini" | "cfg" => return Some(CodeLang::Toml),
        "yml" | "yaml" => return Some(CodeLang::Yaml),
        "md" | "markdown" | "mdx" | "rst" => return Some(CodeLang::Markdown),
        "sh" | "bash" | "zsh" | "fish" | "env" => return Some(CodeLang::Shell),
        "txt" | "log" | "csv" | "tsv" | "xml" | "html" | "htm" | "css" | "scss" | "sql"
        | "lock" | "gitignore" | "gitattributes" | "editorconfig" | "strings" | "pbxproj"
        | "xcconfig" | "cmake" | "diff" | "patch" | "conf" | "properties" | "graphql" => {
            return Some(CodeLang::Plain);
        }
        _ => {}
    }

    let lower = filename.to_ascii_lowercase();
    match lower.as_str() {
        "makefile" | "dockerfile" | "justfile" | "procfile" | "vagrantfile" | "rakefile"
        | "gemfile" | "podfile" | "license" | "readme" | "changelog" | "authors" | "notice"
        | ".gitignore" | ".env" | ".zshrc" | ".bashrc" | ".profile" => Some(CodeLang::Plain),
        _ => None,
    }
}

fn describe_binary_ext(ext: &str) -> String {
    match ext {
        "dylib" | "so" | "a" | "o" => "Compiled library / object binary".to_string(),
        "dmg" | "iso" | "img" | "raw" | "qcow2" => "Disk image".to_string(),
        "zip" | "tar" | "gz" | "tgz" | "bz2" | "xz" | "zst" | "7z" | "rar" => {
            "Compressed archive".to_string()
        }
        "mp3" | "wav" | "flac" | "aac" | "m4a" | "ogg" => "Audio file".to_string(),
        "sqlite" | "db" | "sqlite3" | "glt" => "Binary database / index".to_string(),
        "nib" | "car" | "plist" => "Apple resource / property binary".to_string(),
        "wasm" => "WebAssembly module".to_string(),
        "" => "Binary executable or data file".to_string(),
        other => format!("Binary file (.{other})"),
    }
}

fn load_dir_preview(path: &Path) -> PreviewContent {
    let rd = match fs::read_dir(path) {
        Ok(rd) => rd,
        Err(e) => return PreviewContent::Error(format!("Cannot read directory: {e}")),
    };
    let mut entries = Vec::new();
    let mut total_items = 0usize;
    let mut capped = false;
    for item in rd.flatten() {
        total_items += 1;
        if total_items > MAX_DIR_SCAN {
            capped = true;
            break;
        }
        let name = item.file_name().to_string_lossy().into_owned();
        let meta = item.metadata().ok();
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        entries.push(DirChildPreview { name, is_dir, size });
    }
    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
    });
    entries.truncate(MAX_DIR_SHOW);
    PreviewContent::Directory {
        total_items: total_items.min(MAX_DIR_SCAN),
        capped,
        entries,
    }
}

fn load_text_preview(path: &Path, lang: CodeLang, file_size: u64) -> PreviewContent {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) => return PreviewContent::Error(format!("Cannot read file: {e}")),
    };
    let to_read = (file_size as usize).min(MAX_TEXT_READ_BYTES);
    let mut buf = vec![0u8; to_read];
    let n = match f.read(&mut buf) {
        Ok(n) => n,
        Err(e) => return PreviewContent::Error(format!("Read error: {e}")),
    };
    buf.truncate(n);

    // Guard against binary files with text extensions (e.g. binary .plist)
    if buf.iter().take(4096).any(|&b| b == 0) {
        return PreviewContent::Binary {
            kind: "Binary content".to_string(),
        };
    }

    let text = String::from_utf8_lossy(&buf);
    let mut lines = Vec::new();
    let mut truncated = file_size as usize > MAX_TEXT_READ_BYTES;
    for (i, raw_line) in text.lines().enumerate() {
        if i >= MAX_TEXT_LINES {
            truncated = true;
            break;
        }
        lines.push(raw_line.replace('\t', "    "));
    }
    PreviewContent::Text {
        lines,
        lang,
        truncated,
    }
}

fn load_sniffed_text_or_binary(path: &Path, ext: &str, file_size: u64) -> PreviewContent {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) => return PreviewContent::Error(format!("Cannot read file: {e}")),
    };
    let to_read = (file_size as usize).min(MAX_TEXT_READ_BYTES);
    let mut buf = vec![0u8; to_read];
    let Ok(n) = f.read(&mut buf) else {
        return PreviewContent::Binary {
            kind: describe_binary_ext(ext),
        };
    };
    buf.truncate(n);

    let sniff_len = n.min(4096);
    let has_nul = buf[..sniff_len].contains(&0);
    if has_nul {
        return PreviewContent::Binary {
            kind: describe_binary_ext(ext),
        };
    }
    let Ok(text) = std::str::from_utf8(&buf) else {
        return PreviewContent::Binary {
            kind: describe_binary_ext(ext),
        };
    };

    let mut lines = Vec::new();
    let mut truncated = file_size as usize > MAX_TEXT_READ_BYTES;
    for (i, raw_line) in text.lines().enumerate() {
        if i >= MAX_TEXT_LINES {
            truncated = true;
            break;
        }
        lines.push(raw_line.replace('\t', "    "));
    }
    PreviewContent::Text {
        lines,
        lang: CodeLang::Plain,
        truncated,
    }
}

fn thumb_cache_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache/glint/thumbs")
}

fn fnv1a_64(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for part in parts {
        for &b in *part {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn generate_quicklook_thumbnail(
    path: &Path,
    mtime: i64,
    size: u64,
) -> Option<(PathBuf, Option<(u32, u32)>)> {
    let cache_dir = thumb_cache_dir();
    if !cache_dir.exists() {
        let _ = fs::create_dir_all(&cache_dir);
        let _ = fs::set_permissions(&cache_dir, fs::Permissions::from_mode(0o700));
    }
    let key = fnv1a_64(&[
        b"ql1600",
        path.as_os_str().as_bytes(),
        &mtime.to_le_bytes(),
        &size.to_le_bytes(),
    ]);
    let cached = cache_dir.join(format!("ql1600_{key:016x}.png"));
    if cached.exists() {
        let dims = sniff_image_dimensions(&cached, "png");
        return Some((cached, dims));
    }

    let tmp_dir = cache_dir.join(format!("tmp_{}_{key:016x}", std::process::id()));
    let _ = fs::create_dir_all(&tmp_dir);

    let status = Command::new("qlmanage")
        .arg("-t")
        .arg("-s")
        .arg("1600")
        .arg("-o")
        .arg(&tmp_dir)
        .arg(path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .ok()?;

    let mut found = None;
    if status.success() {
        if let Ok(rd) = fs::read_dir(&tmp_dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension()
                    .map(|e| e.eq_ignore_ascii_case("png"))
                    .unwrap_or(false)
                {
                    if fs::rename(&p, &cached).is_ok() {
                        found = Some(cached.clone());
                        break;
                    }
                }
            }
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);

    found.map(|p| {
        let dims = sniff_image_dimensions(&p, "png");
        (p, dims)
    })
}

/// Decode a raster image file on the background thread directly into a GPUI BGRA8 `RenderImage`
/// so the UI renders it synchronously on Frame 1 with zero blank flash.
fn decode_file_to_render_image(path: &Path) -> Option<(Arc<RenderImage>, (u32, u32))> {
    use image::ImageDecoder;

    let reader = image::ImageReader::open(path).ok()?.with_guessed_format().ok()?;
    let mut decoder = reader.into_decoder().ok()?;
    let orientation = decoder.orientation().ok();
    let mut dyn_img = image::DynamicImage::from_decoder(decoder).ok()?;
    if let Some(orient) = orientation {
        dyn_img.apply_orientation(orient);
    }
    let orig_dims = (dyn_img.width(), dyn_img.height());
    // Cap gigantic camera RAW/panoramas at 2800px so GPU upload stays instantaneous
    const MAX_GPU_DIM: u32 = 2800;
    if orig_dims.0 > MAX_GPU_DIM || orig_dims.1 > MAX_GPU_DIM {
        dyn_img = dyn_img.resize(
            MAX_GPU_DIM,
            MAX_GPU_DIM,
            image::imageops::FilterType::Triangle,
        );
    }
    let mut rgba = dyn_img.into_rgba8();
    // GPUI RenderImage expects BGRA pixel layout
    for px in rgba.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    let frame = image::Frame::new(rgba);
    let render_img = Arc::new(RenderImage::new(smallvec::smallvec![frame]));
    Some((render_img, orig_dims))
}

// --- Native macOS CoreGraphics zero-disk high-DPI multi-page PDF renderer ---

#[cfg(target_os = "macos")]
fn render_pdf_page(path: &Path, requested_page: usize) -> Option<PreviewContent> {
    use std::ffi::c_void;
    use std::ptr;

    const PDF_MAX_RASTER_PX: f64 = 1800.0;
    const K_CG_PDF_CROP_BOX: i32 = 1;
    // Little-endian BGRA8 premultiplied (`kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst`)
    // matches GPUI's native `RenderImage` BGRA layout directly — zero byte-swap, zero PNG I/O!
    const K_CG_BITMAP_BGRA_PREMULTIPLIED: u32 = (2 << 12) | 2;
    const K_CG_INTERPOLATION_HIGH: i32 = 3;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: f64,
        y: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: f64,
        height: f64,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGAffineTransform {
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        tx: f64,
        ty: f64,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(cf: *const c_void);
        fn CFURLCreateFromFileSystemRepresentation(
            allocator: *const c_void,
            buffer: *const u8,
            buf_len: isize,
            is_directory: bool,
        ) -> *const c_void;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGPDFDocumentCreateWithURL(url: *const c_void) -> *mut c_void;
        fn CGPDFDocumentRelease(document: *mut c_void);
        fn CGPDFDocumentGetNumberOfPages(document: *mut c_void) -> usize;
        fn CGPDFDocumentGetPage(document: *mut c_void, page_number: usize) -> *mut c_void;
        fn CGPDFPageGetBoxRect(page: *mut c_void, box_type: i32) -> CGRect;
        fn CGPDFPageGetRotationAngle(page: *mut c_void) -> i32;
        fn CGPDFPageGetDrawingTransform(
            page: *mut c_void,
            box_type: i32,
            rect: CGRect,
            rotate: i32,
            preserve_aspect_ratio: bool,
        ) -> CGAffineTransform;
        fn CGColorSpaceCreateDeviceRGB() -> *mut c_void;
        fn CGColorSpaceRelease(space: *mut c_void);
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *mut c_void,
            bitmap_info: u32,
        ) -> *mut c_void;
        fn CGContextRelease(c: *mut c_void);
        fn CGContextSetRGBFillColor(c: *mut c_void, r: f64, g: f64, b: f64, a: f64);
        fn CGContextFillRect(c: *mut c_void, rect: CGRect);
        fn CGContextScaleCTM(c: *mut c_void, sx: f64, sy: f64);
        fn CGContextConcatCTM(c: *mut c_void, transform: CGAffineTransform);
        fn CGContextSetInterpolationQuality(c: *mut c_void, quality: i32);
        fn CGContextDrawPDFPage(c: *mut c_void, page: *mut c_void);
    }

    let path_bytes = path.as_os_str().as_bytes();
    unsafe {
        let cf_url = CFURLCreateFromFileSystemRepresentation(
            ptr::null(),
            path_bytes.as_ptr(),
            path_bytes.len() as isize,
            false,
        );
        if cf_url.is_null() {
            return None;
        }
        let doc = CGPDFDocumentCreateWithURL(cf_url);
        CFRelease(cf_url);
        if doc.is_null() {
            return None;
        }

        let total_pages = CGPDFDocumentGetNumberOfPages(doc);
        if total_pages == 0 {
            CGPDFDocumentRelease(doc);
            return None;
        }
        let page_num = requested_page.clamp(1, total_pages);
        let page = CGPDFDocumentGetPage(doc, page_num);
        if page.is_null() {
            CGPDFDocumentRelease(doc);
            return None;
        }

        let raw_box = CGPDFPageGetBoxRect(page, K_CG_PDF_CROP_BOX);
        let rot = CGPDFPageGetRotationAngle(page).rem_euclid(360);
        let (pt_w, pt_h) = if rot == 90 || rot == 270 {
            (raw_box.size.height.abs(), raw_box.size.width.abs())
        } else {
            (raw_box.size.width.abs(), raw_box.size.height.abs())
        };
        if pt_w < 1.0 || pt_h < 1.0 {
            CGPDFDocumentRelease(doc);
            return None;
        }

        // Rasterize up to 1800px on longest side (crisp Retina 2x even when zoomed to 200%,
        // and up to 6x for small vector icon PDFs so they never look pixelated).
        let scale = (PDF_MAX_RASTER_PX / pt_w.max(pt_h)).clamp(1.0, 6.0);
        let px_w = (pt_w * scale).round().max(1.0) as usize;
        let px_h = (pt_h * scale).round().max(1.0) as usize;

        let mut bgra_buf = vec![0u8; px_w.checked_mul(px_h)?.checked_mul(4)?];

        let color_space = CGColorSpaceCreateDeviceRGB();
        if color_space.is_null() {
            CGPDFDocumentRelease(doc);
            return None;
        }
        let ctx = CGBitmapContextCreate(
            bgra_buf.as_mut_ptr() as *mut c_void,
            px_w,
            px_h,
            8,
            px_w * 4,
            color_space,
            K_CG_BITMAP_BGRA_PREMULTIPLIED,
        );
        CGColorSpaceRelease(color_space);
        if ctx.is_null() {
            CGPDFDocumentRelease(doc);
            return None;
        }

        let dest_rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: px_w as f64,
                height: px_h as f64,
            },
        };
        // Crisp white paper background
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, dest_rect);
        CGContextSetInterpolationQuality(ctx, K_CG_INTERPOLATION_HIGH);

        // NOTE: CGPDFPageGetDrawingTransform never scales UP past 1.0!
        // Pre-scaling the CTM by `scale` and mapping the page into its point rect
        // `(0, 0, pt_w, pt_h)` fills 100% of `px_w x px_h` edge-to-edge at full Retina DPI.
        let pt_rect = CGRect {
            origin: CGPoint { x: 0.0, y: 0.0 },
            size: CGSize {
                width: pt_w,
                height: pt_h,
            },
        };
        CGContextScaleCTM(ctx, scale, scale);
        let transform =
            CGPDFPageGetDrawingTransform(page, K_CG_PDF_CROP_BOX, pt_rect, 0, true);
        CGContextConcatCTM(ctx, transform);
        CGContextDrawPDFPage(ctx, page);

        CGContextRelease(ctx);
        CGPDFDocumentRelease(doc);

        let bgra_img = image::RgbaImage::from_raw(px_w as u32, px_h as u32, bgra_buf)?;
        let render_img = Arc::new(RenderImage::new(smallvec::smallvec![image::Frame::new(
            bgra_img
        )]));

        Some(PreviewContent::Pdf {
            image: render_img,
            page: page_num,
            total_pages,
            point_dims: (pt_w as f32, pt_h as f32),
        })
    }
}

#[cfg(not(target_os = "macos"))]
fn render_pdf_page(_path: &Path, _requested_page: usize) -> Option<PreviewContent> {
    None
}

/// Fast zero-decode image header sniff for PNG, GIF, and JPEG dimensions.
pub fn sniff_image_dimensions(path: &Path, ext: &str) -> Option<(u32, u32)> {
    let mut f = File::open(path).ok()?;
    match ext {
        "png" => {
            let mut hdr = [0u8; 24];
            f.read_exact(&mut hdr).ok()?;
            if &hdr[0..8] == b"\x89PNG\r\n\x1a\n" && &hdr[12..16] == b"IHDR" {
                let w = u32::from_be_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
                let h = u32::from_be_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
                return Some((w, h));
            }
        }
        "gif" => {
            let mut hdr = [0u8; 10];
            f.read_exact(&mut hdr).ok()?;
            if &hdr[0..4] == b"GIF8" {
                let w = u16::from_le_bytes([hdr[6], hdr[7]]) as u32;
                let h = u16::from_le_bytes([hdr[8], hdr[9]]) as u32;
                return Some((w, h));
            }
        }
        "jpg" | "jpeg" => {
            let mut buf = vec![0u8; 64 * 1024];
            let n = f.read(&mut buf).ok()?;
            buf.truncate(n);
            if buf.len() > 4 && buf[0] == 0xFF && buf[1] == 0xD8 {
                let mut i = 2usize;
                while i + 9 < buf.len() {
                    if buf[i] != 0xFF {
                        i += 1;
                        continue;
                    }
                    let marker = buf[i + 1];
                    i += 2;
                    if marker == 0xD8 || marker == 0xD9 || marker == 0x01 {
                        continue;
                    }
                    if i + 2 > buf.len() {
                        break;
                    }
                    let seg_len = u16::from_be_bytes([buf[i], buf[i + 1]]) as usize;
                    if matches!(marker, 0xC0 | 0xC1 | 0xC2) && i + 7 < buf.len() {
                        let h = u16::from_be_bytes([buf[i + 3], buf[i + 4]]) as u32;
                        let w = u16::from_be_bytes([buf[i + 5], buf[i + 6]]) as u32;
                        return Some((w, h));
                    }
                    if seg_len < 2 {
                        break;
                    }
                    i += seg_len;
                }
            }
        }
        _ => {}
    }
    None
}

/// Lightweight, zero-dependency line tokenizer producing sorted non-overlapping byte spans.
pub fn tokenize_code_line(line: &str, lang: CodeLang) -> Vec<(std::ops::Range<usize>, TokenKind)> {
    if matches!(lang, CodeLang::Plain) || line.is_empty() {
        return Vec::new();
    }
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();

    if lang == CodeLang::Markdown {
        let trimmed_start = bytes.iter().take_while(|&&b| b == b' ').count();
        if bytes.get(trimmed_start) == Some(&b'#') {
            out.push((trimmed_start..len, TokenKind::Keyword));
            return out;
        }
    }

    let hash_comment = matches!(
        lang,
        CodeLang::Python | CodeLang::Toml | CodeLang::Yaml | CodeLang::Shell
    );
    let slash_comment = matches!(
        lang,
        CodeLang::Rust | CodeLang::JsTs | CodeLang::Swift | CodeLang::CStyle
    );

    let mut i = 0usize;
    while i < len {
        let b = bytes[i];

        // Comments
        if slash_comment && i + 1 < len && b == b'/' && bytes[i + 1] == b'/' {
            out.push((i..len, TokenKind::Comment));
            break;
        }
        if hash_comment && b == b'#' {
            out.push((i..len, TokenKind::Comment));
            break;
        }

        // Rust attributes (#[...]) / Swift/Python decorators (@...)
        if lang == CodeLang::Rust && b == b'#' && i + 1 < len && (bytes[i + 1] == b'[' || bytes[i + 1] == b'!') {
            out.push((i..len, TokenKind::Attr));
            break;
        }
        if matches!(lang, CodeLang::Python | CodeLang::Swift) && b == b'@' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.') {
                i += 1;
            }
            out.push((start..i, TokenKind::Attr));
            continue;
        }

        // TOML section header [section]
        if lang == CodeLang::Toml && b == b'[' {
            if let Some(close) = bytes[i..].iter().position(|&c| c == b']') {
                out.push((i..i + close + 1, TokenKind::Attr));
                i += close + 1;
                continue;
            }
        }

        // Strings ("..." or '...')
        if b == b'"' || (b == b'\'' && lang != CodeLang::Rust) {
            let quote = b;
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            // In JSON, quoted strings immediately followed by ':' are object keys
            let is_json_key = lang == CodeLang::Json && {
                let mut k = i;
                while k < len && bytes[k] == b' ' {
                    k += 1;
                }
                bytes.get(k) == Some(&b':')
            };
            out.push((
                start..i,
                if is_json_key {
                    TokenKind::Key
                } else {
                    TokenKind::String
                },
            ));
            continue;
        }

        // Numbers
        if b.is_ascii_digit() && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_') {
            let start = i;
            while i < len
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            out.push((start..i, TokenKind::Number));
            continue;
        }

        // Identifiers / keywords / YAML+TOML keys
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-') {
                i += 1;
            }
            let word = &line[start..i];
            if matches!(lang, CodeLang::Toml | CodeLang::Yaml) {
                let mut k = i;
                while k < len && bytes[k] == b' ' {
                    k += 1;
                }
                if bytes.get(k) == Some(&b'=') || (lang == CodeLang::Yaml && bytes.get(k) == Some(&b':')) {
                    out.push((start..i, TokenKind::Key));
                    continue;
                }
            }
            if is_keyword(word, lang) {
                out.push((start..i, TokenKind::Keyword));
            }
            continue;
        }

        // Advance safely by 1 UTF-8 character
        let ch_len = line[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        i += ch_len;
    }

    out
}

fn is_keyword(w: &str, lang: CodeLang) -> bool {
    match lang {
        CodeLang::Rust => matches!(
            w,
            "fn" | "let"
                | "mut"
                | "pub"
                | "struct"
                | "enum"
                | "impl"
                | "trait"
                | "use"
                | "mod"
                | "match"
                | "if"
                | "else"
                | "for"
                | "while"
                | "loop"
                | "return"
                | "async"
                | "await"
                | "move"
                | "const"
                | "static"
                | "type"
                | "where"
                | "unsafe"
                | "extern"
                | "crate"
                | "self"
                | "Self"
                | "true"
                | "false"
                | "Some"
                | "None"
                | "Ok"
                | "Err"
        ),
        CodeLang::JsTs => matches!(
            w,
            "function"
                | "const"
                | "let"
                | "var"
                | "return"
                | "if"
                | "else"
                | "for"
                | "while"
                | "import"
                | "export"
                | "from"
                | "default"
                | "class"
                | "interface"
                | "type"
                | "async"
                | "await"
                | "new"
                | "try"
                | "catch"
                | "true"
                | "false"
                | "null"
                | "undefined"
        ),
        CodeLang::Python => matches!(
            w,
            "def" | "class"
                | "import"
                | "from"
                | "as"
                | "return"
                | "if"
                | "elif"
                | "else"
                | "for"
                | "while"
                | "in"
                | "with"
                | "try"
                | "except"
                | "finally"
                | "async"
                | "await"
                | "yield"
                | "lambda"
                | "True"
                | "False"
                | "None"
                | "and"
                | "or"
                | "not"
        ),
        CodeLang::Swift => matches!(
            w,
            "func" | "let"
                | "var"
                | "struct"
                | "class"
                | "enum"
                | "protocol"
                | "extension"
                | "import"
                | "return"
                | "if"
                | "else"
                | "guard"
                | "switch"
                | "case"
                | "for"
                | "while"
                | "in"
                | "public"
                | "private"
                | "internal"
                | "async"
                | "await"
                | "try"
                | "throw"
                | "true"
                | "false"
                | "nil"
        ),
        CodeLang::CStyle => matches!(
            w,
            "if" | "else"
                | "for"
                | "while"
                | "return"
                | "struct"
                | "enum"
                | "class"
                | "const"
                | "static"
                | "void"
                | "int"
                | "char"
                | "bool"
                | "func"
                | "package"
                | "import"
                | "type"
                | "defer"
                | "go"
                | "true"
                | "false"
                | "null"
                | "nil"
        ),
        CodeLang::Shell => matches!(
            w,
            "if" | "then" | "else" | "fi" | "for" | "in" | "do" | "done" | "case" | "esac"
                | "export" | "local" | "set" | "echo" | "exit" | "true" | "false"
        ),
        CodeLang::Json | CodeLang::Toml | CodeLang::Yaml => {
            matches!(w, "true" | "false" | "null")
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_text_binary_dir_and_syntax_tokens() {
        let dir = std::env::temp_dir().join(format!("glint_prev_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("sub")).unwrap();

        let rs_file = dir.join("sample.rs");
        fs::write(&rs_file, "pub fn answer() -> u32 {\n    // comment\n    42\n}\n").unwrap();
        let p = load_preview(rs_file.to_str().unwrap());
        assert_eq!(p.badge, "RS");
        match p.content {
            PreviewContent::Text { lines, lang, truncated } => {
                assert_eq!(lang, CodeLang::Rust);
                assert!(!truncated);
                assert_eq!(lines.len(), 4);
                let toks = tokenize_code_line(&lines[0], lang);
                assert!(toks.iter().any(|(r, k)| &lines[0][r.clone()] == "pub" && *k == TokenKind::Keyword));
                assert!(toks.iter().any(|(r, k)| &lines[0][r.clone()] == "fn" && *k == TokenKind::Keyword));
                // Verify sorted & non-overlapping
                for w in toks.windows(2) {
                    assert!(w[0].0.end <= w[1].0.start);
                }
            }
            other => panic!("expected Text preview, got {other:?}"),
        }

        let bin_file = dir.join("blob.bin");
        fs::write(&bin_file, b"\x00\x01\x02\x03binary").unwrap();
        let pb = load_preview(bin_file.to_str().unwrap());
        assert!(matches!(pb.content, PreviewContent::Binary { .. }));

        let pd = load_preview(dir.to_str().unwrap());
        assert!(pd.is_dir);
        match pd.content {
            PreviewContent::Directory { total_items, entries, .. } => {
                assert_eq!(total_items, 3);
                assert!(entries[0].is_dir);
                assert_eq!(entries[0].name, "sub");
            }
            other => panic!("expected Directory preview, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
