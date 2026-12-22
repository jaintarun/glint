//! Persistent launcher & global shortcut settings for Glint.
//!
//! Stored atomically with `0600` permissions in `~/.cache/glint/settings.json`.
//! Maps cleanly between GPUI `Keystroke`s and macOS Carbon `RegisterEventHotKey`
//! virtual key codes and modifier bitmasks.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use gpui_kit::gpui::Keystroke;
use serde::{Deserialize, Serialize};

/// Carbon modifier masks (`<Carbon/HIToolbox/Events.h>`).
pub const MOD_CMD: u32 = 0x0100;
pub const MOD_SHIFT: u32 = 0x0200;
pub const MOD_OPTION: u32 = 0x0800;
pub const MOD_CONTROL: u32 = 0x1000;
pub const MOD_ALL: u32 = MOD_CMD | MOD_SHIFT | MOD_OPTION | MOD_CONTROL;

/// macOS Carbon virtual key codes (`<Carbon/HIToolbox/Events.h>`).
pub const VK_SPACE: u32 = 49;
pub const VK_F: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotkeySpec {
    pub key_code: u32,
    pub modifiers: u32,
}

impl HotkeySpec {
    /// Default global shortcut: `⌃⌥⌘Space` (Control + Option + Command + Spacebar).
    pub const DEFAULT: Self = Self {
        key_code: VK_SPACE,
        modifiers: MOD_CONTROL | MOD_OPTION | MOD_CMD,
    };

    pub const fn new(key_code: u32, modifiers: u32) -> Self {
        Self {
            key_code,
            modifiers: modifiers & MOD_ALL,
        }
    }

    /// Convert a GPUI `Keystroke` into a macOS Carbon `HotkeySpec`.
    /// Returns `None` for lone modifier presses or unmapped keys.
    pub fn from_gpui_keystroke(ks: &Keystroke) -> Option<Self> {
        let key_lower = ks.key.to_ascii_lowercase();
        let key_code = gpui_key_to_vk(&key_lower)?;
        let mut mods = 0u32;
        if ks.modifiers.control {
            mods |= MOD_CONTROL;
        }
        if ks.modifiers.alt {
            mods |= MOD_OPTION;
        }
        if ks.modifiers.shift {
            mods |= MOD_SHIFT;
        }
        if ks.modifiers.platform {
            mods |= MOD_CMD;
        }
        Some(Self {
            key_code,
            modifiers: mods,
        })
    }

    /// Parse legacy `GLINT_HOTKEY` environment overrides (used only when no saved setting exists).
    pub fn from_env_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ctrl+opt+cmd+space" | "ctrl+cmd+opt+space" | "control+command+option+space" => {
                Some(Self::DEFAULT)
            }
            "opt+space" | "option+space" | "alt+space" => Some(Self::new(VK_SPACE, MOD_OPTION)),
            "cmd+shift+space" | "command+shift+space" => {
                Some(Self::new(VK_SPACE, MOD_CMD | MOD_SHIFT))
            }
            "ctrl+space" | "control+space" => Some(Self::new(VK_SPACE, MOD_CONTROL)),
            "opt+cmd+space" | "cmd+opt+space" => Some(Self::new(VK_SPACE, MOD_OPTION | MOD_CMD)),
            "cmd+shift+f" | "command+shift+f" => Some(Self::new(VK_F, MOD_CMD | MOD_SHIFT)),
            _ => None,
        }
    }

    /// Individual macOS keycap labels in Apple canonical order: `⌃ ⌥ ⇧ ⌘ Key`.
    pub fn keycaps(self) -> Vec<String> {
        let mut caps = Vec::with_capacity(5);
        if (self.modifiers & MOD_CONTROL) != 0 {
            caps.push("⌃".to_string());
        }
        if (self.modifiers & MOD_OPTION) != 0 {
            caps.push("⌥".to_string());
        }
        if (self.modifiers & MOD_SHIFT) != 0 {
            caps.push("⇧".to_string());
        }
        if (self.modifiers & MOD_CMD) != 0 {
            caps.push("⌘".to_string());
        }
        caps.push(vk_to_display_name(self.key_code).to_string());
        caps
    }

    /// Compact macOS shortcut label, e.g. `⌥Space`, `⌘⇧F`, `⌃Space`.
    pub fn display_label(self) -> String {
        self.keycaps().join("")
    }

    /// Validate that this shortcut is safe and usable as a system-wide macOS hotkey.
    pub fn validate(self) -> Result<(), &'static str> {
        let is_fn_key = is_function_vk(self.key_code);
        let mods = self.modifiers & MOD_ALL;

        if mods == 0 && !is_fn_key {
            return Err("Include at least one modifier (⌘, ⌥, or ⌃), or use a function key (F1–F19).");
        }
        if mods == MOD_SHIFT && !is_fn_key {
            return Err("Shift alone would interfere with typing. Add ⌘, ⌥, or ⌃.");
        }
        if self.key_code == 53 && mods == 0 {
            return Err("Escape cannot be assigned as a global shortcut.");
        }

        // Block destructive macOS system/editing shortcuts when Command is the only modifier
        if mods == MOD_CMD {
            match self.key_code {
                12 => return Err("⌘Q is reserved by macOS to quit applications."),
                13 => return Err("⌘W is reserved by macOS to close windows."),
                4 => return Err("⌘H is reserved by macOS to hide applications."),
                46 => return Err("⌘M is reserved by macOS to minimize windows."),
                48 => return Err("⌘Tab is reserved by macOS for the App Switcher."),
                43 => return Err("⌘, is reserved for Settings."),
                0 | 6 | 7 | 8 | 9 => {
                    return Err("Standard editing shortcuts (⌘A/Z/X/C/V) cannot be overridden globally.");
                }
                _ => {}
            }
        }

        Ok(())
    }
}

/// Curated one-click global shortcut presets shown in Glint's Shortcut Settings modal.
pub const PRESET_HOTKEYS: &[(&str, HotkeySpec)] = &[
    (
        "⌃⌥⌘Space",
        HotkeySpec::new(VK_SPACE, MOD_CONTROL | MOD_OPTION | MOD_CMD),
    ),
    ("⌥Space", HotkeySpec::new(VK_SPACE, MOD_OPTION)),
    ("⌃Space", HotkeySpec::new(VK_SPACE, MOD_CONTROL)),
    ("⌘⇧Space", HotkeySpec::new(VK_SPACE, MOD_CMD | MOD_SHIFT)),
    ("⌘⇧F", HotkeySpec::new(VK_F, MOD_CMD | MOD_SHIFT)),
];

fn default_true() -> bool {
    true
}

fn default_hotkey() -> Option<HotkeySpec> {
    if let Ok(env) = std::env::var("GLINT_HOTKEY") {
        if let Some(spec) = HotkeySpec::from_env_str(&env) {
            return Some(spec);
        }
    }
    Some(HotkeySpec::DEFAULT)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppSettings {
    /// Active system-wide hotkey (`None` = disabled).
    #[serde(default = "default_hotkey")]
    pub global_hotkey: Option<HotkeySpec>,
    /// Pressing Escape immediately hides the Glint window (enabled by default).
    #[serde(default = "default_true")]
    pub escape_hides_window: bool,
    /// Automatically hide Glint completely when clicking outside / switching apps.
    #[serde(default = "default_true")]
    pub hide_on_blur: bool,
    /// Automatically hide Glint when opening a file or revealing it in Finder.
    #[serde(default = "default_true")]
    pub hide_on_open: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            global_hotkey: default_hotkey(),
            escape_hides_window: true,
            hide_on_blur: true,
            hide_on_open: true,
        }
    }
}

impl AppSettings {
    pub fn default_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        PathBuf::from(home).join(".cache/glint/settings.json")
    }

    pub fn load_default() -> Self {
        Self::load(&Self::default_path())
    }

    pub fn load(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<AppSettings>(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_default(&self) {
        self.save(&Self::default_path());
    }

    pub fn save(&self, path: &Path) {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let Ok(json) = serde_json::to_string_pretty(self) else {
            return;
        };
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        let Ok(mut f) = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
        else {
            return;
        };
        if f.write_all(json.as_bytes()).is_ok() && f.sync_all().is_ok() {
            let _ = fs::rename(&tmp, path);
        } else {
            let _ = fs::remove_file(&tmp);
        }
    }
}

fn is_function_vk(vk: u32) -> bool {
    matches!(
        vk,
        122 | 120 | 99 | 118 | 96 | 97 | 98 | 100 | 101 | 109 | 103 | 111 | 105 | 107 | 113 | 106
            | 64 | 79 | 80
    )
}

fn gpui_key_to_vk(key: &str) -> Option<u32> {
    let vk = match key {
        "a" => 0,
        "s" => 1,
        "d" => 2,
        "f" => 3,
        "h" => 4,
        "g" => 5,
        "z" => 6,
        "x" => 7,
        "c" => 8,
        "v" => 9,
        "b" => 11,
        "q" => 12,
        "w" => 13,
        "e" => 14,
        "r" => 15,
        "y" => 16,
        "t" => 17,
        "1" => 18,
        "2" => 19,
        "3" => 20,
        "4" => 21,
        "6" => 22,
        "5" => 23,
        "=" | "+" => 24,
        "9" => 25,
        "7" => 26,
        "-" | "_" => 27,
        "8" => 28,
        "0" => 29,
        "]" | "}" => 30,
        "o" => 31,
        "u" => 32,
        "[" | "{" => 33,
        "i" => 34,
        "p" => 35,
        "enter" | "return" => 36,
        "l" => 37,
        "j" => 38,
        "'" | "\"" => 39,
        "k" => 40,
        ";" | ":" => 41,
        "\\" | "|" => 42,
        "," | "<" => 43,
        "/" | "?" => 44,
        "n" => 45,
        "m" => 46,
        "." | ">" => 47,
        "tab" => 48,
        "space" | " " => 49,
        "`" | "~" => 50,
        "backspace" => 51,
        "escape" => 53,
        "f17" => 64,
        "f18" => 79,
        "f19" => 80,
        "f5" => 96,
        "f6" => 97,
        "f7" => 98,
        "f3" => 99,
        "f8" => 100,
        "f9" => 101,
        "f11" => 103,
        "f13" => 105,
        "f16" => 106,
        "f14" => 107,
        "f10" => 109,
        "f12" => 111,
        "f15" => 113,
        "home" => 115,
        "pageup" => 116,
        "delete" => 117,
        "f4" => 118,
        "end" => 119,
        "f2" => 120,
        "pagedown" => 121,
        "f1" => 122,
        "left" => 123,
        "right" => 124,
        "down" => 125,
        "up" => 126,
        _ => return None,
    };
    Some(vk)
}

pub fn vk_to_display_name(vk: u32) -> &'static str {
    match vk {
        0 => "A",
        1 => "S",
        2 => "D",
        3 => "F",
        4 => "H",
        5 => "G",
        6 => "Z",
        7 => "X",
        8 => "C",
        9 => "V",
        11 => "B",
        12 => "Q",
        13 => "W",
        14 => "E",
        15 => "R",
        16 => "Y",
        17 => "T",
        18 => "1",
        19 => "2",
        20 => "3",
        21 => "4",
        22 => "6",
        23 => "5",
        24 => "=",
        25 => "9",
        26 => "7",
        27 => "-",
        28 => "8",
        29 => "0",
        30 => "]",
        31 => "O",
        32 => "U",
        33 => "[",
        34 => "I",
        35 => "P",
        36 => "↩",
        37 => "L",
        38 => "J",
        39 => "'",
        40 => "K",
        41 => ";",
        42 => "\\",
        43 => ",",
        44 => "/",
        45 => "N",
        46 => "M",
        47 => ".",
        48 => "⇥",
        49 => "Space",
        50 => "`",
        51 => "⌫",
        53 => "Esc",
        64 => "F17",
        79 => "F18",
        80 => "F19",
        96 => "F5",
        97 => "F6",
        98 => "F7",
        99 => "F3",
        100 => "F8",
        101 => "F9",
        103 => "F11",
        105 => "F13",
        106 => "F16",
        107 => "F14",
        109 => "F10",
        111 => "F12",
        113 => "F15",
        115 => "Home",
        116 => "PgUp",
        117 => "⌦",
        118 => "F4",
        119 => "End",
        120 => "F2",
        121 => "PgDn",
        122 => "F1",
        123 => "←",
        124 => "→",
        125 => "↓",
        126 => "↑",
        _ => "Key",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui_kit::gpui::Modifiers;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn hotkey_mapping_validation_and_persistence() {
        // Default label & keycaps (Control + Option + Command + Space)
        assert_eq!(HotkeySpec::DEFAULT.display_label(), "⌃⌥⌘Space");
        assert_eq!(HotkeySpec::DEFAULT.keycaps(), vec!["⌃", "⌥", "⌘", "Space"]);
        assert!(HotkeySpec::DEFAULT.validate().is_ok());

        // GPUI keystroke conversion (Cmd+Shift+F)
        let ks = Keystroke {
            modifiers: Modifiers {
                platform: true,
                shift: true,
                ..Default::default()
            },
            key: "f".to_string(),
            key_char: None,
        };
        let spec = HotkeySpec::from_gpui_keystroke(&ks).expect("valid keystroke");
        assert_eq!(spec.display_label(), "⇧⌘F");
        assert!(spec.validate().is_ok());

        // Validation rejects bare letter, shift-only letter, and Cmd+Q
        assert!(HotkeySpec::new(3, 0).validate().is_err());
        assert!(HotkeySpec::new(3, MOD_SHIFT).validate().is_err());
        assert!(HotkeySpec::new(12, MOD_CMD).validate().is_err());
        // Allows solo function keys (e.g. F5)
        assert!(HotkeySpec::new(96, 0).validate().is_ok());

        // Atomic 0600 settings round-trip
        let path = std::env::temp_dir().join(format!("glint_settings_test_{}.json", std::process::id()));
        let _ = fs::remove_file(&path);
        let saved = AppSettings {
            global_hotkey: Some(HotkeySpec::new(VK_F, MOD_CMD | MOD_SHIFT)),
            escape_hides_window: true,
            hide_on_blur: true,
            hide_on_open: false,
        };
        saved.save(&path);
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let loaded = AppSettings::load(&path);
        assert_eq!(loaded, saved);
        let _ = fs::remove_file(&path);
    }
}
