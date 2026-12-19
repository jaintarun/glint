//! macOS-native typography, tabular numerals, and color palette for Glint.
//!
//! Applied through `Theme::update` on startup and after every `Theme::change` so
//! `gpui-component`'s resolved tokens stay completely in sync in both Light and Dark mode.

use std::sync::Arc;

use gpui_kit::component::Theme;
use gpui_kit::{App, FontFeatures, Hsla, px, rgb, rgba};

#[derive(Clone, Copy, Debug)]
pub struct GlintPalette {
    pub search_bg: Hsla,
    pub active_toggle_bg: Hsla,
    pub active_toggle_fg: Hsla,
    pub folder_icon: Hsla,
    pub file_icon: Hsla,
    pub match_name_bg: Hsla,
    pub match_name_fg: Hsla,
    pub match_path_fg: Hsla,
    pub live_dot: Hsla,
    pub hover_row_bg: Hsla,
    pub badge_bg: Hsla,
    pub image_stage_bg: Hsla,
    pub code_comment: Hsla,
    pub code_line_num: Hsla,
}

pub fn palette(is_dark: bool) -> GlintPalette {
    if is_dark {
        GlintPalette {
            search_bg: rgb(0x353538).into(),
            active_toggle_bg: rgb(0x243F60).into(),
            active_toggle_fg: rgb(0xAED4FF).into(),
            folder_icon: rgb(0x64B5F6).into(),
            file_icon: rgb(0x8E939C).into(),
            match_name_bg: rgb(0x59461F).into(),
            match_name_fg: rgb(0xFFE5A1).into(),
            match_path_fg: rgb(0xFFD479).into(),
            live_dot: rgb(0x30D158).into(),
            hover_row_bg: rgb(0x303034).into(),
            badge_bg: rgb(0x38383D).into(),
            image_stage_bg: rgb(0x232326).into(),
            code_comment: rgb(0x9DA7B5).into(),
            code_line_num: rgb(0x8993A0).into(),
        }
    } else {
        GlintPalette {
            search_bg: rgb(0xFFFFFF).into(),
            active_toggle_bg: rgb(0xDCEBFF).into(),
            active_toggle_fg: rgb(0x0954A5).into(),
            folder_icon: rgb(0x2997E8).into(),
            file_icon: rgb(0x60646C).into(),
            match_name_bg: rgb(0xFFE7A3).into(),
            match_name_fg: rgb(0x1D2632).into(),
            match_path_fg: rgb(0x805100).into(),
            live_dot: rgb(0x28A745).into(),
            hover_row_bg: rgb(0xF1F3F6).into(),
            badge_bg: rgb(0xEAECEF).into(),
            image_stage_bg: rgb(0xF4F5F7).into(),
            code_comment: rgb(0x6B7280).into(),
            code_line_num: rgb(0x8B929E).into(),
        }
    }
}

/// Enable OpenType tabular numerals (`tnum`) so sizes, dates, counts, and latencies align cleanly.
pub fn tabular_nums() -> FontFeatures {
    FontFeatures(Arc::new(vec![("tnum".into(), 1)]))
}

/// Apply Glint's macOS HIG typography and refined Light/Dark palette to `gpui-component`'s `Theme`.
///
/// Must be called after `gpui_kit::init(cx)` AND immediately after every `Theme::change(...)`.
pub fn apply_glint_theme(cx: &mut App) {
    Theme::update(cx, |theme| {
        let is_dark = theme.mode.is_dark();

        // Native macOS system UI font & monospace font
        theme.font_family = ".SystemUIFont".into();
        theme.font_size = px(13.);
        theme.mono_font_family = "Menlo".into();
        theme.mono_font_size = px(12.);
        theme.radius = px(6.);
        theme.radius_lg = px(12.);

        let transparent: Hsla = rgba(0x00000000).into();
        let c = &mut theme.colors;

        if is_dark {
            c.background = rgb(0x1C1C1E).into();
            c.foreground = rgb(0xF2F2F7).into();
            c.secondary = rgb(0x28282B).into();
            c.secondary_foreground = rgb(0xF2F2F7).into();
            c.secondary_hover = rgb(0x323236).into();
            c.secondary_active = rgb(0x3A3A3F).into();
            c.muted = rgb(0x252528).into();
            c.muted_foreground = rgb(0xADB1B9).into();
            c.border = rgb(0x3B3B40).into();
            c.input = rgb(0x3B3B40).into();
            c.ring = rgb(0x409CFF).into();
            c.popover = rgb(0x2C2C2F).into();
            c.popover_foreground = rgb(0xF2F2F7).into();

            c.accent = rgb(0x243F60).into();
            c.accent_foreground = rgb(0xAED4FF).into();

            c.primary = rgb(0x086BD4).into();
            c.primary_foreground = rgb(0xFFFFFF).into();
            c.primary_hover = rgb(0x197BE3).into();
            c.primary_active = rgb(0x065CB8).into();
            c.button_primary = rgb(0x086BD4).into();
            c.button_primary_foreground = rgb(0xFFFFFF).into();
            c.button_primary_hover = rgb(0x197BE3).into();
            c.button_primary_active = rgb(0x065CB8).into();

            c.table = rgb(0x1C1C1E).into();
            c.table_even = rgb(0x1C1C1E).into();
            c.table_head = rgb(0x252528).into();
            c.table_head_foreground = rgb(0xB2BBC7).into();
            c.table_hover = rgb(0x303034).into();
            c.table_active = rgb(0x243F60).into();
            c.table_active_border = transparent;
            c.table_row_border = rgb(0x2C2C30).into();
            c.status_bar = rgb(0x28282B).into();
            c.status_bar_border = rgb(0x3B3B40).into();
        } else {
            c.background = rgb(0xFFFFFF).into();
            c.foreground = rgb(0x1D1D1F).into();
            c.secondary = rgb(0xF5F5F7).into();
            c.secondary_foreground = rgb(0x1D1D1F).into();
            c.secondary_hover = rgb(0xEAEAEE).into();
            c.secondary_active = rgb(0xE0E0E6).into();
            c.muted = rgb(0xF5F5F7).into();
            c.muted_foreground = rgb(0x60646C).into();
            c.border = rgb(0xD9DCE1).into();
            c.input = rgb(0xD9DCE1).into();
            c.ring = rgb(0x3988E8).into();
            c.popover = rgb(0xFFFFFF).into();
            c.popover_foreground = rgb(0x1D1D1F).into();

            c.accent = rgb(0xDCEBFF).into();
            c.accent_foreground = rgb(0x0954A5).into();

            c.primary = rgb(0x0067D9).into();
            c.primary_foreground = rgb(0xFFFFFF).into();
            c.primary_hover = rgb(0x005CC2).into();
            c.primary_active = rgb(0x004FA8).into();
            c.button_primary = rgb(0x0067D9).into();
            c.button_primary_foreground = rgb(0xFFFFFF).into();
            c.button_primary_hover = rgb(0x005CC2).into();
            c.button_primary_active = rgb(0x004FA8).into();

            c.table = rgb(0xFFFFFF).into();
            c.table_even = rgb(0xFFFFFF).into();
            c.table_head = rgb(0xF7F8FA).into();
            c.table_head_foreground = rgb(0x525D6B).into();
            c.table_hover = rgb(0xF1F3F6).into();
            c.table_active = rgb(0xDCEBFF).into();
            c.table_active_border = transparent;
            c.table_row_border = rgb(0xE6E9EE).into();
            c.status_bar = rgb(0xF5F5F7).into();
            c.status_bar_border = rgb(0xD9DCE1).into();
        }
    });
}
