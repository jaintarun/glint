//! Native macOS integration for Glint:
//! - Zero-Accessibility-permission global hotkey (`⌥Space` by default, configurable via `GLINT_HOTKEY`)
//!   powered by Carbon's `RegisterEventHotKey` (same API Spotlight/Alfred/Raycast use).
//! - Native `NSStatusBar` menu bar icon (SF Symbol `magnifyingglass`) with quick actions.
//! - Smooth show/focus and hide-to-menubar window management.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacEvent {
    FocusSearch,
    ShowHistory,
    TogglePreview,
    Reindex,
    Quit,
}

static EVENT_TX: OnceLock<Sender<MacEvent>> = OnceLock::new();

fn emit(ev: MacEvent) {
    if let Some(tx) = EVENT_TX.get() {
        let _ = tx.send(ev);
    }
}

/// Returns true when running inside `gpui-kit`'s automated offscreen driver.
pub fn is_driver_mode() -> bool {
    std::env::var_os("GPUI_KIT_DRIVER").is_some()
}

/// Human-readable label for the configured global hotkey (default: `⌥Space`).
pub fn hotkey_display_label() -> &'static str {
    match configured_hotkey() {
        (49, 0x0800) => "⌥Space",
        (49, 0x0300) => "⌘⇧Space",
        (49, 0x1000) => "⌃Space",
        _ => "⌥Space",
    }
}

fn configured_hotkey() -> (u32, u32) {
    // kVK_Space = 49; optionKey = 0x0800, cmdKey = 0x0100, shiftKey = 0x0200, controlKey = 0x1000
    let env = std::env::var("GLINT_HOTKEY").unwrap_or_default().to_lowercase();
    match env.trim() {
        "cmd+shift+space" | "command+shift+space" => (49, 0x0100 | 0x0200),
        "ctrl+space" | "control+space" => (49, 0x1000),
        _ => (49, 0x0800), // Option + Space (default: never collides with Spotlight ⌘Space)
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{MacEvent, configured_hotkey, emit, hotkey_display_label};
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::ptr;

    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
    use objc2_app_kit::{
        NSApplication, NSImage, NSMenu, NSMenuItem, NSStatusBar, NSStatusItem,
        NSVariableStatusItemLength,
    };
    use objc2_foundation::{NSObject, NSObjectProtocol, NSString};

    // --- Carbon RegisterEventHotKey FFI (HIToolbox, no Accessibility permission required) ---

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EventHotKeyID {
        signature: u32,
        id: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EventTypeSpec {
        event_class: u32,
        event_kind: u32,
    }

    type EventHandlerCallRef = *mut c_void;
    type EventRef = *mut c_void;
    type EventTargetRef = *mut c_void;
    type EventHandlerRef = *mut c_void;
    type EventHotKeyRef = *mut c_void;

    type EventHandlerProcPtr =
        extern "C" fn(EventHandlerCallRef, EventRef, *mut c_void) -> i32;

    const K_EVENT_CLASS_KEYBOARD: u32 = u32::from_be_bytes(*b"keyb");
    const K_EVENT_HOT_KEY_PRESSED: u32 = 6;
    const GLINT_HOTKEY_SIG: u32 = u32::from_be_bytes(*b"GLNT");

    #[link(name = "Carbon", kind = "framework")]
    unsafe extern "C" {
        fn GetApplicationEventTarget() -> EventTargetRef;
        fn InstallEventHandler(
            in_target: EventTargetRef,
            in_handler: EventHandlerProcPtr,
            in_num_types: u32,
            in_list: *const EventTypeSpec,
            in_user_data: *mut c_void,
            out_ref: *mut EventHandlerRef,
        ) -> i32;
        fn RegisterEventHotKey(
            in_hot_key_code: u32,
            in_hot_key_modifiers: u32,
            in_hot_key_id: EventHotKeyID,
            in_target: EventTargetRef,
            in_options: u32,
            out_ref: *mut EventHotKeyRef,
        ) -> i32;
    }

    extern "C" fn hotkey_callback(
        _next_handler: EventHandlerCallRef,
        _event: EventRef,
        _user_data: *mut c_void,
    ) -> i32 {
        if super::toggle_visibility() {
            emit(MacEvent::FocusSearch);
        }
        0 // noErr
    }

    // --- Native NSStatusBar target class ---

    define_class!(
        #[unsafe(super(NSObject))]
        #[thread_kind = MainThreadOnly]
        #[name = "GlintStatusBarTarget"]
        struct GlintStatusBarTarget;

        unsafe impl NSObjectProtocol for GlintStatusBarTarget {}

        impl GlintStatusBarTarget {
            #[unsafe(method(onToggleGlint:))]
            fn on_toggle_glint(&self, _sender: Option<&AnyObject>) {
                if super::toggle_visibility() {
                    emit(MacEvent::FocusSearch);
                }
            }

            #[unsafe(method(onShowHistory:))]
            fn on_show_history(&self, _sender: Option<&AnyObject>) {
                show_and_focus_app();
                emit(MacEvent::ShowHistory);
            }

            #[unsafe(method(onTogglePreview:))]
            fn on_toggle_preview(&self, _sender: Option<&AnyObject>) {
                show_and_focus_app();
                emit(MacEvent::TogglePreview);
            }

            #[unsafe(method(onReindex:))]
            fn on_reindex(&self, _sender: Option<&AnyObject>) {
                emit(MacEvent::Reindex);
            }

            #[unsafe(method(onQuit:))]
            fn on_quit(&self, _sender: Option<&AnyObject>) {
                emit(MacEvent::Quit);
            }
        }
    );

    impl GlintStatusBarTarget {
        fn new(mtm: MainThreadMarker) -> Retained<Self> {
            let this = mtm.alloc::<Self>().set_ivars(());
            unsafe { msg_send![super(this), init] }
        }
    }

    struct StatusBarHandles {
        _status_item: Retained<NSStatusItem>,
        _target: Retained<GlintStatusBarTarget>,
        _handler_ref: EventHandlerRef,
        _hotkey_ref: EventHotKeyRef,
    }

    thread_local! {
        static HANDLES: RefCell<Option<StatusBarHandles>> = const { RefCell::new(None) };
    }

    pub fn install_native_integration() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };

        // 1. Register Carbon global hotkey (⌥Space)
        let mut handler_ref: EventHandlerRef = ptr::null_mut();
        let mut hotkey_ref: EventHotKeyRef = ptr::null_mut();
        unsafe {
            let target = GetApplicationEventTarget();
            let spec = EventTypeSpec {
                event_class: K_EVENT_CLASS_KEYBOARD,
                event_kind: K_EVENT_HOT_KEY_PRESSED,
            };
            let _ = InstallEventHandler(
                target,
                hotkey_callback,
                1,
                &spec,
                ptr::null_mut(),
                &mut handler_ref,
            );
            let (vk, mods) = configured_hotkey();
            let id = EventHotKeyID {
                signature: GLINT_HOTKEY_SIG,
                id: 1,
            };
            let _ = RegisterEventHotKey(vk, mods, id, target, 0, &mut hotkey_ref);
        }

        // 2. Install macOS Menu Bar NSStatusItem
        let status_bar = NSStatusBar::systemStatusBar();
        let status_item = status_bar.statusItemWithLength(NSVariableStatusItemLength);
        let target = GlintStatusBarTarget::new(mtm);

        if let Some(button) = status_item.button(mtm) {
            let sym_name = NSString::from_str("magnifyingglass");
            let desc = NSString::from_str("Glint Search");
            if let Some(img) =
                NSImage::imageWithSystemSymbolName_accessibilityDescription(&sym_name, Some(&desc))
            {
                img.setTemplate(true);
                button.setImage(Some(&img));
            } else {
                button.setTitle(&NSString::from_str("Glint"));
            }
            let tip = NSString::from_str(&format!("Glint ({})", hotkey_display_label()));
            button.setToolTip(Some(&tip));
        }

        let menu = NSMenu::new(mtm);
        unsafe {
            let toggle_title =
                NSString::from_str(&format!("Show / Hide Glint ({})", hotkey_display_label()));
            let item_toggle = NSMenuItem::initWithTitle_action_keyEquivalent(
                mtm.alloc(),
                &toggle_title,
                Some(sel!(onToggleGlint:)),
                &NSString::from_str(""),
            );
            item_toggle.setTarget(Some(&target));
            menu.addItem(&item_toggle);

            let item_history = NSMenuItem::initWithTitle_action_keyEquivalent(
                mtm.alloc(),
                &NSString::from_str("Search History…"),
                Some(sel!(onShowHistory:)),
                &NSString::from_str(""),
            );
            item_history.setTarget(Some(&target));
            menu.addItem(&item_history);

            let item_preview = NSMenuItem::initWithTitle_action_keyEquivalent(
                mtm.alloc(),
                &NSString::from_str("Toggle Preview Pane"),
                Some(sel!(onTogglePreview:)),
                &NSString::from_str(""),
            );
            item_preview.setTarget(Some(&target));
            menu.addItem(&item_preview);

            let item_reindex = NSMenuItem::initWithTitle_action_keyEquivalent(
                mtm.alloc(),
                &NSString::from_str("Re-index Filesystem"),
                Some(sel!(onReindex:)),
                &NSString::from_str(""),
            );
            item_reindex.setTarget(Some(&target));
            menu.addItem(&item_reindex);

            menu.addItem(&NSMenuItem::separatorItem(mtm));

            let item_quit = NSMenuItem::initWithTitle_action_keyEquivalent(
                mtm.alloc(),
                &NSString::from_str("Quit Glint"),
                Some(sel!(onQuit:)),
                &NSString::from_str("q"),
            );
            item_quit.setTarget(Some(&target));
            menu.addItem(&item_quit);
        }

        status_item.setMenu(Some(&menu));

        HANDLES.with(|slot| {
            *slot.borrow_mut() = Some(StatusBarHandles {
                _status_item: status_item,
                _target: target,
                _handler_ref: handler_ref,
                _hotkey_ref: hotkey_ref,
            });
        });
    }

    /// Returns true if Glint is currently the active foreground app with a visible main window.
    pub fn is_window_visible_and_active() -> bool {
        let Some(mtm) = MainThreadMarker::new() else {
            return false;
        };
        let app = NSApplication::sharedApplication(mtm);
        if !app.isActive() {
            return false;
        }
        let windows = app.windows();
        for i in 0..windows.count() {
            let win = windows.objectAtIndex(i);
            if win.canBecomeKeyWindow() && win.isVisible() && !win.isMiniaturized() {
                return true;
            }
        }
        false
    }

    /// Bring Glint to the foreground and focus its search window.
    pub fn show_and_focus_app() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        app.unhide(None);
        #[allow(deprecated)]
        app.activateIgnoringOtherApps(true);
        let windows = app.windows();
        for i in 0..windows.count() {
            let win = windows.objectAtIndex(i);
            if win.canBecomeKeyWindow() {
                if win.isMiniaturized() {
                    win.deminiaturize(None);
                }
                win.makeKeyAndOrderFront(None);
            }
        }
    }

    /// Hide Glint cleanly to the menu bar, restoring focus to the previous app.
    pub fn hide_app() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        app.hide(None);
    }
}

/// Initializes the macOS global hotkey (`⌥Space`) and Menu Bar icon.
/// Skipped automatically when `GPUI_KIT_DRIVER` is active.
pub fn init_macos_integration() -> Receiver<MacEvent> {
    let (tx, rx) = mpsc::channel();
    let _ = EVENT_TX.set(tx);
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        imp::install_native_integration();
    }
    rx
}

pub fn toggle_visibility() -> bool {
    #[cfg(target_os = "macos")]
    {
        if imp::is_window_visible_and_active() {
            imp::hide_app();
            false
        } else {
            imp::show_and_focus_app();
            true
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn show_and_focus() {
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        imp::show_and_focus_app();
    }
}

pub fn hide_to_menubar() {
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        imp::hide_app();
    }
}
