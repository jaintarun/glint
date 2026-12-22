//! Native macOS integration for Glint:
//! - True menu bar accessory app (`NSApplicationActivationPolicyAccessory` + `LSUIElement=true`):
//!   never appears in the Dock, `⌘Tab` App Switcher, or Mission Control.
//! - Zero-Accessibility-permission global hotkey powered by Carbon's `RegisterEventHotKey`
//!   with live re-registration, conflict reporting, and recording suspension.
//! - Native `NSStatusBar` menu bar icon (SF Symbol `magnifyingglass`) with dynamic shortcut label.
//! - Active-Space / full-screen-auxiliary show/focus and clean dismiss returning focus to the previous app.

use std::sync::OnceLock;

use async_channel::{Receiver, Sender};

use crate::settings::HotkeySpec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacEvent {
    FocusSearch,
    ShowHistory,
    TogglePreview,
    OpenSettings,
    Reindex,
    Quit,
}

static EVENT_TX: OnceLock<Sender<MacEvent>> = OnceLock::new();

fn emit(ev: MacEvent) {
    if let Some(tx) = EVENT_TX.get() {
        let _ = tx.try_send(ev);
    }
}

/// Returns true when running inside `gpui-kit`'s automated offscreen driver.
pub fn is_driver_mode() -> bool {
    std::env::var_os("GPUI_KIT_DRIVER").is_some()
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{HotkeySpec, MacEvent, emit};
    use std::cell::RefCell;
    use std::ffi::c_void;
    use std::ptr;

    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
    use objc2_app_kit::{
        NSApplication, NSImage, NSMenu, NSMenuItem, NSStatusBar, NSStatusItem,
        NSVariableStatusItemLength,
    };
    use objc2_foundation::{NSObject, NSObjectProtocol, NSString};

    // NSApplicationActivationPolicyAccessory = 1
    const NS_ACTIVATION_POLICY_ACCESSORY: isize = 1;
    // NSWindowCollectionBehaviorMoveToActiveSpace (1<<1) | Transient (1<<3) | FullScreenAuxiliary (1<<8)
    const LAUNCHER_COLLECTION_BEHAVIOR: usize = (1 << 1) | (1 << 3) | (1 << 8);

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
    const EVENT_HOTKEY_EXISTS_ERR: i32 = -9878;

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
        fn UnregisterEventHotKey(in_hot_key: EventHotKeyRef) -> i32;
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

            #[unsafe(method(onOpenSettings:))]
            fn on_open_settings(&self, _sender: Option<&AnyObject>) {
                show_and_focus_app();
                emit(MacEvent::OpenSettings);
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
        status_item: Retained<NSStatusItem>,
        toggle_item: Retained<NSMenuItem>,
        _target: Retained<GlintStatusBarTarget>,
        _handler_ref: EventHandlerRef,
        hotkey_ref: EventHotKeyRef,
        active_spec: Option<HotkeySpec>,
        next_hotkey_id: u32,
    }

    thread_local! {
        static HANDLES: RefCell<Option<StatusBarHandles>> = const { RefCell::new(None) };
    }

    fn format_toggle_menu_title(spec: Option<HotkeySpec>) -> String {
        match spec {
            Some(s) => format!("Show / Hide Glint ({})", s.display_label()),
            None => "Show / Hide Glint".to_string(),
        }
    }

    fn format_tooltip(spec: Option<HotkeySpec>) -> String {
        match spec {
            Some(s) => format!("Glint ({})", s.display_label()),
            None => "Glint".to_string(),
        }
    }

    /// Enforce `NSApplicationActivationPolicyAccessory` so Glint never shows in the Dock or `⌘Tab`.
    pub fn enforce_accessory_policy() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        unsafe {
            let _: Bool = msg_send![&app, setActivationPolicy: NS_ACTIVATION_POLICY_ACCESSORY];
        }
    }

    /// Configure Glint's windows to appear cleanly over any Space / full-screen app without
    /// entering Mission Control or dragging the user back to an old Space.
    pub fn configure_launcher_windows() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        let windows = app.windows();
        for i in 0..windows.count() {
            let win = windows.objectAtIndex(i);
            if win.canBecomeKeyWindow() {
                unsafe {
                    let _: () =
                        msg_send![&win, setCollectionBehavior: LAUNCHER_COLLECTION_BEHAVIOR];
                    // Keep standard shadow & hide on app deactivate managed explicitly by GlintApp
                    let _: () = msg_send![&win, setHidesOnDeactivate: Bool::NO];
                }
            }
        }
    }

    pub fn install_native_integration(initial_hotkey: Option<HotkeySpec>) -> Result<(), String> {
        let Some(mtm) = MainThreadMarker::new() else {
            return Ok(());
        };

        enforce_accessory_policy();

        // 1. Install Carbon global hotkey handler + register initial shortcut
        let mut handler_ref: EventHandlerRef = ptr::null_mut();
        let mut hotkey_ref: EventHotKeyRef = ptr::null_mut();
        let mut reg_result: Result<(), String> = Ok(());
        let mut registered_spec: Option<HotkeySpec> = None;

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
            if let Some(hk) = initial_hotkey {
                let id = EventHotKeyID {
                    signature: GLINT_HOTKEY_SIG,
                    id: 1,
                };
                let status = RegisterEventHotKey(
                    hk.key_code,
                    hk.modifiers,
                    id,
                    target,
                    0,
                    &mut hotkey_ref,
                );
                if status == 0 {
                    registered_spec = Some(hk);
                } else {
                    hotkey_ref = ptr::null_mut();
                    reg_result = Err(format_carbon_error(status));
                }
            }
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
            let tip = NSString::from_str(&format_tooltip(registered_spec));
            button.setToolTip(Some(&tip));
        }

        let menu = NSMenu::new(mtm);
        let toggle_item = unsafe {
            let toggle_title = NSString::from_str(&format_toggle_menu_title(registered_spec));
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
                &NSString::from_str("Toggle Preview Pane (⌥P)"),
                Some(sel!(onTogglePreview:)),
                &NSString::from_str(""),
            );
            item_preview.setTarget(Some(&target));
            menu.addItem(&item_preview);

            let item_settings = NSMenuItem::initWithTitle_action_keyEquivalent(
                mtm.alloc(),
                &NSString::from_str("Shortcut & Launcher Settings…"),
                Some(sel!(onOpenSettings:)),
                &NSString::from_str(","),
            );
            item_settings.setTarget(Some(&target));
            menu.addItem(&item_settings);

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

            item_toggle
        };

        status_item.setMenu(Some(&menu));

        HANDLES.with(|slot| {
            *slot.borrow_mut() = Some(StatusBarHandles {
                status_item,
                toggle_item,
                _target: target,
                _handler_ref: handler_ref,
                hotkey_ref,
                active_spec: registered_spec,
                next_hotkey_id: 2,
            });
        });

        reg_result
    }

    fn format_carbon_error(status: i32) -> String {
        if status == EVENT_HOTKEY_EXISTS_ERR {
            "Shortcut is already in use by macOS or another application.".to_string()
        } else {
            format!("macOS could not register this shortcut (OSStatus {status}).")
        }
    }

    fn refresh_menubar_labels(h: &StatusBarHandles, spec: Option<HotkeySpec>) {
        if let Some(mtm) = MainThreadMarker::new() {
            if let Some(button) = h.status_item.button(mtm) {
                let tip = NSString::from_str(&format_tooltip(spec));
                button.setToolTip(Some(&tip));
            }
            let title = NSString::from_str(&format_toggle_menu_title(spec));
            h.toggle_item.setTitle(&title);
        }
    }

    /// Temporarily unregister the active Carbon hotkey while the user is recording a new shortcut.
    pub fn suspend_global_hotkey() {
        HANDLES.with(|slot| {
            let mut guard = slot.borrow_mut();
            let Some(h) = guard.as_mut() else { return };
            if !h.hotkey_ref.is_null() {
                unsafe {
                    let _ = UnregisterEventHotKey(h.hotkey_ref);
                }
                h.hotkey_ref = ptr::null_mut();
            }
        });
    }

    /// Live-swap the macOS Carbon global hotkey (zero restart required).
    /// On conflict/failure, restores the previous active hotkey and returns an error message.
    pub fn update_global_hotkey(new_spec: Option<HotkeySpec>) -> Result<(), String> {
        HANDLES.with(|slot| {
            let mut guard = slot.borrow_mut();
            let Some(h) = guard.as_mut() else {
                return Ok(());
            };

            let prev_spec = h.active_spec;
            if !h.hotkey_ref.is_null() {
                unsafe {
                    let _ = UnregisterEventHotKey(h.hotkey_ref);
                }
                h.hotkey_ref = ptr::null_mut();
            }

            let Some(spec) = new_spec else {
                h.active_spec = None;
                refresh_menubar_labels(h, None);
                return Ok(());
            };

            let id = EventHotKeyID {
                signature: GLINT_HOTKEY_SIG,
                id: h.next_hotkey_id,
            };
            h.next_hotkey_id = h.next_hotkey_id.wrapping_add(1).max(1);
            let mut new_ref: EventHotKeyRef = ptr::null_mut();
            let status = unsafe {
                RegisterEventHotKey(
                    spec.key_code,
                    spec.modifiers,
                    id,
                    GetApplicationEventTarget(),
                    0,
                    &mut new_ref,
                )
            };
            if status == 0 {
                h.hotkey_ref = new_ref;
                h.active_spec = Some(spec);
                refresh_menubar_labels(h, Some(spec));
                Ok(())
            } else {
                // Roll back to previous working hotkey so the user is never stranded.
                if let Some(prev) = prev_spec {
                    let rb_id = EventHotKeyID {
                        signature: GLINT_HOTKEY_SIG,
                        id: h.next_hotkey_id,
                    };
                    h.next_hotkey_id = h.next_hotkey_id.wrapping_add(1).max(1);
                    let mut rb_ref: EventHotKeyRef = ptr::null_mut();
                    let rb_status = unsafe {
                        RegisterEventHotKey(
                            prev.key_code,
                            prev.modifiers,
                            rb_id,
                            GetApplicationEventTarget(),
                            0,
                            &mut rb_ref,
                        )
                    };
                    if rb_status == 0 {
                        h.hotkey_ref = rb_ref;
                        h.active_spec = Some(prev);
                        refresh_menubar_labels(h, Some(prev));
                    }
                }
                Err(format_carbon_error(status))
            }
        })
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

    /// Bring Glint to the foreground on the active Space and focus its search window.
    pub fn show_and_focus_app() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        enforce_accessory_policy();
        configure_launcher_windows();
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

    pub fn is_app_hidden() -> bool {
        let Some(mtm) = MainThreadMarker::new() else {
            return false;
        };
        let app = NSApplication::sharedApplication(mtm);
        if app.isHidden() {
            return true;
        }
        let windows = app.windows();
        for i in 0..windows.count() {
            let win = windows.objectAtIndex(i);
            if win.canBecomeKeyWindow() && win.isVisible() {
                return false;
            }
        }
        true
    }

    /// Hide Glint completely (out of sight, out of Dock/Cmd+Tab), restoring focus to the previous app.
    pub fn hide_app() {
        let Some(mtm) = MainThreadMarker::new() else {
            return;
        };
        let app = NSApplication::sharedApplication(mtm);
        let windows = app.windows();
        for i in 0..windows.count() {
            let win = windows.objectAtIndex(i);
            if win.canBecomeKeyWindow() {
                win.orderOut(None);
            }
        }
        app.hide(None);
    }
}

/// Initializes the macOS Accessory policy, global hotkey, and Menu Bar icon.
/// Skipped automatically when `GPUI_KIT_DRIVER` is active.
pub fn init_macos_integration(
    initial_hotkey: Option<HotkeySpec>,
) -> (Receiver<MacEvent>, Option<String>) {
    let (tx, rx) = async_channel::unbounded();
    let _ = EVENT_TX.set(tx);
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        let err = imp::install_native_integration(initial_hotkey).err();
        return (rx, err);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = initial_hotkey;
    (rx, None)
}

pub fn enforce_accessory_and_launcher_windows() {
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        imp::enforce_accessory_policy();
        imp::configure_launcher_windows();
    }
}

pub fn suspend_global_hotkey() {
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        imp::suspend_global_hotkey();
    }
}

pub fn update_global_hotkey(new_spec: Option<HotkeySpec>) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        return imp::update_global_hotkey(new_spec);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = new_spec;
    Ok(())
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

pub fn is_hidden() -> bool {
    #[cfg(target_os = "macos")]
    {
        !is_driver_mode() && imp::is_app_hidden()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

pub fn hide_to_menubar() {
    #[cfg(target_os = "macos")]
    if !is_driver_mode() {
        imp::hide_app();
    }
}
