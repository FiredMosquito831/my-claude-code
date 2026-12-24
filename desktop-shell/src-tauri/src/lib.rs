//! The My Claude Code desktop window.
//!
//! It renders one URL: the admin dashboard the MCC server already serves.
//! There is no product surface here and there is deliberately no second copy
//! of any decision Python already makes -- where the configuration lives,
//! which port to use, which URL to load, how long to wait for a restart. All
//! of that arrives in one JSON document from `mcc-desktop --print-status`.
//!
//! What lives here, and nowhere else, is the window: a splash while the
//! answer is being fetched, a tray icon, a single-instance guard, remembered
//! geometry, and the lifecycle controller that decides between attaching to a
//! healthy server, starting one, explaining a port conflict, or installing MCC.
//!
//! From 6.61.0 all of that deciding lives in one pure function --
//! `controller::step` -- run on one tick by [`run_controller`]. The seven
//! `wait_for_*` loops it replaced each owned a piece of the timing, and six of
//! them could reach a page with no loop behind it.
//!
//! Contracts this file is answerable for: C1 (nothing is resolved here),
//! C4 (nothing under the configuration directory is written), C5 (no
//! updater), C8 (the pages it serves itself never fetch), C9 (every budget
//! comes from the status document).

pub mod activation;
pub mod controller;
pub mod health;
pub mod install;
pub mod notify;
pub mod process;
pub mod rescue;
pub mod status;
pub mod swap;
pub mod ui;
pub mod update_progress;
pub mod window_state;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::webview::{PageLoadEvent, WebviewWindowBuilder};
use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindow, WindowEvent, Wry};

use crate::controller::Effect;
use crate::status::Status;
use crate::ui::Page;

/// The single windows label. One window, one label, everywhere.
const MAIN_WINDOW: &str = "main";

/// Injected into every document this window loads.
///
/// The dashboard's Update button reads `window.__mccShellWatching` and, when
/// it is set, tells the server that the caller owns the restart -- so
/// `apply-upgrade.ps1` installs and exits and this window's next tick starts
/// the new server. The same page in a browser tab does not see it, and the
/// helper restarts exactly as it did before (GAP-3, decision Q4).
const SHELL_MARKER_SCRIPT: &str = "window.__mccShellWatching = true;";

/// The release this binary was built from, stamped in by `shell-release.yml`
/// (`MCC_SHELL_RELEASE_TAG`), and printed by `--version`.
///
/// `option_env!` rather than `env!`: a developer build has no release to name,
/// and refusing to compile without one would mean this window could only be
/// built in CI. `None` is "I do not know what I am", and a window that does
/// not know what it is never claims to be stale -- asking Python to replace a
/// binary on a guess is exactly the wrong response to missing information.
pub const RELEASE_TAG: Option<&str> = option_env!("MCC_SHELL_RELEASE_TAG");

/// Whether the wheel on this machine pins a different release of this window.
///
/// The comparison BUG-0 needed and nothing more: two strings, from two places
/// that are updated by two different mechanisms. Unknown on either side means
/// no. A trimmed comparison because a tag that arrives with a newline is the
/// same tag.
pub fn shell_is_stale(compiled: Option<&str>, pinned: Option<&str>) -> bool {
    match (compiled, pinned) {
        (Some(compiled), Some(pinned)) => {
            let (compiled, pinned) = (compiled.trim(), pinned.trim());
            !compiled.is_empty() && !pinned.is_empty() && compiled != pinned
        }
        _ => false,
    }
}

/// First-paint size, used only until the status document says what the
/// operator configured. Not a configuration value: nothing about the config
/// directory, the port or the URL is decided here (C1).
///
/// It matches `DESKTOP_WINDOW_WIDTH`/`HEIGHT`'s own default deliberately --
/// "by default it should start 1400x900" -- so the window does not visibly
/// resize itself a second after opening on the overwhelmingly common machine
/// where the operator has not changed either setting.
const FIRST_PAINT_WIDTH: f64 = 1400.0;
const FIRST_PAINT_HEIGHT: f64 = 900.0;

/// The tray mark, compiled in. The tray has to exist before any status has
/// been read, so it cannot come from a file the installer may not have put
/// anywhere yet.
const TRAY_ICON: &[u8] = include_bytes!("../icons/tray-icon.png");

/// How long to let a freshly navigated local page define its receiver before
/// pushing state at it. The push is idempotent and the page also picks up a
/// pending state on load, so this is a smoothing delay, not a correctness one.
const PAGE_SETTLE: Duration = Duration::from_millis(500);

/// Set to a non-empty value to launch a window that does not join the
/// single-instance group.
///
/// Test-only, and it exists for exactly one reason: verifying a change to this
/// shell means running a *second* shell on a machine where the developer's own
/// is already open, and `tauri-plugin-single-instance` would otherwise hand
/// the launch straight to that one -- so the build under test never runs and
/// the proof is of the wrong binary. A launch with this set registers no
/// handler and signals nothing, so the already-running window is not disturbed
/// either. It is the same family of override as `MCC_SHELL_DESKTOP_COMMAND`
/// and the window-state directory: nothing a normal launch reads.
pub const SEPARATE_INSTANCE_ENV: &str = "MCC_SHELL_SEPARATE_INSTANCE";

/// How long a process started by "Restart now" waits before it does anything.
///
/// Not a cosmetic pause. The window that presses that button is holding the
/// single-instance group: `tauri-plugin-single-instance` registers a mutex and
/// a hidden window under the app identifier, and a second launch that finds
/// that window hands its arguments to it and *exits*. So a staged binary
/// started while the old one is still shutting down would hand itself straight
/// back to the process it was meant to replace, and the user would be left
/// with no window and an update that did not happen.
///
/// The old process sets this on the child and then exits; the child waits it
/// out before it builds anything. It is bounded and short: the parent's exit
/// is `app.exit(0)` on a window that has already saved its geometry.
///
/// The other handover -- an ordinary launch finding a `.new` beside it -- does
/// not need this and does not set it: that parent has not registered anything
/// yet, because the swap runs before the Tauri builder.
pub const SWAP_DELAY_ENV: &str = "MCC_SHELL_SWAP_DELAY_MS";

/// The delay `SWAP_DELAY_ENV` asks for, clamped to something a person will sit
/// through. Anything unreadable is no delay at all.
pub fn swap_delay(raw: Option<&str>) -> Duration {
    let millis = raw
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(0)
        .min(10_000);
    Duration::from_millis(millis)
}

/// Whether this launch should stand apart from the single-instance group.
pub fn separate_instance(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| !value.trim().is_empty())
}

static RETRY_REQUESTED: AtomicBool = AtomicBool::new(false);
/// Whether the user pressed "Take port" (decision Q1). Only ever offered for a
/// holder Python identified, by process, as one of MCC's own.
static TAKE_PORT_REQUESTED: AtomicBool = AtomicBool::new(false);
/// The page this window is currently showing, kept so a reload can be answered
/// with the same one.
///
/// BUG-2, and it is worth spelling out. Every page here was *pushed* into the
/// document with `eval`; a reload -- F5, Ctrl+R, or a webview that reloaded
/// itself -- threw the pushed state away and left a window that said "Checking
/// the server..." over a loop that was in fact working. The page now asks for
/// the current state on load (`shell_page`) and the shell re-pushes it when a
/// load finishes, so the two halves cannot disagree. `None` means the window is
/// showing the dashboard, which is not this shell's page to restore.
static CURRENT_PAGE: Mutex<Option<Page>> = Mutex::new(None);
/// Installs run in this session that did not end with a runnable
/// `mcc-desktop`. Reset by the first status read that works.
static INSTALLS_RUN: AtomicU32 = AtomicU32::new(0);
/// The installer's last word, kept so the page that gives up can quote it
/// rather than showing a spinner over nothing.
static LAST_INSTALL_LINE: Mutex<String> = Mutex::new(String::new());
/// Where the last install's transcript went, so the page can name it.
static LAST_INSTALL_LOG: Mutex<Option<String>> = Mutex::new(None);
/// Whether closing the window hides it instead of ending the app. Read from
/// the status document on every status read; `false` until one has been read,
/// so a window that has learned nothing yet still closes when told to.
static CLOSE_TO_TRAY: AtomicBool = AtomicBool::new(false);
static TRAY_BUILT: AtomicBool = AtomicBool::new(false);
/// Whether a verified replacement for this binary is staged and waiting for a
/// restart, and which release it is. Set once, by the thread that ran
/// `mcc-desktop --ensure-shell`.
static UPDATE_STAGED: AtomicBool = AtomicBool::new(false);
static STAGED_TAG: Mutex<Option<String>> = Mutex::new(None);
/// Whether the pin has already been compared with this build's tag. Once per
/// launch: the answer cannot change while the process runs, and re-running a
/// download every tick would be a denial of service on the release page.
static SHELL_PIN_CHECKED: AtomicBool = AtomicBool::new(false);
/// Whether this launch has already applied the configured window size. The
/// geometry rules are per *launch*, not per tick -- a window that
/// re-centred itself every five seconds would be worse than one that opened in
/// the wrong place.
static GEOMETRY_APPLIED: AtomicBool = AtomicBool::new(false);
/// This process's own executable, resolved once and after any rename the swap
/// step made, so `--ensure-shell` is pointed at the file that is actually
/// running.
static EXE_PATH: OnceLock<PathBuf> = OnceLock::new();
/// Whether this launch was asked to forget the remembered geometry. Read in
/// `setup()`, which is the first place the data directory is known.
static RESET_WINDOW: AtomicBool = AtomicBool::new(false);
static ACTIVATION_STARTED: AtomicBool = AtomicBool::new(false);
static QUITTING: AtomicBool = AtomicBool::new(false);

/// The configuration directory Python last reported, and the file it is
/// remembered in.
///
/// The shell resolves nothing (C1), so this is not a resolution: it is the
/// last answer `mcc-desktop --print-status` gave. It has to be remembered
/// because the one moment the shell most needs it is the moment it cannot ask
/// -- `mcc-desktop` is not runnable, which is exactly when an update helper
/// may be rewriting the shims, and reading its receipt is the difference
/// between waiting for that helper and racing it. Kept in the shell's own data
/// directory, never under the configuration directory (C4).
static LAST_CONFIG_DIR: Mutex<Option<String>> = Mutex::new(None);
const LAST_CONFIG_DIR_FILE: &str = "last-config-dir.txt";

static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
static LOCAL_URL: OnceLock<String> = OnceLock::new();
static TRAY_STATUS_ITEM: Mutex<Option<MenuItem<Wry>>> = Mutex::new(None);
static TRAY_UPDATE_ITEM: Mutex<Option<MenuItem<Wry>>> = Mutex::new(None);
static TRAY_SERVERS_ITEM: Mutex<Option<MenuItem<Wry>>> = Mutex::new(None);
/// The busy banner currently over the dashboard, kept so a reload of the
/// dashboard (F5, or the page reloading itself) gets it back. `None` whenever
/// the server is not slow. 7.71.0.
static BUSY_BANNER: Mutex<Option<String>> = Mutex::new(None);
/// The last notification's sentence, repeated in the window until it has been
/// shown on a dashboard once -- the dashboard a rescue ends on is a fresh page
/// load, which would otherwise lose the banner the moment it appeared.
static NOTICE: Mutex<Option<(String, bool)>> = Mutex::new(None);

// -- commands the page may call -------------------------------------------

/// The Retry button. The only thing the user can ask of this window that the
/// window itself has to act on.
#[tauri::command]
fn shell_retry() {
    RETRY_REQUESTED.store(true, Ordering::SeqCst);
}

/// Called once by every page this shell serves, so a broken control channel
/// is visible in the window rather than only in a log nobody opens.
#[tauri::command]
fn shell_ready() -> bool {
    true
}

/// The page the controller is on, asked for by the document as it loads.
///
/// The other half of BUG-2's fix. A pushed state is lost by a reload; a state
/// the page *pulls* cannot be. Both halves are kept because they answer
/// different races -- this one covers a document that loaded before Rust
/// noticed, and the re-push in `on_page_load` covers a document that loaded
/// while Rust was between ticks.
#[tauri::command]
fn shell_page() -> Option<Page> {
    CURRENT_PAGE.lock().ok().and_then(|guard| guard.clone())
}

/// The "Take port" button. Decision Q1: it is only ever rendered for a holder
/// identified as MCC's own, and all it does is bring the next start forward --
/// the kill is the server's own `SERVER_PORT_TAKEOVER`, inside `mcc-server`,
/// where it belongs.
#[tauri::command]
fn shell_take_port() {
    TAKE_PORT_REQUESTED.store(true, Ordering::SeqCst);
    RETRY_REQUESTED.store(true, Ordering::SeqCst);
}

// -- window plumbing -------------------------------------------------------

fn data_dir(app: &AppHandle) -> PathBuf {
    DATA_DIR
        .get_or_init(|| {
            // The override exists for the release smoke, which must exercise a
            // real window without disturbing the geometry of the one the
            // developer actually uses.
            if let Ok(raw) = std::env::var(window_state::DATA_DIR_ENV) {
                if !raw.trim().is_empty() {
                    return PathBuf::from(raw);
                }
            }
            app.path()
                .app_data_dir()
                .unwrap_or_else(|_| std::env::temp_dir().join("my-claude-code-shell"))
        })
        .clone()
}

/// Remember where the window is -- but only while it is somewhere (BUG-7).
///
/// The guard is the fix. Tray **Quit** called this on a window a close-to-tray
/// had already hidden, and Windows answers `inner_size` and `outer_position`
/// for a hidden, minimized window with `0x0` at `-32000, -32000`. Those values
/// were written to `window.json` and restored verbatim on the next launch, so
/// the app came back as a tray icon with no window anywhere on any screen.
/// It happened to this user twice on 2026-09-08.
///
/// Skipping is right and clamping is not: a hidden window has no geometry
/// worth recording, and what is already on disk is the last geometry it really
/// had. A read that fails is treated the same way -- an unanswerable question
/// is not a reason to overwrite a good answer with a guess.
fn save_geometry(window: &WebviewWindow) {
    let Some(directory) = DATA_DIR.get() else {
        return;
    };
    let visible = window.is_visible().unwrap_or(false);
    let minimized = window.is_minimized().unwrap_or(false);
    if !window_state::may_save_geometry(visible, minimized) {
        return;
    }
    let maximized = window.is_maximized().unwrap_or(false);
    let mut state = window_state::WindowState {
        maximized,
        ..window_state::load(&window_state::state_path(directory))
    };
    // A maximized windows inner size is the screen, not the size to restore
    // to, so only an ordinary window updates the remembered geometry.
    if !maximized {
        // The *inner* size, because that is what is restored: an outer size
        // written here and applied as an inner size next launch would grow the
        // window by the height of its own title bar on every run.
        if let Ok(size) = window.inner_size() {
            state.width = Some(size.width);
            state.height = Some(size.height);
        }
        if let Ok(position) = window.outer_position() {
            state.x = Some(position.x);
            state.y = Some(position.y);
        }
    }
    let _ = window_state::save(&window_state::state_path(directory), &state);
}

fn raise(app: &AppHandle) {
    if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

// -- the page ---------------------------------------------------------------

/// Show one of the shells own pages, navigating back from the dashboard if
/// that is where the window currently is.
fn show_page(window: &WebviewWindow, page: &Page) {
    remember_page(Some(page.clone()));
    // A page of the shell's own replaces the dashboard, and the busy banner
    // with it.
    set_busy_banner(None);
    let local = LOCAL_URL.get().cloned().unwrap_or_default();
    let current = window.url().map(|url| url.to_string()).unwrap_or_default();
    let elsewhere = current != local;
    if elsewhere && !local.is_empty() {
        if let Ok(parsed) = url::Url::parse(&local) {
            let _ = window.navigate(parsed);
            std::thread::sleep(PAGE_SETTLE);
        }
    }
    let _ = window.eval(ui::render_script(page));
}

/// Record the page the window is on, for a reload to ask about.
fn remember_page(page: Option<Page>) {
    if let Ok(mut guard) = CURRENT_PAGE.lock() {
        *guard = page;
    }
}

/// Re-push the current page after a document finished loading.
///
/// A reload lands here, and so does the navigation back from the dashboard.
/// Idempotent by construction: the page renders whatever it is given.
fn repush_current_page(window: &WebviewWindow) {
    let Some(page) = shell_page() else {
        return;
    };
    let _ = window.eval(ui::render_script(&page));
}

fn append_output(window: &WebviewWindow, line: &str) {
    let _ = window.eval(ui::append_output_script(line));
}

/// Whether the window is showing the dashboard at `admin_url` right now -- a
/// prefix test, so the dashboard's own `#view` routes still count.
fn is_on_dashboard(window: &WebviewWindow, admin_url: &str) -> bool {
    let wanted = admin_url.trim().trim_end_matches('/');
    if wanted.is_empty() {
        return false;
    }
    window
        .url()
        .map(|url| url.to_string())
        .is_ok_and(|current| current.starts_with(wanted))
}

fn set_busy_banner(message: Option<String>) {
    if let Ok(mut guard) = BUSY_BANNER.lock() {
        *guard = message;
    }
}

/// Keep the dashboard on screen under the busy banner (rescue spec rows 5-6).
/// On a window that is not on the dashboard the same sentence is the busy
/// page. Never a navigation away from the dashboard.
fn show_busy(window: &WebviewWindow, admin_url: &str, message: &str) {
    if is_on_dashboard(window, admin_url) {
        set_busy_banner(Some(message.to_owned()));
        let _ = window.eval(ui::banner_script(ui::Banner::Busy, message));
    } else {
        show_page(
            window,
            &Page::Busy {
                message: message.to_owned(),
            },
        );
    }
}

fn clear_busy(window: &WebviewWindow) {
    set_busy_banner(None);
    let _ = window.eval(ui::clear_banner_script(ui::Banner::Busy));
}

/// Put the banners back after a document finished loading: the busy banner on
/// a reloaded dashboard, and the last notification until a dashboard has
/// shown it once.
fn reinject_banners(window: &WebviewWindow, on_dashboard: bool) {
    if on_dashboard {
        let busy = BUSY_BANNER.lock().ok().and_then(|guard| guard.clone());
        if let Some(message) = busy {
            let _ = window.eval(ui::banner_script(ui::Banner::Busy, &message));
        }
    }
    let notice = NOTICE.lock().ok().and_then(|mut guard| {
        let (message, shown) = guard.as_mut()?;
        if *shown {
            return None;
        }
        if on_dashboard {
            *shown = true;
        }
        Some(message.clone())
    });
    if let Some(message) = notice {
        let _ = window.eval(ui::banner_script(ui::Banner::Notice, &message));
    }
}

/// Say `message` to the user, the three ways `notify.rs` describes: natively
/// where the app can attribute it to itself, in the window, and in the shell
/// transcript. The native half runs on a thread of its own and never holds up
/// the tick.
fn announce(window: &WebviewWindow, log: &Path, message: &str) {
    process::append_line(log, &stamped(&format!("-- notification: {message} --")));
    if let Ok(mut guard) = NOTICE.lock() {
        *guard = Some((message.to_owned(), false));
    }
    let _ = window.eval(ui::banner_script(ui::Banner::Notice, message));
    let body = message.to_owned();
    let log = log.to_path_buf();
    std::thread::spawn(move || {
        let route = notify::route_here();
        let line = match notify::deliver(&route, &body) {
            Ok(done) => format!("-- notification shown: {done} --"),
            Err(error) => format!("-- notification not shown natively: {error} --"),
        };
        process::append_line(&log, &stamped(&line));
    });
}

/// `[HH:MM:SS UTC] line` -- the window's own transcript lines carry the time
/// they were written, so the phases of a rescue can be read off the file. UTC,
/// because this binary has no time-zone database and must not guess one; the
/// server's own lines in the same file carry local time with their offset.
pub fn stamped(line: &str) -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or_default()
        % 86_400;
    format!(
        "[{:02}:{:02}:{:02} UTC] {line}",
        seconds / 3_600,
        (seconds / 60) % 60,
        seconds % 60
    )
}

/// Load the dashboard itself. The URL is whatever Python said it was (C1).
fn show_dashboard(window: &WebviewWindow, admin_url: &str) {
    remember_page(None);
    match url::Url::parse(admin_url) {
        Ok(parsed) => {
            let _ = window.navigate(parsed);
        }
        Err(error) => show_page(
            window,
            &Page::Error {
                message: format!("The dashboard address {admin_url} could not be read: {error}"),
                server_log: None,
                shell_log: None,
            },
        ),
    }
}

/// Whether a close request should hide the window instead of ending the app.
///
/// Pure, so the rule is a unit test rather than a hand-run of a window that
/// only exists on a desktop. Two inputs, and the second one is the whole
/// subtlety: Quit -- from the tray menu or from this window -- sets `quitting`
/// first, and a quit that got hidden instead of quitting is an app the user
/// cannot close at all.
pub fn should_hide_on_close(close_to_tray: bool, quitting: bool) -> bool {
    close_to_tray && !quitting
}

// -- tray -------------------------------------------------------------------

fn set_tray_status(text: &str) {
    if let Ok(guard) = TRAY_STATUS_ITEM.lock() {
        if let Some(item) = guard.as_ref() {
            let _ = item.set_text(text);
        }
    }
}

/// Say how many stale servers the wheel's own survey found, in the tray.
///
/// Counting is the whole of this binary's part. The decision, the list of
/// pids, and the confirmation that names each one live on the Providers page
/// (7.7.0); clicking this item raises the window onto that page and stops
/// nothing. There is one confirmation UI, and the Rust side never holds the
/// stop decision -- which is the rule the 2026-09-10 near-miss produced, when
/// a plan derived from one socket scan would have stopped two live servers.
fn announce_stale_servers(count: usize) {
    if let Ok(guard) = TRAY_SERVERS_ITEM.lock() {
        if let Some(item) = guard.as_ref() {
            if count == 0 {
                let _ = item.set_text("No stale servers");
                let _ = item.set_enabled(false);
            } else {
                let plural = if count == 1 { "" } else { "s" };
                let _ = item.set_text(format!("Stop {count} stale server{plural}..."));
                let _ = item.set_enabled(true);
            }
        }
    }
}

/// Build the tray once, and only when the operator has one enabled.
///
/// `tray_enabled` is the same switch the Python tray reads. Honouring it is
/// what stops two icons appearing while the Python tray remains the fallback
/// on Windows and macOS.
fn ensure_tray(app: &AppHandle, status: &Status) {
    if !status.tray_enabled || TRAY_BUILT.swap(true, Ordering::SeqCst) {
        return;
    }
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Err(error) = build_tray(&handle) {
            eprintln!("the tray could not be created: {error}");
        }
    });
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let open = MenuItem::with_id(app, "open", "Open My Claude Code", true, None::<&str>)?;
    let status = MenuItem::with_id(app, "status", "Checking the server...", false, None::<&str>)?;
    // Disabled and quiet until there is something staged. The item exists from
    // the start rather than being added later because a tray menu cannot grow
    // an item after it is built, and a menu that changes shape under the
    // cursor is worse than one line that is greyed out.
    let update = MenuItem::with_id(
        app,
        "restart-update",
        "Desktop app is up to date",
        false,
        None::<&str>,
    )?;
    // Created disabled, from the start, for the same reason the update item
    // above is: a Tauri tray menu cannot grow an item after it is built, and a
    // menu that changes shape under the cursor is worse than a greyed line.
    let servers = MenuItem::with_id(
        app,
        "stale-servers",
        "No stale servers",
        false,
        None::<&str>,
    )?;
    // The escape hatch for BUG-7. It is in the tray and not in the window
    // because the whole failure mode is that there is no window to click.
    let reset = MenuItem::with_id(
        app,
        "reset-window",
        "Reset window position",
        true,
        None::<&str>,
    )?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let separator = PredefinedMenuItem::separator(app)?;
    let second_separator = PredefinedMenuItem::separator(app)?;
    let menu = Menu::with_items(
        app,
        &[
            &open,
            &status,
            &separator,
            &update,
            &servers,
            &reset,
            &second_separator,
            &quit,
        ],
    )?;

    let mut builder = TrayIconBuilder::with_id("mcc-shell-tray")
        .tooltip("My Claude Code")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => raise(app),
            "restart-update" => restart_into_staged(app),
            // Raises the window. It never stops anything: the confirmation
            // that names every pid is the dashboard's, and there is one of it.
            "stale-servers" => raise(app),
            "reset-window" => reset_window_position(app),
            "quit" => {
                QUITTING.store(true, Ordering::SeqCst);
                if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
                    save_geometry(&window);
                }
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                raise(tray.app_handle());
            }
        });
    // The tray mark, not the app mark: it carries a 2% margin instead of 10%,
    // which is what makes it legible at the 16-24px a status area draws.
    match tauri::image::Image::from_bytes(TRAY_ICON) {
        Ok(icon) => builder = builder.icon(icon),
        // A tray with the app icon is worse than a tray with the tray icon and
        // far better than no tray at all.
        Err(_) => {
            if let Some(icon) = app.default_window_icon().cloned() {
                builder = builder.icon(icon);
            }
        }
    }
    builder.build(app)?;

    if let Ok(mut guard) = TRAY_UPDATE_ITEM.lock() {
        *guard = Some(update);
    }
    if let Ok(mut guard) = TRAY_SERVERS_ITEM.lock() {
        *guard = Some(servers);
    }
    // A staged update found before the tray existed still has to reach it.
    announce_staged_update();
    if let Ok(mut guard) = TRAY_STATUS_ITEM.lock() {
        *guard = Some(status);
    }
    Ok(())
}

/// Remember the configuration directory a status document named.
fn remember_config_dir(config_dir: &str) {
    if config_dir.trim().is_empty() {
        return;
    }
    if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
        if guard.as_deref() == Some(config_dir) {
            return;
        }
        *guard = Some(config_dir.to_owned());
    }
    if let Some(directory) = DATA_DIR.get() {
        let _ = std::fs::create_dir_all(directory);
        let _ = std::fs::write(directory.join(LAST_CONFIG_DIR_FILE), config_dir);
    }
}

/// The configuration directory Python last named, from this session or the
/// previous one. `None` before the shell has ever read a status document.
fn last_config_dir() -> Option<String> {
    if let Ok(guard) = LAST_CONFIG_DIR.lock() {
        if let Some(directory) = guard.as_deref() {
            return Some(directory.to_owned());
        }
    }
    let directory = DATA_DIR.get()?;
    let remembered = std::fs::read_to_string(directory.join(LAST_CONFIG_DIR_FILE)).ok()?;
    let remembered = remembered.trim();
    if remembered.is_empty() {
        return None;
    }
    if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
        *guard = Some(remembered.to_owned());
    }
    Some(remembered.to_owned())
}

/// The one file every server this window starts writes its output into.
const SERVER_START_LOG: &str = "desktop-server-start.log";

/// The directory this window writes its own transcripts into.
///
/// Derived from `config_dir`, which Python supplies (C1 -- the one path this
/// shell composes, and it composes it from an answer rather than inventing a
/// root). `None` before any status document has named a directory, in which
/// case the temporary directory is used instead: the very first install on a
/// machine happens before any document can be read, and that is exactly the
/// install whose output somebody will want afterwards.
fn shell_log_dir(config_dir: &str) -> Option<PathBuf> {
    let trimmed = config_dir.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(PathBuf::from(trimmed).join("logs"))
}

/// The server-start transcript: every line a server child printed **this
/// launch**, appended. Emptied at the launch's first write (`begin_log`) and
/// capped within a launch (`LOG_MAX_BYTES`); it used to be neither, and
/// reached 40 MB on the machine that reported it.
fn shell_log_path(config_dir: &str) -> Option<PathBuf> {
    shell_log_dir(config_dir).map(|dir| dir.join(SERVER_START_LOG))
}

/// The same, from whichever directory is known -- this session's status
/// document, the one remembered from a previous session, or `%TEMP%`.
fn shell_log_path_now(life: &Lifecycle) -> PathBuf {
    life.status
        .as_ref()
        .and_then(|status| shell_log_path(&status.config_dir))
        .or_else(|| last_config_dir().and_then(|dir| shell_log_path(&dir)))
        .unwrap_or_else(|| std::env::temp_dir().join(SERVER_START_LOG))
}

/// A fresh installer transcript, stamped so two installs never share a file.
fn install_log_path(life: &Lifecycle) -> PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or_default();
    let name = format!("desktop-install-{stamp}.log");
    life.status
        .as_ref()
        .and_then(|status| shell_log_dir(&status.config_dir))
        .or_else(|| last_config_dir().and_then(|dir| shell_log_dir(&dir)))
        .unwrap_or_else(std::env::temp_dir)
        .join(name)
}

// -- installing MCC ---------------------------------------------------------

/// Run the install script, streaming its output into the window.
///
/// Returns the installer's last meaningful line, which is what the page that
/// gives up quotes. A first install is minutes long and the only thing the
/// user has to go on is what the installer itself said.
fn run_install(
    window: &WebviewWindow,
    attempt: u32,
    log_path: PathBuf,
    broken: Option<&str>,
) -> String {
    let command = install::install_command_for_this_machine();
    // D6-Q9: when the launcher is present and unrunnable the page has to say
    // both things -- what is broken, and that it is being reinstalled --
    // because "not installed here yet" is not true of that machine and the
    // user can see that it is not.
    let lead = match broken {
        Some(detail) => format!(
            "{detail} This window is reinstalling it (attempt {attempt} of {}). \
             This takes a few minutes.",
            controller::INSTALL_ATTEMPTS
        ),
        None => format!(
            "My Claude Code is not installed here yet, so this window is \
             installing it (attempt {attempt} of {}). This takes a few \
             minutes the first time.",
            controller::INSTALL_ATTEMPTS
        ),
    };
    show_page(
        window,
        &Page::Installing {
            command: command.display.clone(),
            message: lead,
        },
    );
    set_tray_status("Installing My Claude Code...");
    append_output(
        window,
        &format!("-- writing this transcript to {} --", log_path.display()),
    );
    let mut last = String::new();
    let outcome = process::run_install(&command, Some(log_path), |line| {
        append_output(window, line);
        if !line.trim().is_empty() && !line.starts_with("-- still installing") {
            last = line.to_owned();
        }
    });
    let clean = matches!(outcome, Ok(0));
    let ending = match outcome {
        Ok(0) => "-- install finished, checking again --".to_owned(),
        Ok(code) => format!("-- the installer exited with status {code} --"),
        Err(error) => format!("-- {error} --"),
    };
    append_output(window, &ending);
    // A clean install has nothing to complain about, so the useful last word
    // is the installer's own; anything else is the failure itself.
    if clean { last } else { ending }
}

/// Apply the parts of the status document that shape the window itself.
fn apply_status(window: &WebviewWindow, status: &Status) {
    // Python's answer, used verbatim (C1). Deliberately NOT
    // `minimize_to_tray && tray_enabled`: `tray_enabled` in this document
    // means "should THIS window draw an icon", and it is false on Windows and
    // macOS *because* the Python tray is already drawing one. ANDing them is
    // what made the close button end the app -- and take the tray and the
    // server with it -- on the two platforms that have a tray at all.
    CLOSE_TO_TRAY.store(status.close_to_tray, Ordering::SeqCst);
    announce_stale_servers(
        status
            .other_servers
            .iter()
            .filter(|server| server.is_stale())
            .count(),
    );
    let Some(directory) = DATA_DIR.get() else {
        return;
    };
    apply_window_size(window, directory, status);
}

/// Decide, once per launch, whether the configured size wins over what was
/// remembered -- and apply it if it does (BUG-7).
///
/// Two rules, both the user's, and both broken before 6.60.0:
///
/// * a remembered geometry that is not on any screen, or is below the window's
///   own minimum, is not restored at all: the window opens at the *configured*
///   size, centred. Until now `setup()` restored `0x0` at `-32000, -32000`
///   without looking at it.
/// * a configured size that has changed since this shell last applied it is
///   honoured once, even though something is remembered. Until now
///   `DESKTOP_WINDOW_WIDTH`/`HEIGHT` meant something on the first run and
///   nothing ever again.
///
/// Otherwise the remembered geometry stands, which is what makes dragging the
/// window's corner stick. `last_applied_*` is written whenever the configured
/// size is applied, and it lives in the shell's own state file rather than in
/// `desktop.json` where Python keeps the same idea for Chromium: C4 forbids
/// this binary writing under the configuration directory.
fn apply_window_size(window: &WebviewWindow, directory: &Path, status: &Status) {
    if GEOMETRY_APPLIED.swap(true, Ordering::SeqCst) {
        return;
    }
    let path = window_state::state_path(directory);
    let mut remembered = window_state::load(&path);
    let configured = (
        status.window_width.max(window_state::MIN_WIDTH),
        status.window_height.max(window_state::MIN_HEIGHT),
    );
    if !remembered.configured_size_wins(configured, &work_areas(window)) {
        return;
    }
    let _ = window.set_size(tauri::LogicalSize::new(
        f64::from(configured.0),
        f64::from(configured.1),
    ));
    let _ = window.center();
    remembered.last_applied_width = Some(configured.0);
    remembered.last_applied_height = Some(configured.1);
    // The size is recorded, the position is not: `center()` has not finished
    // when this runs, and the next ordinary save writes the real rectangle.
    remembered.width = Some(configured.0);
    remembered.height = Some(configured.1);
    remembered.x = None;
    remembered.y = None;
    let _ = window_state::save(&path, &remembered);
}

/// The work areas of every connected monitor, in physical pixels.
///
/// The *work* area and not the full bounds, so a window remembered entirely
/// behind the taskbar is treated as unreachable -- which it is. An empty list
/// (no display server, or a query that failed) is passed through as an empty
/// list, and `geometry_is_usable` answers "keep the geometry" rather than
/// pretending it knows better.
fn work_areas(window: &WebviewWindow) -> Vec<window_state::Rect> {
    window
        .available_monitors()
        .unwrap_or_default()
        .iter()
        .map(|monitor| {
            let area = monitor.work_area();
            window_state::Rect {
                x: area.position.x,
                y: area.position.y,
                width: area.size.width,
                height: area.size.height,
            }
        })
        .collect()
}

/// Throw away the remembered geometry and open at the configured size again.
/// The tray's "Reset window position", and what `--reset-window` arranges for
/// the launch that follows it.
fn reset_window_position(app: &AppHandle) {
    if let Some(directory) = DATA_DIR.get() {
        let _ = window_state::clear(&window_state::state_path(directory));
    }
    GEOMETRY_APPLIED.store(false, Ordering::SeqCst);
    if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
        let _ = window.unmaximize();
        let _ = window.set_size(tauri::LogicalSize::new(
            FIRST_PAINT_WIDTH,
            FIRST_PAINT_HEIGHT,
        ));
        let _ = window.center();
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

/// Ask Python to stage the pinned shell, once, when this build is not it.
///
/// The whole of BUG-0's second half. Until 6.60.0 the pin was enforced only by
/// `ShellWindow.create()` -- the Python tray's window factory -- so a user who
/// launched `MyClaudeCode.exe` from the Start Menu, the taskbar, or the
/// Programs-folder install kept whichever shell they first received. This user
/// ran v6.43.0 for fifteen releases while the wheel moved to 6.58.4, and every
/// fix shipped in between was source-only for them.
///
/// What runs here is one command on a thread of its own. It downloads nothing
/// and decides nothing (C5 stands, decision Q5): `mcc-desktop --ensure-shell`
/// does the fetch, both digest checks and the staging, and prints a JSON line.
/// The window's part is to notice the disagreement, to stay out of the way
/// while it is resolved, and to offer the restart that completes it.
fn ensure_shell_if_stale(app: &AppHandle, status: &Status) {
    if !shell_is_stale(RELEASE_TAG, status.shell_release_tag.as_deref()) {
        return;
    }
    if SHELL_PIN_CHECKED.swap(true, Ordering::SeqCst) {
        return;
    }
    let Some(target) = exe_path() else {
        // No path to name and nothing sane to guess at. The dashboard's own
        // Update banner still reports the disagreement.
        eprintln!("the desktop app is out of date, but its own path could not be resolved");
        return;
    };
    let pinned = status.shell_release_tag.clone();
    let handle = app.clone();
    std::thread::spawn(move || {
        match process::ensure_shell(&target) {
            Ok(output) => {
                let staged = serde_json::from_str::<serde_json::Value>(&output)
                    .ok()
                    .and_then(|report| {
                        report
                            .get("restart_required")
                            .and_then(serde_json::Value::as_bool)
                    })
                    .unwrap_or(false);
                if !staged {
                    return;
                }
                if let Ok(mut guard) = STAGED_TAG.lock() {
                    *guard = pinned;
                }
                UPDATE_STAGED.store(true, Ordering::SeqCst);
                let _ = handle.run_on_main_thread(announce_staged_update);
            }
            Err(error) => {
                // Never a page: the window is attached to a working server and
                // a failed background download is not a reason to take the
                // dashboard away from the user.
                eprintln!("the desktop app update could not be staged: {error:?}");
            }
        }
    });
}

/// Put the staged update in front of the user, in the one surface a window
/// showing the dashboard still owns.
///
/// The tray, not a page. Navigating away from the dashboard to announce an
/// update the user has not asked for would be a worse defect than the one this
/// fixes; the dashboard's own Update banner carries the same sentence for
/// anyone looking at the window rather than the tray.
fn announce_staged_update() {
    if !UPDATE_STAGED.load(Ordering::SeqCst) {
        return;
    }
    let tag = STAGED_TAG
        .lock()
        .ok()
        .and_then(|guard| guard.clone())
        .unwrap_or_else(|| "a new version".to_owned());
    if let Ok(guard) = TRAY_UPDATE_ITEM.lock() {
        if let Some(item) = guard.as_ref() {
            let _ = item.set_text(format!(
                "Desktop app update ready -- restart the app to use {tag}"
            ));
            let _ = item.set_enabled(true);
        }
    }
    set_tray_status(&format!("Update ready: restart to use {tag}"));
}

/// Start the staged binary and end this process. The tray's "Restart now".
///
/// Deliberately not a rename: this process is the file that would have to be
/// written over. It starts `MyClaudeCode.exe.new`, which does the three
/// renames itself before it builds anything (`swap::adopt`), at the one moment
/// nothing holds either file open.
fn restart_into_staged(app: &AppHandle) {
    let Some(current) = exe_path() else {
        return;
    };
    let staged = swap::staged_path(&current);
    if !staged.is_file() {
        return;
    }
    if let Some(window) = app.get_webview_window(MAIN_WINDOW) {
        save_geometry(&window);
    }
    match std::process::Command::new(&staged)
        // See `SWAP_DELAY_ENV`: this process still holds the single-instance
        // group, and a child that started now would hand itself back to it.
        .env(SWAP_DELAY_ENV, "2000")
        .spawn()
    {
        Ok(_) => {
            QUITTING.store(true, Ordering::SeqCst);
            app.exit(0);
        }
        Err(error) => eprintln!("the staged desktop app could not be started: {error}"),
    }
}

/// This process's own executable, resolved once -- and after the swap step, so
/// it names the file this process actually answers to.
fn exe_path() -> Option<PathBuf> {
    EXE_PATH
        .get()
        .cloned()
        .or_else(|| std::env::current_exe().ok())
}

/// Start the doorbell watcher, once, on the directory Python named.
fn ensure_activation_watcher(app: &AppHandle, status: &Status) {
    if ACTIVATION_STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let path = activation::activation_path(&status.config_dir);
    let interval = Duration::from_secs_f64(status.activation_poll_seconds.max(0.2));
    let handle = app.clone();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(interval);
            if QUITTING.load(Ordering::SeqCst) {
                return;
            }
            if activation::take_ring(&path) {
                let raised = handle.clone();
                let _ = handle.run_on_main_thread(move || raise(&raised));
            }
        }
    });
}

// -- the lifecycle loop -----------------------------------------------------

/// What a status worker answered. The same cases the blocking
/// `process::print_status_within` match had, kept apart from `Lifecycle` so
/// the classification is a pure function a test can feed every variant.
#[derive(Debug, Clone)]
enum RestatusReply {
    /// The document parsed. Boxed because a parsed `Status` is several times
    /// larger than every other variant.
    Parsed(Box<Status>),
    /// It ran and printed something `parse_status` refused.
    Unparseable(String),
    NotInstalled,
    Broken {
        detail: String,
    },
    Failed {
        code: Option<i32>,
        stderr: String,
    },
    Unrunnable(String),
}

/// Map one status run's result into the reply the tick thread applies.
fn classify_status_run(result: Result<String, process::StatusRunError>) -> RestatusReply {
    match result {
        Ok(raw) => match status::parse_status(&raw) {
            Ok(status) => RestatusReply::Parsed(Box::new(status)),
            Err(error) => RestatusReply::Unparseable(error.to_string()),
        },
        Err(process::StatusRunError::NotInstalled) => RestatusReply::NotInstalled,
        Err(process::StatusRunError::Broken { detail }) => RestatusReply::Broken { detail },
        Err(process::StatusRunError::Failed { code, stderr }) => {
            RestatusReply::Failed { code, stderr }
        }
        Err(process::StatusRunError::Unrunnable(detail)) => RestatusReply::Unrunnable(detail),
    }
}

/// The worker's whole body: run `mcc-desktop --print-status` bounded by the
/// status wall and classify what came back.
fn run_status_read(wall: Duration) -> RestatusReply {
    classify_status_run(process::print_status_within(wall))
}

/// A status read in flight on its own thread (F-SH-1c).
struct PendingRestatus {
    rx: mpsc::Receiver<RestatusReply>,
    /// The observation half of the Effect::Restatus arm's recheck rule.
    recheck_candidate: bool,
    /// The first read of the launch, before any status document existed.
    bootstrap: bool,
}

/// Everything the loop remembers between ticks.
///
/// Deliberately small, and deliberately *not* the state machine: the machine
/// is [`controller::step`], which is pure. This is the sampler that feeds it --
/// the last status document, the last probe, the child this window started,
/// and the clocks the observation is measured against.
struct Lifecycle {
    state: controller::State,
    status: Option<Status>,
    /// The child this window started, if it is still ours to ask about. The
    /// one signal that separates "still coming up" from "gone" while the port
    /// is still free.
    child: Option<process::ServerChild>,
    /// How the last child ended, kept after the child itself is gone.
    last_child_exit: Option<controller::ChildExit>,
    /// Why a present-but-unrunnable mcc-desktop was classified not-installed,
    /// so the page can say both things: what is broken, and that it is being
    /// reinstalled.
    broken_detail: Option<String>,
    /// Servers started since this window last saw a healthy one, and when
    /// the first of them was started. Reset by health, never by a repaint.
    start_attempts: u32,
    first_spawn: Option<Instant>,
    health: controller::Health,
    holder: controller::Holder,
    holder_since: Instant,
    /// When this window last saw the server answer anything at all. The clock
    /// the busy grace is measured on; `None` until the first answer, which is
    /// what keeps a cold start timed exactly as it is today.
    last_healthy: Option<Instant>,
    /// Consecutive probes that came back absent. Reset by any answer, and by
    /// a spawn.
    consecutive_absent: u32,

    // -- the rescue spec's facts (7.71.0) ---------------------------------
    /// `x-mcc-pid` of the last answer of any kind: fact K, fresh on every
    /// healthy tick. Cleared by a spawn -- the next server names itself.
    header_pid: Option<i64>,
    /// The document's own pid for MCC's server, for a server too old to send
    /// the header. Only ever a fallback for `header_pid`.
    status_pid: Option<i64>,
    /// Fact A, re-checked only on a tick where the server did not answer --
    /// an attached window still pays for one `/health` and nothing else
    /// (BUG-4). `None` is "could not tell", and unknown is alive.
    known_alive: Option<bool>,
    /// The pid this tick's answer named.
    answer_pid: Option<i64>,
    busy_header: bool,
    /// Whether this tick's probe completed a TCP handshake.
    probe_connected: bool,
    /// Fact L, and when it was read.
    listener: controller::Listener,
    listener_at: Option<Instant>,
    /// When anything last answered (healthy, starting or draining). An OS
    /// answer older than this says nothing about the port now.
    last_answer: Option<Instant>,
    /// Whether the current child ever answered, or the OS ever saw the port
    /// held while it ran (safeguard d). Cleared by a spawn.
    child_ever_bound: bool,
    /// The pid of the server the dashboard on screen was loaded from.
    dashboard_pid: Option<i64>,
    /// A rescue in flight, its report once it has one, and when it began.
    rescue_rx: Option<mpsc::Receiver<controller::RescueOutcome>>,
    rescue_done: Option<controller::RescueOutcome>,
    last_rescue: Option<Instant>,
    /// Run the next tick at once: a rescue just reported, or the status that
    /// makes a stale "nothing listens" a fresh one was just read.
    recheck_now: bool,
    /// Whether this outage has been announced (`AnnounceDead`, once).
    dead_announced: bool,

    helper: controller::Helper,
    /// What the update in flight is saying about itself, refreshed on every
    /// tick beside `helper` and from the same file.
    update: controller::UpdateNarration,
    status_health: controller::StatusHealth,
    last_probe: Instant,
    last_spawn: Option<Instant>,
    last_restatus: Option<Instant>,
    /// The status read in flight on its own thread, if one is. F-SH-1c:
    /// `mcc-desktop --print-status` (up to its status wall) used to run inside
    /// the tick and block every paint; its reply is picked up on a later tick
    /// and applied there, in the same order the blocking call applied it.
    restatus: Option<PendingRestatus>,
    /// Whether this launch has already raised the window for a server that
    /// came back (decision Q3: once, then never again).
    raised: bool,
    started: Instant,
}

impl Lifecycle {
    fn new() -> Self {
        Self {
            state: controller::State::Booting,
            status: None,
            child: None,
            last_child_exit: None,
            broken_detail: None,
            start_attempts: 0,
            first_spawn: None,
            health: controller::Health::Absent,
            holder: controller::Holder::Unknown,
            holder_since: Instant::now(),
            last_healthy: None,
            consecutive_absent: 0,
            header_pid: None,
            status_pid: None,
            known_alive: None,
            answer_pid: None,
            busy_header: false,
            probe_connected: false,
            listener: controller::Listener::Unknown,
            listener_at: None,
            last_answer: None,
            child_ever_bound: false,
            dashboard_pid: None,
            rescue_rx: None,
            rescue_done: None,
            last_rescue: None,
            recheck_now: false,
            dead_announced: false,

            helper: controller::Helper::None,
            update: controller::UpdateNarration::default(),
            status_health: controller::StatusHealth::Ok,
            // Far enough in the past that the first tick is a fresh one.
            last_probe: Instant::now() - Duration::from_secs(3600),
            last_spawn: None,
            last_restatus: None,
            restatus: None,
            raised: false,
            started: Instant::now(),
        }
    }

    /// The probe cadence.
    ///
    /// Ten seconds (the document's `tick_seconds`, decision Q4) everywhere
    /// except while a start is in flight, where it is the document's own
    /// `health_check_interval_seconds` instead -- floored at the paint tick,
    /// because a probe cannot usefully be more frequent than the loop that
    /// makes it.
    ///
    /// The distinction matters and it is not a second policy. Ten seconds is
    /// how often the window *decides whether to start a server*; a server it
    /// has just started deserves to be noticed the moment it answers, and
    /// making the user look at "Starting..." for eight seconds after the
    /// dashboard was ready would be a new way to look stuck. Nothing about the
    /// start rate changes: `start_backoff_seconds` governs that, and it is ten
    /// seconds whatever this returns.
    fn tick(&self) -> Duration {
        let starting = matches!(
            self.state,
            controller::State::Starting { .. }
                | controller::State::RestartPending { .. }
                | controller::State::Draining { .. }
        );
        if starting {
            let interval = self
                .status
                .as_ref()
                .map_or(controller::PAINT_TICK_SECONDS, |status| {
                    status.health_check_interval_seconds
                });
            return Duration::from_secs_f64(interval.max(controller::PAINT_TICK_SECONDS));
        }
        Duration::from_secs_f64(self.tick_seconds().max(1.0))
    }

    /// The probe cadence the status document asks for, with the compiled-in
    /// default when it carries none (F-SH-1d).
    ///
    /// One derivation shared by `tick()`, `listener_fresh()` and `facts()`:
    /// `tick()` runs on every one-second paint tick, and it used to rebuild a
    /// whole `Facts` snapshot -- cloning its strings and its timeout vector --
    /// just to read this one number, as did `listener_fresh()` for every
    /// observation.
    fn tick_seconds(&self) -> f64 {
        self.status
            .as_ref()
            .and_then(|status| status.tick_seconds)
            .filter(|value| *value > 0.0)
            .unwrap_or(controller::DEFAULT_TICK_SECONDS)
    }

    /// One health probe's timeout, from the document (C9) or this build's
    /// default while the key is still only tolerated.
    fn probe_timeout(&self) -> Duration {
        self.status
            .as_ref()
            .and_then(|status| status.health_probe_timeout_seconds)
            .filter(|value| *value > 0.0)
            .map_or(health::DEFAULT_PROBE_TIMEOUT, Duration::from_secs_f64)
    }

    /// The escalating ladder, from the document (C9) or this build's default
    /// while the key is still only tolerated.
    fn probe_timeouts(&self) -> Vec<f64> {
        self.status
            .as_ref()
            .and_then(|status| status.health_probe_timeouts.clone())
            .filter(|ladder| ladder.iter().any(|value| *value > 0.0))
            .unwrap_or_else(controller::default_probe_timeouts)
    }

    /// How long a live holder of ours that answered recently is left alone.
    fn busy_grace(&self) -> f64 {
        self.status
            .as_ref()
            .and_then(|status| status.busy_grace_seconds)
            .filter(|value| *value >= 0.0)
            .unwrap_or(controller::DEFAULT_BUSY_GRACE_SECONDS)
    }

    /// The timeout for the probe this tick is about to take.
    ///
    /// The ladder applies only once this window has seen THIS server answer.
    /// Before that there is nothing alive to be patient with, and a cold
    /// start, a refused connection and a genuinely dead server must all cost
    /// exactly what they cost today -- so the first probe of a launch is the
    /// document's `health_probe_timeout_seconds` (1.5 s), unchanged.
    ///
    /// Note that a longer timeout costs nothing on a port that is *free*: a
    /// refused connection is refused immediately. The ladder is only ever
    /// paid by a port that is held and silent, which is the case it exists
    /// for.
    fn next_probe_timeout(&self) -> Duration {
        if self.last_healthy.is_none() || !self.holder.is_ours() {
            return self.probe_timeout();
        }
        match controller::probe_timeout_for(self.consecutive_absent, &self.probe_timeouts()) {
            Some(seconds) => Duration::from_secs_f64(seconds),
            None => self.probe_timeout(),
        }
    }

    /// Fact K: the pid of the server this window last heard from -- the
    /// header of the last answer, else the document's own pid for a server too
    /// old to send one.
    ///
    /// Until 7.71.0 this was only ever the document's pid, refreshed only by a
    /// `--print-status` on a tick where the server did NOT answer; a healthy
    /// answer never touched it (spec section 1.3). Under load that is exactly
    /// when it was stale, and a stale or missing pid read as "dead".
    fn known_pid(&self) -> Option<i64> {
        self.header_pid.or(self.status_pid)
    }

    /// Whether `known_pid` is alive. `None` when there is no pid or the
    /// question cannot be answered -- and unknown is alive, never dead.
    fn known_is_alive(&self) -> Option<bool> {
        self.known_pid().and_then(update_progress::pid_is_alive)
    }

    /// Whether the last OS answer about the port describes it now: read after
    /// anything last answered, and within two ticks.
    fn listener_fresh(&self) -> bool {
        let Some(read) = self.listener_at else {
            return false;
        };
        if self.last_answer.is_some_and(|answered| answered >= read) {
            return false;
        }
        read.elapsed().as_secs_f64() <= 2.0 * self.tick_seconds().max(1.0)
    }

    /// How long a rescue may run before this window stops waiting on it: the
    /// status wall twice (its first look at the process table, and the fresh
    /// one it takes again before it stops anything), the stop wait for the old
    /// servers, the busy grace for the port, and the stop's own `taskkill`
    /// fallback bound (`core/mcc_processes.py`, 10 s). Every term an existing
    /// number: 15 + 24 + 15 + 15 + 10 = 79 s at the defaults.
    ///
    /// Measured on a loaded machine (2026-10-04, a full test run beside it):
    /// one scan took 7 s and a rescue that stopped a server reached its stop
    /// 62 s after it was asked for, so the 64 s this was first written with
    /// cut it off mid-stop. A rescue that overruns is stopped and counts as
    /// not proven -- nothing is started -- and the next fresh tick decides
    /// again from fresh facts.
    fn rescue_wall(&self) -> Duration {
        let facts = self.facts();
        let status_wall = self.status_wall().as_secs_f64();
        Duration::from_secs_f64(
            2.0 * status_wall
                + facts.server_stop_wait_seconds.max(0.0)
                + facts.busy_grace_seconds.max(0.0)
                + 10.0,
        )
    }

    /// Fold a finished rescue in, if one finished. Returns whether it did,
    /// which makes the next tick fresh: the spawn after a rescue belongs to a
    /// fresh tick, and nobody should wait ten seconds for it.
    ///
    /// `log_path` is a function, not a value, so the shell log path is built
    /// only when a rescue actually reported (F-SH-1d). The loop used to build
    /// it on every one-second paint tick for `poll_rescue` to throw away when
    /// no rescue was running -- the usual state of the window.
    fn poll_rescue(&mut self, log_path: fn(&Lifecycle) -> PathBuf) -> bool {
        let outcome = {
            let Some(receiver) = self.rescue_rx.as_ref() else {
                return false;
            };
            match receiver.try_recv() {
                Ok(outcome) => outcome,
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => controller::RescueOutcome {
                    result: controller::RescueResult::Failed,
                    reason: controller::DeadReason::ProcessGone,
                    known_pid: None,
                    child_pid: None,
                    servers: Vec::new(),
                    left_alone: Vec::new(),
                    detail: "the rescue thread ended without a report".to_owned(),
                    stop_wait_seconds: 0.0,
                },
            }
        };
        let log = log_path(self);
        process::append_line(
            &log,
            &stamped(&format!(
                "-- rescue finished: {:?} ({}); servers {:?}; left alone {:?}{} --",
                outcome.result,
                outcome.reason.as_arg(),
                outcome.servers,
                outcome.left_alone,
                if outcome.detail.trim().is_empty() {
                    String::new()
                } else {
                    format!("; {}", outcome.detail.trim())
                }
            )),
        );
        self.rescue_rx = None;
        self.rescue_done = Some(outcome);
        true
    }

    /// How long `mcc-desktop --print-status` may take. Out of the binary since
    /// 6.61.0 (audit §5.4): it decides whether a slow machine gets a window.
    fn status_wall(&self) -> Duration {
        self.status
            .as_ref()
            .and_then(|status| status.status_wall_seconds)
            .filter(|value| *value > 0.0)
            .map_or(process::DEFAULT_STATUS_WALL, Duration::from_secs_f64)
    }

    /// The numbers and strings an observation carries, from the last document
    /// that could be read. Every one of them is Python's answer (C1).
    fn facts(&self) -> controller::Facts {
        let Some(status) = self.status.as_ref() else {
            return controller::Facts::default();
        };
        let holder = status.holder.as_ref();
        controller::Facts {
            admin_url: status.admin_url.clone(),
            health_url: status.health_url.clone(),
            server_log: status.server_log.clone(),
            shell_log: shell_log_path(&status.config_dir)
                .map(|path| path.to_string_lossy().into_owned())
                .unwrap_or_default(),
            port: status.port,
            server_mode: status.server_mode.clone(),
            tick_seconds: self.tick_seconds(),
            start_backoff_seconds: status
                .start_backoff_seconds
                .filter(|value| *value > 0.0)
                .unwrap_or(controller::DEFAULT_START_BACKOFF_SECONDS),
            foreign_grace_seconds: status
                .foreign_grace_seconds
                .filter(|value| *value >= 0.0)
                .unwrap_or(controller::DEFAULT_FOREIGN_GRACE_SECONDS),
            // Required by the parser since 6.61.0 and read by nothing until
            // now (D6-Q8). No new status key was needed for the whole of
            // the start budget, which is what keeps C9 to one repin.
            start_timeout_seconds: if status.start_timeout_seconds > 0.0 {
                status.start_timeout_seconds
            } else {
                controller::DEFAULT_START_TIMEOUT_SECONDS
            },
            server_start_retries: status.server_start_retries,
            // On the document since 6.61.0, promised by the shell's README
            // since then, and read here for the first time in 7.26.0.
            health_failure_threshold: if status.health_failure_threshold > 0 {
                status.health_failure_threshold
            } else {
                controller::DEFAULT_HEALTH_FAILURE_THRESHOLD
            },
            probe_timeouts: self.probe_timeouts(),
            busy_grace_seconds: self.busy_grace(),
            holder_image: holder.and_then(|holder| holder.image.clone()),

            holder_pid: holder.and_then(|holder| holder.pid),
            // On the document since 6.50.0 and read for the first time in
            // 7.71.0: how often a slow server's holder is re-read.
            reconnect_restatus_seconds: if status.reconnect_restatus_seconds > 0.0 {
                status.reconnect_restatus_seconds
            } else {
                controller::DEFAULT_RECONNECT_RESTATUS_SECONDS
            },
            // 7.70.0's key, tolerated this release (C9).
            server_stop_wait_seconds: status
                .server_stop_wait_seconds
                .filter(|value| *value >= 0.0)
                .unwrap_or(controller::DEFAULT_SERVER_STOP_WAIT_SECONDS),
        }
    }

    /// Take one health probe. The whole of the tick's cost on the happy path.
    fn probe(&mut self) {
        self.last_probe = Instant::now();
        let Some(url) = self
            .status
            .as_ref()
            .map(|status| status.health_url.clone())
            .filter(|url| !url.is_empty())
        else {
            self.health = controller::Health::Absent;
            self.probe_connected = false;
            self.answer_pid = None;
            self.busy_header = false;
            return;
        };
        let probe = health::probe_within(&url, self.next_probe_timeout());
        self.health = match probe.outcome {
            health::ProbeOutcome::Healthy => controller::Health::Healthy,
            health::ProbeOutcome::StartingUp => controller::Health::Starting,
            health::ProbeOutcome::ShuttingDown => controller::Health::Draining,
            _ => controller::Health::Absent,
        };
        self.probe_connected = probe.outcome.connected();
        self.busy_header = probe.busy;
        // A healthy answer settles who holds the port without a process
        // lookup, which is what keeps an attached window off `--print-status`
        // entirely (BUG-4).
        if self.health == controller::Health::Healthy {
            self.remember_holder(controller::Holder::OursHealthy);
            self.dead_announced = false;
        }
        if self.health == controller::Health::Absent {
            self.answer_pid = None;
            self.consecutive_absent = self.consecutive_absent.saturating_add(1);
            // The one process lookup a tick ever makes, and it is on the path
            // where something is already wrong: never on the healthy tick,
            // which is the cost rule BUG-4 set.
            self.known_alive = self.known_is_alive();
            self.note_absent_probe();
        } else {
            // Healthy, starting or draining: the server answered, so it is
            // alive and the count starts again -- and it said who it is.
            self.answer_pid = probe.pid;
            if probe.pid.is_some() {
                self.header_pid = probe.pid;
            }
            self.consecutive_absent = 0;
            self.known_alive = Some(true);
            let now = Instant::now();
            self.last_healthy = Some(now);
            self.last_answer = Some(now);
            if self.child.is_some() {
                // Safeguard d: a child that answered anything -- even 503
                // "starting" -- is never one that "never opened its port".
                self.child_ever_bound = true;
            }
        }
    }

    /// Write one line about a probe that did not answer, so the reasoning
    /// behind a restart survives the restart.
    ///
    /// Until 7.26.0 `desktop-server-start.log` held the spawn marker and
    /// nothing about why the window had decided to spawn, and the previous
    /// launch's copy of it had already been emptied -- which is why the
    /// evidence for five of the six restarts in the 2026-09-18 report could
    /// not be recovered.
    fn note_absent_probe(&mut self) {
        if self.last_healthy.is_none() {
            // Nothing has ever answered: this is an ordinary cold start and
            // the transcript already says what it is doing.
            return;
        }
        let Some(log) = self
            .status
            .as_ref()
            .and_then(|status| shell_log_path(&status.config_dir))
        else {
            return;
        };
        let threshold = self.facts().health_failure_threshold.max(1);
        let waited = self
            .last_healthy
            .map(|at| at.elapsed().as_secs_f64())
            .unwrap_or_default();
        process::append_line(
            &log,
            &stamped(&format!(
                "-- absent probe {}/{} (connected={}, known pid={:?} alive={:?}, listener={:?} \
                 fresh={}, last answered {:.0} s ago, busy grace {:.0} s) --",
                self.consecutive_absent,
                threshold,
                self.probe_connected,
                self.known_pid(),
                self.known_alive,
                self.listener,
                self.listener_fresh(),
                waited,
                self.busy_grace(),
            )),
        );
    }

    /// Re-read what the update helper is doing. Cheap, and on every tick.
    ///
    /// This is separate from [`Self::restatus`] on purpose, and the scratch
    /// run of 2026-09-08 is why. The helper facts used to be refreshed only by
    /// a `--print-status`, and `step` returns as soon as it sees a live helper
    /// -- so the observation that said "a helper is installing" was also the
    /// observation that stopped anything asking again, and the window sat on
    /// *Updating My Claude Code (installer running, 6 s)* for as long as it
    /// was open. A cache that suppresses its own refresh is a hang with a
    /// spinner on it.
    ///
    /// It costs one small file read and one pid liveness check, which is why
    /// it can be on the tick path when `--print-status` cannot (BUG-4).
    fn refresh_helper(&mut self) {
        let directory = self
            .status
            .as_ref()
            .map(|status| status.config_dir.clone())
            .or_else(last_config_dir);
        if let Some(directory) = directory {
            // F-SH-1a: one read of the receipt feeds both facts the tick
            // needs. It used to be read two or three times per fresh tick --
            // once for liveness, again for the stage and age, and again for
            // the narration -- and the shell only ever meant "what does
            // progress.json say now".
            let snapshot = update_progress::ReceiptSnapshot::read(&directory);
            let helper = helper_from_reading(snapshot.helper(&directory));
            // F-SH-1b: the installer transcript's last lines are only ever
            // shown on the `Updating` page, and the controller only paints
            // that page while a helper is running or within
            // HELPER_SETTLE_SECONDS of its terminal record
            // (`controller::helper_may_be_replacing`). On every other tick --
            // the ordinary attached tick, and any tick with only an old
            // `done` record -- the tail used to be read and dropped.
            let with_tail = controller::helper_may_be_replacing(&helper);
            self.helper = helper;
            // And everything the update is saying about itself, on the same
            // tick and from the same file. 6.71.0: the window shows the stage
            // timeline and the installer's own last lines rather than one
            // frozen sentence, and it reads them HERE -- directly, off the one
            // progress document -- rather than through `--print-status`, which
            // is the command that cannot answer during the very minutes this
            // exists to narrate (spec F9, decision Q7).
            self.update = update_narration_of(snapshot.narration(with_tail));
        }
    }

    /// Record a holder classification, keeping the clock running while the
    /// answer is unchanged. The grace window BUG-5 asked for is measured here.
    fn remember_holder(&mut self, holder: controller::Holder) {
        if self.holder != holder {
            self.holder = holder;
            self.holder_since = Instant::now();
        }
    }

    /// Start a status read on its own thread (F-SH-1c).
    ///
    /// `mcc-desktop --print-status` runs on the first tick and on every fresh
    /// tick while the server is not healthy; it may take up to the status wall
    /// (15 s by default) and it used to run synchronously inside the tick, so
    /// every page and probe waited on the subprocess. The worker now runs the
    /// command and classifies its result; the tick thread starts it and, on a
    /// later tick, applies the reply with [`Self::apply_restatus`] -- the same
    /// updates, in the same state fields, as the blocking call made.
    ///
    /// `bootstrap` marks the read the loop makes before any status document
    /// has been seen (the page stays on Checking until it answers, exactly as
    /// it did while that first read blocked). `recheck_candidate` is the
    /// `observation.health == Absent && !observation.listener_fresh` half of
    /// the Effect::Restatus arm's recheck rule; the other half is checked when
    /// the reply is applied.
    fn begin_restatus(&mut self, bootstrap: bool, recheck_candidate: bool) {
        self.begin_restatus_with(bootstrap, recheck_candidate, run_status_read);
    }

    /// The same, with the worker's body supplied so a test can prove the tick
    /// thread starts the read and returns instead of waiting for it.
    fn begin_restatus_with<F>(&mut self, bootstrap: bool, recheck_candidate: bool, run: F)
    where
        F: FnOnce(Duration) -> RestatusReply + Send + 'static,
    {
        if self.restatus.is_some() {
            return;
        }
        // Stamped when the read is asked for, as it was when the call ran
        // inline: `since_restatus` keeps meaning "time since the read began".
        self.last_restatus = Some(Instant::now());
        let wall = self.status_wall();
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(run(wall));
        });
        self.restatus = Some(PendingRestatus {
            rx: receiver,
            recheck_candidate,
            bootstrap,
        });
    }

    /// Whether a status read is still on its worker.
    fn restatus_in_flight(&self) -> bool {
        self.restatus.is_some()
    }

    /// Whether the read in flight is the first one, before any status has
    /// been seen.
    fn restatus_is_bootstrap(&self) -> bool {
        self.restatus
            .as_ref()
            .is_some_and(|pending| pending.bootstrap)
    }

    /// Take a completed reply, if one has arrived. Never waits.
    fn poll_restatus(&mut self) -> Option<(RestatusReply, PendingRestatus)> {
        let reply = match self.restatus.as_ref()?.rx.try_recv() {
            Ok(reply) => reply,
            Err(mpsc::TryRecvError::Empty) => return None,
            // A worker that died without a reply is reported like a status
            // run that failed for an unknown reason: an error page that keeps
            // asking again, never a silent stall.
            Err(mpsc::TryRecvError::Disconnected) => RestatusReply::Failed {
                code: None,
                stderr: "the status worker ended without a reply".to_owned(),
            },
        };
        let pending = self.restatus.take()?;
        Some((reply, pending))
    }

    /// Apply a reply on the tick thread: the window and tray work first, then
    /// the data updates. Both happen on the tick thread because `ensure_tray`
    /// and `apply_status` touch the window/tray.
    fn apply_restatus(
        &mut self,
        app: &AppHandle,
        window: &WebviewWindow,
        pending: PendingRestatus,
        reply: RestatusReply,
    ) {
        if let RestatusReply::Parsed(status) = &reply {
            ensure_tray(app, status);
            ensure_activation_watcher(app, status);
            apply_status(window, status);
        }
        self.apply_restatus_data(pending, reply);
    }

    /// The part of [`Self::apply_restatus`] that updates the `Lifecycle` (and
    /// the remembered config dir). Identical per reply to the old blocking
    /// `restatus`'s match arms; split out so tests can hold every arm to its
    /// exact old outcome without an `AppHandle`.
    fn apply_restatus_data(&mut self, pending: PendingRestatus, reply: RestatusReply) {
        match reply {
            RestatusReply::Parsed(status) => {
                INSTALLS_RUN.store(0, Ordering::SeqCst);
                self.broken_detail = None;
                remember_config_dir(&status.config_dir);
                self.remember_holder(holder_from(&status));
                // Fact L, stamped with when it was read: only a fresh
                // "nothing listens" may ever lead to a rescue.
                self.listener = listener_from(&status);
                self.listener_at = Some(Instant::now());
                self.status_pid = status_server_pid(&status);
                if self.child.is_some()
                    && matches!(self.listener, controller::Listener::Held { .. })
                {
                    // Safeguard d, conservatively: the port held at any
                    // moment while our child ran means it is never "a
                    // server that never opened its port".
                    self.child_ever_bound = true;
                }
                self.helper = helper_state(&status.config_dir);
                self.status = Some(*status);
                self.status_health = controller::StatusHealth::Ok;
            }
            RestatusReply::Unparseable(detail) => {
                self.status_health = controller::StatusHealth::Unreadable { detail };
            }
            RestatusReply::NotInstalled => {
                self.status_health = controller::StatusHealth::NotInstalled;
                // The one thing still readable when `mcc-desktop` is not: the
                // helper's own progress file, under the directory the last
                // document named. An update mid-flight is exactly when the
                // shims are renamed aside, and installing over it is how one
                // update came to race itself.
                self.helper =
                    last_config_dir().map_or(controller::Helper::None, |dir| helper_state(&dir));
            }
            RestatusReply::Broken { detail } => {
                // D6-Q9: the file is there and it will not run. To a user that
                // machine is "not installed", the remedy is the installer, and
                // parking on an error page for ever -- which is what 6.63.0 did,
                // measured -- is the one thing that cannot fix it.
                self.status_health = controller::StatusHealth::NotInstalled;
                self.broken_detail = Some(detail);
                self.helper =
                    last_config_dir().map_or(controller::Helper::None, |dir| helper_state(&dir));
            }
            RestatusReply::Failed { code, stderr } => {
                let code =
                    code.map_or_else(|| "an unknown status".to_owned(), |value| value.to_string());
                self.status_health = controller::StatusHealth::Unreadable {
                    detail: format!("mcc-desktop --print-status exited with {code}. {stderr}"),
                };
            }
            RestatusReply::Unrunnable(detail) => {
                self.status_health = controller::StatusHealth::Unreadable {
                    detail: format!("mcc-desktop could not be run: {detail}"),
                };
            }
        }
        // A tick that found the port possibly free on an OS answer older than
        // the last reply decides again at once, on the answer just read.
        if pending.recheck_candidate
            && self.status_health == controller::StatusHealth::Ok
            && matches!(self.listener, controller::Listener::Free)
        {
            self.recheck_now = true;
        }
    }

    /// Assemble this tick's observation. Pure sampling: nothing here decides.
    fn observe(&mut self, fresh: bool, window: &WebviewWindow) -> controller::Observation {
        let child_alive = self
            .child
            .as_mut()
            .is_some_and(process::ServerChild::still_running);
        let child_pid = if child_alive {
            self.child.as_ref().map(process::ServerChild::pid)
        } else {
            None
        };
        let admin_url = self
            .status
            .as_ref()
            .map(|status| status.admin_url.clone())
            .unwrap_or_default();
        let rescue = if let Some(done) = self.rescue_done.as_ref() {
            controller::RescueProgress::Done(done.clone())
        } else if self.rescue_rx.is_some() {
            controller::RescueProgress::Running
        } else {
            controller::RescueProgress::Idle
        };
        if !child_alive {
            // Reap the *reason* before dropping the child. Until 6.66.0 the
            // child was `Stdio::null()` on both streams and its exit code
            // was never read, so a server that refused to start in 1.1
            // seconds was indistinguishable from one that was merely slow.
            if let Some(exit) = self.child.as_ref().and_then(process::ServerChild::exit) {
                self.last_child_exit = Some(controller::ChildExit {
                    code: exit.code,
                    last_lines: exit.last_lines,
                });
            }
            self.child = None;
        }
        if self.health == controller::Health::Healthy {
            // A healthy server ends the episode: the budget counts attempts
            // since the last time this window saw one answer.
            self.start_attempts = 0;
            self.first_spawn = None;
            self.last_child_exit = None;
        }
        controller::Observation {
            fresh,
            health: self.health,
            holder: self.holder,
            holder_age: self.holder_since.elapsed().as_secs_f64(),
            seconds_since_healthy: self.last_healthy.map(|at| at.elapsed().as_secs_f64()),
            consecutive_absent: self.consecutive_absent,
            probe_connected: self.probe_connected,
            listener: self.listener,
            listener_fresh: self.listener_fresh(),
            known_pid: self.known_pid(),
            known_alive: self.known_alive,
            child_pid,
            child_ever_bound: self.child_ever_bound,
            answer_pid: self.answer_pid,
            busy_header: self.busy_header,
            on_dashboard: is_on_dashboard(window, &admin_url),
            dashboard_pid: self.dashboard_pid,
            rescue,
            since_rescue: self.last_rescue.map(|at| at.elapsed().as_secs_f64()),
            since_restatus: self.last_restatus.map(|at| at.elapsed().as_secs_f64()),

            helper: self.helper.clone(),
            update: self.update.clone(),
            status: self.status_health.clone(),
            child_alive,
            since_last_start: self.last_spawn.map(|at| at.elapsed().as_secs_f64()),
            since_probe: self.last_probe.elapsed().as_secs_f64(),
            last_child_exit: self.last_child_exit.clone(),
            start_attempts: self.start_attempts,
            since_first_start: self.first_spawn.map(|at| at.elapsed().as_secs_f64()),
            last_install_line: LAST_INSTALL_LINE
                .lock()
                .map(|line| line.clone())
                .unwrap_or_default(),
            install_log: LAST_INSTALL_LOG
                .lock()
                .ok()
                .and_then(|path| path.clone())
                .unwrap_or_default(),
            shell_stale: self.status.as_ref().is_some_and(|status| {
                shell_is_stale(RELEASE_TAG, status.shell_release_tag.as_deref())
                    && !SHELL_PIN_CHECKED.load(Ordering::SeqCst)
            }),
            facts: self.facts(),
        }
    }
}

/// Python's answer about the port holder, in the shell's vocabulary.
///
/// The `holder` object is 6.61.0's; `server_presence` is the fallback for the
/// one release in which the shell only tolerates the new key, so a 6.61.0
/// window under a 6.60.2 wheel still classifies by the presence Python already
/// decided by process (`port_is_held_by_mcc`, 6.59.0).
fn holder_from(status: &Status) -> controller::Holder {
    if let Some(holder) = status.holder.as_ref() {
        return match holder.kind.as_str() {
            "absent" => controller::Holder::Absent,
            "ours_healthy" => controller::Holder::OursHealthy,
            "ours_starting" => controller::Holder::OursStarting,
            "ours_draining" => controller::Holder::OursDraining,
            "ours_stale" => controller::Holder::OursStale,
            "foreign" => controller::Holder::Foreign,
            _ => controller::Holder::Unknown,
        };
    }
    match status.server_presence.as_str() {
        "free" => controller::Holder::Absent,
        "healthy" => controller::Holder::OursHealthy,
        "starting" => controller::Holder::OursStarting,
        "draining" => controller::Holder::OursDraining,
        "mcc-stale" => controller::Holder::OursStale,
        "foreign" => controller::Holder::Foreign,
        _ => controller::Holder::Unknown,
    }
}

/// Fact L, from Python's answer: what the OS says about the listening socket.
///
/// `absent` is a bind test the OS answered -- the only "free". A holder Python
/// identified as ours is held by My Claude Code. A `foreign` holder is a
/// stranger only when the lookup succeeded: `identified: false` (7.70.0) is a
/// lookup that failed or timed out, and that is "could not tell", which is
/// alive (the approved rule) -- never a stranger and never free. A wheel from
/// before 7.70.0 cannot say which, and its `foreign` keeps meaning what it
/// meant to 7.26.0: never spawned over, a conflict page after the grace.
pub fn listener_from(status: &Status) -> controller::Listener {
    use controller::Listener;
    if let Some(holder) = status.holder.as_ref() {
        return match holder.kind.as_str() {
            "absent" => Listener::Free,
            "ours_healthy" | "ours_starting" | "ours_draining" | "ours_stale" => Listener::Held {
                pid: holder.pid,
                mcc: Some(true),
            },
            "foreign" if holder.identified == Some(false) => Listener::Unknown,
            "foreign" => Listener::Held {
                pid: holder.pid,
                mcc: Some(false),
            },
            _ => Listener::Unknown,
        };
    }
    match status.server_presence.as_str() {
        "free" => Listener::Free,
        "healthy" | "starting" | "draining" | "mcc-stale" => Listener::Held {
            pid: status.server_pid,
            mcc: Some(true),
        },
        "foreign" => Listener::Held {
            pid: None,
            mcc: Some(false),
        },
        _ => Listener::Unknown,
    }
}

/// The document's own pid for MCC's server: `server_pid`, else the holder's
/// pid when the holder is ours. Never a stranger's pid.
fn status_server_pid(status: &Status) -> Option<i64> {
    status.server_pid.or_else(|| {
        status
            .holder
            .as_ref()
            .filter(|holder| holder.kind.starts_with("ours_"))
            .and_then(|holder| holder.pid)
    })
}

/// What the update helper is doing, from `progress.json` alone.
///
/// A finished helper carries how long ago it finished, which is the fact
/// `controller::environment_may_be_replaced` needs: the seconds either side of
/// the helper's last record are exactly the seconds in which `mcc-desktop`
/// cannot answer, and a window that cannot date the record has to treat a
/// finished update from last month like one that ended a moment ago.
/// The narration of an update in flight: its stages, its elapsed time, and the
/// tail of the transcript the installer is writing right now.
///
/// Mirrored into the controller's own plain types rather than handed over as
/// the reader module's, for the same reason `ChildExit` is: `controller::step`
/// is a pure function of plain data.
fn update_narration_of(narration: update_progress::Narration) -> controller::UpdateNarration {
    controller::UpdateNarration {
        stages: narration
            .stages
            .into_iter()
            .map(|record| controller::UpdateStage {
                stage: record.stage,
                message: record.message,
                at: record.at,
                elapsed_seconds: record.elapsed_seconds,
            })
            .collect(),
        log_path: narration.log_path,
        log_tail: narration.log_tail,
        helper_pid: narration.helper_pid,
        elapsed_seconds: narration.elapsed_seconds,
    }
}

/// The controller's helper fact from update_progress's reading of the receipt.
fn helper_from_reading(reading: update_progress::HelperReading) -> controller::Helper {
    match reading {
        update_progress::HelperReading::None => controller::Helper::None,
        update_progress::HelperReading::Alive { stage } => {
            controller::Helper::Alive { stage: Some(stage) }
        }
        update_progress::HelperReading::Finished { stage, seconds_ago } => {
            controller::Helper::Finished {
                stage: Some(stage),
                seconds_ago,
            }
        }
    }
}

/// The helper fact from one read of the receipt (F-SH-1d).
///
/// This used to ask `active_helper` and then `read_stage_with_age`: two opens
/// of the same file whenever no helper was alive, which is the ordinary state
/// of every `--print-status` reply that ends NotInstalled or Broken and of
/// most status replies. One snapshot read yields the same `HelperReading` the
/// fresh tick uses, mirrored by [`helper_from_reading`].
fn helper_state(config_dir: &str) -> controller::Helper {
    let snapshot = update_progress::ReceiptSnapshot::read(config_dir);
    helper_from_reading(snapshot.helper(config_dir))
}

/// Apply one step's effects. At most one of them acts; the rest paint.
fn apply(
    app: &AppHandle,
    window: &WebviewWindow,
    life: &mut Lifecycle,
    effects: Vec<Effect>,
    observation: &controller::Observation,
) {
    for effect in effects {
        match effect {
            Effect::Show(page) => {
                set_tray_status(tray_line(&life.state));
                show_page(window, &page);
            }
            Effect::Attach {
                admin_url,
                navigate,
            } => {
                set_tray_status(if observation.busy_header {
                    "Server: running (busy)"
                } else {
                    "Server: running"
                });
                remember_page(None);
                if navigate {
                    set_busy_banner(None);
                    life.dashboard_pid = observation.answer_pid.or(observation.known_pid);
                    show_dashboard(window, &admin_url);
                } else {
                    // The same server, answering again, under the dashboard
                    // it rendered: take the banner away and reload nothing.
                    clear_busy(window);
                    if life.dashboard_pid.is_none() {
                        life.dashboard_pid = observation.answer_pid;
                    }
                }
            }
            Effect::Overlay { message } => {
                set_tray_status(tray_line(&life.state));
                show_busy(window, &observation.facts.admin_url, &message);
            }
            Effect::Rescue {
                known_pid,
                child_pid,
                reason,
            } => {
                let request = rescue::RescueRequest {
                    known_pid,
                    child_pid,
                    reason,
                    stop_wait_seconds: observation.facts.server_stop_wait_seconds,
                };
                let wall = life.rescue_wall();
                let log = shell_log_path_now(life);
                process::append_line(
                    &log,
                    &stamped(&format!(
                        "-- running mcc-desktop {} (wall {:.0} s) --",
                        process::rescue_arguments(known_pid, child_pid, reason.as_arg()).join(" "),
                        wall.as_secs_f64()
                    )),
                );
                set_tray_status("Server: replacing a dead server");
                let (sender, receiver) = mpsc::channel();
                life.rescue_rx = Some(receiver);
                life.rescue_done = None;
                life.last_rescue = Some(Instant::now());
                std::thread::spawn(move || {
                    let run = process::run_rescue(known_pid, child_pid, reason.as_arg(), wall);
                    // The report itself, compacted onto one line: what was
                    // found, what was stopped, and how long each phase took.
                    let line = match &run {
                        rescue::RescueRun::Report(raw) => {
                            serde_json::from_str::<serde_json::Value>(raw.trim()).map_or_else(
                                |_| format!("-- rescue report (unreadable): {} --", raw.trim()),
                                |value| format!("-- rescue report: {value} --"),
                            )
                        }
                        rescue::RescueRun::Unsupported(detail) => format!(
                            "-- rescue unsupported by this mcc-desktop (exit 2): {} --",
                            detail.trim()
                        ),
                        rescue::RescueRun::Failed(detail) => {
                            format!("-- rescue failed: {} --", detail.trim())
                        }
                    };
                    process::append_line(&log, &stamped(&line));
                    let _ = sender.send(rescue::outcome_of(request, &run));
                });
            }
            Effect::Notify { message } => {
                announce(window, &shell_log_path_now(life), &message);
            }
            Effect::AnnounceDead { message } => {
                if !life.dead_announced {
                    life.dead_announced = true;
                    announce(window, &shell_log_path_now(life), &message);
                }
            }
            Effect::Log(line) => {
                process::append_line(&shell_log_path_now(life), &stamped(&line));
            }
            Effect::Spawn => {
                life.last_spawn = Some(Instant::now());
                // A new server is a new episode: the ladder and the grace
                // start from nothing, so the start it is about to make is
                // timed exactly as it is today.
                life.consecutive_absent = 0;
                life.last_healthy = None;
                // ...and every fact about the old one is forgotten: the next
                // server names itself, and nothing the OS said about the port
                // before it existed describes it.
                life.header_pid = None;
                life.status_pid = None;
                life.known_alive = None;
                life.child_ever_bound = false;
                life.listener = controller::Listener::Unknown;
                life.listener_at = None;
                life.rescue_done = None;

                if life.first_spawn.is_none() {
                    life.first_spawn = life.last_spawn;
                }
                life.start_attempts = life.start_attempts.saturating_add(1);
                set_tray_status("Server: starting");
                let log = shell_log_path_now(life);
                // This launch's transcript, not every launch's: the first
                // write of a launch empties whatever the last one left.
                process::begin_log(&log);
                process::append_line(
                    &log,
                    &format!(
                        "-- starting mcc-server (attempt {}) --",
                        life.start_attempts
                    ),
                );
                match process::spawn_server(Some(log)) {
                    Ok(child) => life.child = Some(child),
                    Err(error) => {
                        // Not a page and not the end of anything: the next
                        // tick tries again, ten seconds from now, forever.
                        // The commonest reason a spawn fails is the one where
                        // retrying matters most -- an update helper has
                        // renamed `mcc-server.exe` aside and will put it back.
                        // It IS remembered, though: a spawn that never
                        // happened is the sort of thing the failed-to-start
                        // page exists to quote.
                        life.last_child_exit = Some(controller::ChildExit {
                            code: None,
                            last_lines: error.clone(),
                        });
                        let log = shell_log_path_now(life);
                        process::begin_log(&log);
                        process::append_line(&log, &error);
                        append_output(window, &error);
                    }
                }
            }
            Effect::Restatus => {
                // F-SH-1c: start the subprocess on a worker; the tick thread
                // does not wait for it. The recheck rule's observation half is
                // carried with the request and its result half is checked when
                // the reply is applied (apply_restatus_data).
                life.begin_restatus(
                    false,
                    observation.health == controller::Health::Absent && !observation.listener_fresh,
                );
            }
            Effect::Install => {
                let attempt = INSTALLS_RUN.load(Ordering::SeqCst).saturating_add(1);
                INSTALLS_RUN.store(attempt, Ordering::SeqCst);
                let log = install_log_path(life);
                if let Ok(mut path) = LAST_INSTALL_LOG.lock() {
                    *path = Some(log.to_string_lossy().into_owned());
                }
                let broken = life.broken_detail.clone();
                let last = run_install(window, attempt, log, broken.as_deref());
                if let Ok(mut line) = LAST_INSTALL_LINE.lock() {
                    *line = last;
                }
            }
            Effect::RaiseOnce => {
                // Decision Q3, and the "once" is here rather than in `step`
                // so the pure function stays a function of its inputs.
                if !life.raised && life.started.elapsed() >= Duration::from_secs(2) {
                    life.raised = true;
                    raise(app);
                }
            }
            Effect::EnsureShell => {
                if let Some(status) = life.status.as_ref() {
                    ensure_shell_if_stale(app, status);
                }
            }
        }
    }
}

/// The tray's status line, derived from the state like everything else.
fn tray_line(state: &controller::State) -> &'static str {
    match state {
        controller::State::Booting => "Checking the server...",
        controller::State::Attached => "Server: running",
        controller::State::Starting { .. } | controller::State::RestartPending { .. } => {
            "Server: starting"
        }
        controller::State::Reconnecting { .. } => "Server: reconnecting",
        controller::State::Draining { .. } => "Server: shutting down",
        controller::State::Updating { .. } => "Updating My Claude Code...",
        controller::State::Installing { .. } => "Installing My Claude Code...",
        controller::State::Verifying { .. } => "Checking the install...",
        controller::State::Blocked { .. } => "Server: needs attention",
        controller::State::Busy { .. } => "Server: busy (still running)",
        controller::State::Confirming { .. } => "Server: not answering, checking",
        controller::State::Rescuing { .. } => "Server: replacing a dead server",
    }
}

/// The loop. One thread, one state, one tick -- and it never returns except to
/// end the process.
///
/// Two clocks, for one reason: the countdown on the page has to move every
/// second to be believable, and the server must be probed exactly as often as
/// decision Q4 says (ten seconds) and no oftener. `fresh` says which kind of
/// tick this is, and only a fresh tick may spawn.
/// Record one change of lifecycle state in the shell's transcript, with the
/// facts the decision was made on.
fn note_transition(
    life: &Lifecycle,
    next: &controller::State,
    observation: &controller::Observation,
) {
    if next.name() == life.state.name() {
        return;
    }
    // The reasoning behind every transition survives the transition: one line
    // per change of state, with the facts it was made on.
    process::append_line(
        &shell_log_path_now(life),
        &stamped(&format!(
            "-- state {} -> {} (health={:?} connected={} listener={:?} fresh={} \
             known pid={:?} alive={:?} child={:?} bound={}) --",
            life.state.name(),
            next.name(),
            observation.health,
            observation.probe_connected,
            observation.listener,
            observation.listener_fresh,
            observation.known_pid,
            observation.known_alive,
            observation.child_pid,
            observation.child_ever_bound,
        )),
    );
}

fn run_controller(app: &AppHandle, window: &WebviewWindow) {
    let mut life = Lifecycle::new();
    let paint = Duration::from_secs_f64(controller::PAINT_TICK_SECONDS);
    show_page(window, &Page::Checking);
    remember_page(Some(Page::Checking));

    loop {
        if QUITTING.load(Ordering::SeqCst) || app.get_webview_window(MAIN_WINDOW).is_none() {
            return;
        }
        // F-SH-1c: pick up a status read's reply, if its worker finished. The
        // reply is applied on the tick thread here; `applied` stops the
        // bootstrap gate below asking for the same first read a second time in
        // the same iteration.
        let applied = if let Some((reply, pending)) = life.poll_restatus() {
            life.apply_restatus(app, window, pending, reply);
            true
        } else {
            false
        };
        if life.restatus_in_flight() {
            if life.restatus_is_bootstrap() {
                // The first read has not answered yet: nothing -- not even the
                // health URL -- is known, so this is still the Checking page
                // the loop opened on, exactly as it was while that read blocked.
                std::thread::sleep(paint);
                continue;
            }
            // A paint-only tick while a status read is on its worker. No
            // probe, no fresh-tick decision, and Retry/Take-port stay queued
            // for the tick after the reply. Only `fresh == false` steps run,
            // which by the controller's own contract paint and never act.
            let observation = life.observe(false, window);
            let now = life.started.elapsed().as_secs_f64();
            let (next, effects) = controller::step(&life.state, &observation, now);
            note_transition(&life, &next, &observation);
            life.state = next;
            if !matches!(life.state, controller::State::Rescuing { .. }) {
                life.rescue_done = None;
            }
            apply(app, window, &mut life, effects, &observation);
            std::thread::sleep(paint);
            continue;
        }
        // Retry is an accelerator, never a way out: it brings the next probe
        // forward and changes nothing else. The same is true of "Take port",
        // which additionally forgets the backoff so the spawn -- and with it
        // the server's own port takeover -- happens on this tick.
        let asked = RETRY_REQUESTED.swap(false, Ordering::SeqCst);
        if TAKE_PORT_REQUESTED.swap(false, Ordering::SeqCst) {
            life.last_spawn = None;
            life.remember_holder(controller::Holder::OursStale);
        }
        // A rescue that just reported, or a status just read that turned an
        // old "nothing listens" into a fresh one, decides on the next second
        // rather than the next ten.
        let rescued = life.poll_rescue(shell_log_path_now);
        let recheck = std::mem::take(&mut life.recheck_now);
        let fresh = asked || rescued || recheck || life.last_probe.elapsed() >= life.tick();
        // The bootstrap read: nothing -- not even the health URL -- is known
        // before the first document parses, so it happens immediately, and
        // then once per fresh tick until one does.
        //
        // Until 6.69.0 this also carried `status_health == Ok`, and that
        // conjunct was half of the five-minute park (2026-09-09 04:03). The
        // moment a `--print-status` failed, `status_health` became
        // `Unreadable` and this re-read switched itself off -- while
        // `controller::step`'s own `Blocked::Status` arm asked for no
        // `Restatus` either. Between them, nothing on the machine ever ran
        // `mcc-desktop --print-status` again. The controller now asks on every
        // fresh tick (see `keep_asking`), and this gate no longer looks at the
        // health of the thing it is trying to repair.
        if !applied
            && life.status.is_none()
            && (life.last_restatus.is_none() || fresh)
            && !matches!(life.helper, controller::Helper::Alive { .. })
        {
            life.begin_restatus(true, false);
            // Its reply is applied on a later tick, before the probe and the
            // step this tick would have taken after it.
            std::thread::sleep(paint);
            continue;
        }
        // D6-Q2: after an install, ask again. This gate used to require
        // `status_health == Ok`, which is precisely the state an install is
        // trying to reach -- so nothing ever re-checked whether the install
        // had worked, and the controller installed again on the next tick.
        // The `Verifying` state now asks for the restatus explicitly; this
        // only makes sure a fresh tick is available to carry it.
        if fresh {
            // The helper first, and always: it is the one fact that stops a
            // start, and the observation that carries it must never be the
            // stale one. See `refresh_helper`.
            life.refresh_helper();
            life.probe();
        }

        let observation = life.observe(fresh, window);
        let now = life.started.elapsed().as_secs_f64();
        let (next, effects) = controller::step(&life.state, &observation, now);
        note_transition(&life, &next, &observation);
        life.state = next;
        if !matches!(life.state, controller::State::Rescuing { .. }) {
            // A report is read once, by the tick that leaves `Rescuing`.
            life.rescue_done = None;
        }
        apply(app, window, &mut life, effects, &observation);

        std::thread::sleep(paint);
    }
}

// -- entry point ------------------------------------------------------------

/// What the command line asked for, before a window exists.
///
/// Three answers, and only three: this is a window, not a CLI. `--version`
/// exists so a release smoke -- and a person -- can ask a binary which release
/// it is without reading its bytes, which is the question BUG-0 made
/// unanswerable. `--reset-window` is BUG-7's escape hatch for the case where
/// there is no window left to click a tray item in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Invocation {
    Run,
    PrintVersion,
    ResetWindow,
}

/// Read the invocation from the arguments, ignoring the program name.
///
/// Pure, and unknown arguments simply run the window: an app launched by a
/// desktop environment can be handed arguments nobody here chose, and refusing
/// to open because of one would be a window that does not open.
pub fn invocation(args: &[String]) -> Invocation {
    for argument in args {
        match argument.as_str() {
            "--version" | "-V" => return Invocation::PrintVersion,
            "--reset-window" => return Invocation::ResetWindow,
            _ => {}
        }
    }
    Invocation::Run
}

/// The release this binary names itself, for `--version`.
pub fn version_line() -> String {
    format!(
        "My Claude Code desktop app {}",
        RELEASE_TAG.unwrap_or("(development build)")
    )
}

/// Take over from a staged replacement, or hand over to one. Runs before
/// anything else in `run()`; see `swap` for the whole argument.
///
/// Returns `false` when this process has handed over and must exit.
fn take_over_or_hand_over() -> bool {
    let Ok(current) = std::env::current_exe() else {
        return true;
    };
    match swap::plan(&current, swap::staged_path(&current).is_file()) {
        swap::Plan::Nothing => {
            if let Some(directory) = current.parent() {
                swap::sweep_aside(directory);
            }
            let _ = EXE_PATH.set(current);
            true
        }
        swap::Plan::Adopt { canonical } => {
            let _ = EXE_PATH.set(swap::adopt(&current, &canonical));
            true
        }
        swap::Plan::Relaunch { staged } => match std::process::Command::new(&staged).spawn() {
            Ok(_) => false,
            Err(error) => {
                // A staged binary that will not start is not a reason to have
                // no window: carry on as the build we already are, and leave
                // the staged file for the next attempt.
                eprintln!("the staged desktop app could not be started: {error}");
                let _ = EXE_PATH.set(current);
                true
            }
        },
    }
}

/// Build and run the application.
pub fn run() {
    // First of all: if the process that started us is still finishing, wait.
    // It is holding the single-instance group and the file we are about to
    // rename. See `SWAP_DELAY_ENV`.
    let delay = swap_delay(std::env::var(SWAP_DELAY_ENV).ok().as_deref());
    if !delay.is_zero() {
        std::thread::sleep(delay);
    }

    // Then, before the single-instance plugin, before the builder, before
    // anything else: a start is the one moment at which neither the old binary
    // nor the staged one is being held open, and it is the only moment the
    // swap can be made.
    if !take_over_or_hand_over() {
        return;
    }

    let args: Vec<String> = std::env::args().skip(1).collect();
    match invocation(&args) {
        Invocation::PrintVersion => {
            // `windows_subsystem = "windows"` means Windows allocates no
            // console of its own, but an inherited or redirected stdout still
            // works -- which is how a script asks this question.
            println!("{}", version_line());
            return;
        }
        // The file itself is deleted in `setup()`, which is the first
        // place the data directory is resolved -- and it is deleted there
        // before the window is built, so the very first paint is already the
        // configured size, centred.
        Invocation::ResetWindow => RESET_WINDOW.store(true, Ordering::SeqCst),
        Invocation::Run => {}
    }

    let mut builder = tauri::Builder::default();
    // First, so a second launch is answered before anything else is set up.
    if !separate_instance(std::env::var(SEPARATE_INSTANCE_ENV).ok().as_deref()) {
        builder = builder.plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
            raise(app);
        }));
    }
    builder
        .invoke_handler(tauri::generate_handler![
            shell_retry,
            shell_ready,
            shell_page,
            shell_take_port
        ])
        // The first page this window ever finishes loading is the shell's own,
        // and its URL is whatever the platform's asset protocol actually is --
        // `tauri://` on some, `http://tauri.localhost/` on Windows. Reading it
        // here rather than assuming it is what stops a navigation back to the
        // splash from landing on a scheme this platform does not serve.
        .on_page_load(|webview, payload| {
            if payload.event() == PageLoadEvent::Finished {
                let _ = LOCAL_URL.set(payload.url().to_string());
                let _ = webview.window().set_title("My Claude Code");
                // BUG-2: a reload used to leave the window showing the
                // splash's "Checking the server..." over a loop that was
                // working perfectly, and the only recovery anybody found was
                // to close the app. The page is re-pushed here and pulled by
                // the document itself on load; either one alone would still
                // lose a race.
                if let Some(main) = webview
                    .window()
                    .app_handle()
                    .get_webview_window(MAIN_WINDOW)
                {
                    repush_current_page(&main);
                    // 7.71.0: the busy banner survives a reload of the
                    // dashboard, and the last notification reaches the
                    // dashboard a rescue ends on.
                    let local = LOCAL_URL.get().cloned().unwrap_or_default();
                    let on_dashboard = payload.url().to_string() != local;
                    reinject_banners(&main, on_dashboard);
                }
            }
        })
        .on_window_event(|window, event| match event {
            WindowEvent::CloseRequested { api, .. } => {
                if should_hide_on_close(
                    CLOSE_TO_TRAY.load(Ordering::SeqCst),
                    QUITTING.load(Ordering::SeqCst),
                ) {
                    api.prevent_close();
                    if let Some(webview) = window.app_handle().get_webview_window(MAIN_WINDOW) {
                        save_geometry(&webview);
                        let _ = webview.hide();
                    }
                } else if let Some(webview) = window.app_handle().get_webview_window(MAIN_WINDOW) {
                    save_geometry(&webview);
                }
            }
            WindowEvent::Destroyed => QUITTING.store(true, Ordering::SeqCst),
            _ => {}
        })
        .setup(|app| {
            let handle = app.handle().clone();
            let directory = data_dir(&handle);
            let state_path = window_state::state_path(&directory);
            if RESET_WINDOW.load(Ordering::SeqCst) {
                let _ = window_state::clear(&state_path);
            }
            let remembered = window_state::load(&state_path);

            let window =
                WebviewWindowBuilder::new(app, MAIN_WINDOW, WebviewUrl::App("index.html".into()))
                    .title("My Claude Code")
                    .min_inner_size(
                        f64::from(window_state::MIN_WIDTH),
                        f64::from(window_state::MIN_HEIGHT),
                    )
                    // One flag, on every page this window loads, including the
                    // dashboard. It says only "a process with a lifecycle tick
                    // is watching this server", and the dashboard's Update
                    // button reads it to ask the helper NOT to restart -- this
                    // window owns the restart from 6.61.0 (GAP-3). It is not a
                    // capability and it grants nothing: the same page in a
                    // browser tab simply does not see it and the helper
                    // restarts as it always has.
                    .initialization_script(SHELL_MARKER_SCRIPT)
                    .inner_size(FIRST_PAINT_WIDTH, FIRST_PAINT_HEIGHT)
                    .center()
                    .build()?;

            // Remembered geometry is physical, and is re-applied physically,
            // so a window on a scaled display comes back the size it was
            // rather than the size a logical round trip would make it.
            //
            // It is applied only when it survives `geometry_is_usable`
            // (BUG-7). A rectangle that does not is left alone entirely: the
            // window keeps the first-paint size the builder just centred, and
            // `apply_window_size` replaces it with the operator's configured
            // size the moment the first status document arrives. Restoring an
            // off-screen rectangle "and then fixing it" would show the user a
            // window that vanishes.
            let usable = remembered
                .rect()
                .is_some_and(|rect| window_state::geometry_is_usable(rect, &work_areas(&window)));
            if usable {
                if let Some(rect) = remembered.rect() {
                    let _ = window.set_size(tauri::PhysicalSize::new(rect.width, rect.height));
                    let _ = window.set_position(tauri::PhysicalPosition::new(rect.x, rect.y));
                }
                if remembered.maximized {
                    let _ = window.maximize();
                }
            } else if remembered != window_state::WindowState::default() {
                eprintln!(
                    "the remembered window geometry is not on any screen; opening at the \
                     configured size instead"
                );
            }
            let loop_handle = handle.clone();
            std::thread::spawn(move || {
                let Some(window) = loop_handle.get_webview_window(MAIN_WINDOW) else {
                    return;
                };
                run_controller(&loop_handle, &window);
            });
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("the My Claude Code window could not be started");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialises the tests that read or write the process-wide remembered
    /// configuration directory (`LAST_CONFIG_DIR`).
    static LAST_CONFIG_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn a_window_asks_to_be_replaced_only_when_it_knows_it_is_the_wrong_one() {
        // BUG-0: the wheel pinned v6.58.3 and the machine ran v6.43.0 for
        // fifteen releases, because nothing ever compared the two.
        assert!(shell_is_stale(Some("v6.43.0"), Some("v6.59.0")));
        assert!(!shell_is_stale(Some("v6.59.0"), Some("v6.59.0")));
        // Whitespace is not a release.
        assert!(!shell_is_stale(Some("v6.59.0"), Some(" v6.59.0\n")));
        // A build with no tag of its own -- a developer's -- must never ask
        // Python to replace it: it does not know what it is, and acting on
        // missing information is how a working window gets swapped for a guess.
        assert!(!shell_is_stale(None, Some("v6.59.0")));
        assert!(!shell_is_stale(Some(""), Some("v6.59.0")));
        // And a wheel too old to say what it pins is not an accusation either.
        assert!(!shell_is_stale(Some("v6.43.0"), None));
        assert!(!shell_is_stale(Some("v6.43.0"), Some("")));
    }

    #[test]
    fn a_restart_waits_for_the_window_that_asked_for_it_to_finish() {
        // The window pressing "Restart now" is holding the single-instance
        // group. A child that started immediately would find its window, hand
        // its arguments over and exit -- leaving no window and no update.
        assert_eq!(swap_delay(Some("2000")), Duration::from_millis(2000));
        // Nothing to wait for on an ordinary launch.
        assert_eq!(swap_delay(None), Duration::ZERO);
        assert_eq!(swap_delay(Some("")), Duration::ZERO);
        assert_eq!(swap_delay(Some("soon")), Duration::ZERO);
        // And never long enough to look like a window that did not open.
        assert_eq!(swap_delay(Some("600000")), Duration::from_millis(10_000));
    }

    #[test]
    fn the_command_line_has_exactly_three_answers() {
        assert_eq!(invocation(&[]), Invocation::Run);
        assert_eq!(
            invocation(&["--version".to_owned()]),
            Invocation::PrintVersion
        );
        assert_eq!(invocation(&["-V".to_owned()]), Invocation::PrintVersion);
        assert_eq!(
            invocation(&["--reset-window".to_owned()]),
            Invocation::ResetWindow
        );
        // An argument a desktop environment supplied is not a reason to
        // refuse to open a window.
        assert_eq!(
            invocation(&["--enable-features=Whatever".to_owned()]),
            Invocation::Run
        );
    }

    #[test]
    fn the_version_line_says_what_this_build_is_or_says_it_does_not_know() {
        let line = version_line();
        assert!(line.starts_with("My Claude Code desktop app "), "{line}");
        match RELEASE_TAG {
            // The release build: `shell-release.yml` stamps the tag it is
            // uploading to, and `--version` is how a smoke reads it back.
            Some(tag) => assert!(line.ends_with(tag), "{line}"),
            None => assert!(line.ends_with("(development build)"), "{line}"),
        }
    }

    #[test]
    fn a_launch_stands_apart_only_when_it_was_asked_to() {
        // Unset, empty and whitespace all mean the ordinary single-instance
        // behaviour: a second launch raises the window you already have.
        assert!(!separate_instance(None));
        assert!(!separate_instance(Some("")));
        assert!(!separate_instance(Some("   ")));
        assert!(separate_instance(Some("1")));
    }

    #[test]
    fn closing_hides_the_window_when_there_is_a_tray_to_hide_into() {
        // The reported behaviour: "when I close the desktop app it should
        // minimize to tray so I can reopen it from the tray. Right now closing
        // the desktop app also closes the tray."
        assert!(should_hide_on_close(true, false));
    }

    #[test]
    fn closing_ends_the_app_when_the_user_asked_for_that() {
        assert!(!should_hide_on_close(false, false));
    }

    #[test]
    fn quit_is_never_turned_into_a_hide() {
        // Quit sets the flag before it closes the window. An app whose Quit
        // hides it is an app that cannot be quit.
        assert!(!should_hide_on_close(true, true));
        assert!(!should_hide_on_close(false, true));
    }

    #[test]
    fn the_config_directory_is_remembered_so_it_survives_mcc_desktop_going_missing() {
        // The one moment the shell most needs the configuration directory is
        // the moment it cannot ask for it: `mcc-desktop` is not runnable,
        // which is exactly when an update helper may be rewriting the shims.
        // Nothing is resolved here (C1) -- this is the last answer Python
        // gave, kept so the receipt can be read without asking again.
        let _lock = LAST_CONFIG_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
            *guard = None;
        }
        assert_eq!(last_config_dir(), None);
        remember_config_dir("C:\\Users\\somebody\\config-dir");
        assert_eq!(
            last_config_dir().as_deref(),
            Some("C:\\Users\\somebody\\config-dir")
        );
        // A blank answer is not an answer and must not erase a good one.
        remember_config_dir("   ");
        assert_eq!(
            last_config_dir().as_deref(),
            Some("C:\\Users\\somebody\\config-dir")
        );
        if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
            *guard = None;
        }
    }

    #[test]
    fn nothing_is_believed_to_be_installing_before_a_status_has_ever_been_read() {
        // The first launch on a machine with no MCC at all: there is no
        // remembered configuration directory, so there is no receipt to read,
        // and the window must be free to install. A gate that blocked here
        // would be a shell that can never install anything.
        let _lock = LAST_CONFIG_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
            *guard = None;
        }
        assert_eq!(
            last_config_dir().map_or(controller::Helper::None, |dir| helper_state(&dir)),
            controller::Helper::None
        );
    }

    #[test]
    fn a_reload_is_answered_with_the_page_the_controller_is_on() {
        // BUG-2, as a unit test. Every page was *pushed* with `eval`, so F5
        // threw the state away and left "Checking the server..." over a loop
        // that was working. The page now pulls the state as it loads, and
        // `shell_page` is what it pulls.
        remember_page(Some(Page::Reconnecting {
            message: "still trying".to_owned(),
        }));
        assert_eq!(
            shell_page(),
            Some(Page::Reconnecting {
                message: "still trying".to_owned()
            })
        );
        // And the dashboard is deliberately not one of this shell's pages to
        // restore: a reload there reloads the dashboard.
        remember_page(None);
        assert_eq!(shell_page(), None);
    }

    #[test]
    fn every_lifecycle_state_has_a_tray_line() {
        // A tray whose status line stopped changing is the same defect as a
        // page that stopped repainting, in a smaller box.
        for state in [
            controller::State::Booting,
            controller::State::Attached,
            controller::State::Starting {
                since: 0.0,
                attempts: 1,
            },
            controller::State::Reconnecting { since: 0.0 },
            controller::State::Draining { since: 0.0 },
            controller::State::Updating { since: 0.0 },
            controller::State::RestartPending { since: 0.0 },
            controller::State::Installing { attempts: 1 },
            controller::State::Verifying { attempts: 1 },
            controller::State::Blocked {
                reason: controller::Blocked::ForeignPort,
            },
            controller::State::Busy { since: 0.0 },
            controller::State::Confirming {
                reason: controller::DeadReason::ListenerLost,
                first: 0.0,
                checks: 1,
                since: 0.0,
            },
            controller::State::Rescuing { since: 0.0 },
        ] {
            assert!(!tray_line(&state).is_empty(), "{}", state.name());
        }
    }

    #[test]
    fn a_transcript_line_carries_the_time_it_was_written() {
        let line = stamped("-- rescue finished --");
        assert!(line.starts_with('['), "{line}");
        assert!(line.contains(" UTC] -- rescue finished --"), "{line}");
        let clock = &line[1..9];
        assert_eq!(clock.len(), 8);
        assert_eq!(clock.as_bytes()[2], b':');
        assert_eq!(clock.as_bytes()[5], b':');
    }

    fn status_with_holder(holder: serde_json::Value) -> Status {
        let mut document = status::sample_json();
        document["holder"] = holder;
        status::parse_status(&document.to_string()).expect("parses")
    }

    #[test]
    fn the_os_listener_is_read_from_the_holder_and_could_not_tell_is_never_free() {
        use controller::Listener;
        // `absent` is a bind test the OS answered: the only free.
        assert_eq!(
            listener_from(&status_with_holder(serde_json::json!({"kind": "absent"}))),
            Listener::Free
        );
        for kind in [
            "ours_healthy",
            "ours_starting",
            "ours_draining",
            "ours_stale",
        ] {
            assert_eq!(
                listener_from(&status_with_holder(
                    serde_json::json!({"kind": kind, "pid": 4242, "identified": true})
                )),
                Listener::Held {
                    pid: Some(4242),
                    mcc: Some(true)
                },
                "{kind}"
            );
        }
        // 7.70.0's `identified: false`: the lookup failed. Alive, unknown.
        assert_eq!(
            listener_from(&status_with_holder(
                serde_json::json!({"kind": "foreign", "pid": null, "identified": false})
            )),
            Listener::Unknown
        );
        // A stranger the lookup did identify -- and an older wheel's
        // `foreign`, which 7.26.0 also never spawned over.
        for holder in [
            serde_json::json!({"kind": "foreign", "pid": 31337, "identified": true}),
            serde_json::json!({"kind": "foreign", "pid": 31337}),
        ] {
            assert_eq!(
                listener_from(&status_with_holder(holder)),
                Listener::Held {
                    pid: Some(31337),
                    mcc: Some(false)
                }
            );
        }
        // A kind this build has never heard of is not free.
        assert_eq!(
            listener_from(&status_with_holder(
                serde_json::json!({"kind": "brand-new"})
            )),
            Listener::Unknown
        );
    }

    #[test]
    fn a_strangers_pid_is_never_the_servers() {
        assert_eq!(
            status_server_pid(&status_with_holder(
                serde_json::json!({"kind": "foreign", "pid": 31337, "identified": true})
            )),
            None
        );
        assert_eq!(
            status_server_pid(&status_with_holder(
                serde_json::json!({"kind": "ours_stale", "pid": 4242})
            )),
            Some(4242)
        );
    }

    // -- F-SH-1a / F-SH-1b: the fresh tick's receipt and transcript reads ---

    /// A Lifecycle attached to a scratch configuration directory holding
    /// `receipt` and an installer transcript the receipt names.
    fn lifecycle_with_receipt(
        name: &str,
        receipt: impl FnOnce(&str) -> String,
        transcript: &str,
    ) -> (std::path::PathBuf, String, Lifecycle) {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("a clock after 1970")
            .as_nanos();
        let directory = std::env::temp_dir().join(format!("mcc-shell-lib-{name}-{stamp}"));
        let updates = directory.join("updates");
        std::fs::create_dir_all(&updates).expect("scratch updates directory");
        let log = updates.join("install-test.log");
        std::fs::write(&log, transcript).expect("scratch transcript");
        let log_path = log.to_string_lossy().replace('\\', "/");
        let config_dir = directory.to_string_lossy().into_owned();
        std::fs::write(updates.join("progress.json"), receipt(&log_path)).expect("scratch receipt");
        let mut document = status::sample_json();
        document["config_dir"] = serde_json::json!(config_dir);
        document["server_log"] = serde_json::json!(log_path);
        let status = status::parse_status(&document.to_string()).expect("sample parses");
        let mut life = Lifecycle::new();
        life.status = Some(status);
        (directory, log_path, life)
    }

    #[test]
    fn a_fresh_tick_with_a_live_helper_reads_the_receipt_once_and_still_tails_the_log() {
        let (directory, _log_path, mut life) = lifecycle_with_receipt(
            "alive",
            |log| {
                format!(
                    "{{\"stage\":\"installing\",\"message\":\"Installing the new version.\",\
                     \"helper_pid\":{},\"helper_done\":false,\"version\":\"8.96.13\",\
                     \"log\":\"{log}\"}}\n",
                    std::process::id()
                )
            },
            "Resolved 101 packages\nInstalling\n",
        );
        update_progress::test_probe::reset();
        life.refresh_helper();
        assert_eq!(
            update_progress::test_probe::receipt_reads(),
            1,
            "the fresh tick opens progress.json once, not once per reader"
        );
        assert_eq!(update_progress::test_probe::log_tail_reads(), 1);
        assert!(
            matches!(life.helper, controller::Helper::Alive { .. }),
            "{:?}",
            life.helper
        );
        assert_eq!(
            life.update.log_tail,
            vec!["Resolved 101 packages".to_owned(), "Installing".to_owned()]
        );
        assert_eq!(life.update.stages.len(), 1);
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn a_fresh_tick_with_a_finished_helper_reads_the_receipt_once() {
        let (directory, _log_path, mut life) = lifecycle_with_receipt(
            "finished",
            |log| {
                format!(
                    "{{\"stage\":\"done\",\"message\":\"8.96.13 is installed.\",\
                     \"helper_pid\":{},\"helper_done\":true,\
                     \"at\":\"2020-01-01T00:00:00Z\",\"log\":\"{log}\"}}\n",
                    std::process::id()
                )
            },
            "Resolved 101 packages\n",
        );
        update_progress::test_probe::reset();
        life.refresh_helper();
        assert_eq!(
            update_progress::test_probe::receipt_reads(),
            1,
            "three separate readers became one snapshot read"
        );
        assert!(
            matches!(
                life.helper,
                controller::Helper::Finished {
                    seconds_ago: Some(_),
                    ..
                }
            ),
            "{:?}",
            life.helper
        );
        assert_eq!(life.update.stages.len(), 1);
        assert!(
            life.update.log_path.as_deref().is_some(),
            "the narration still names the transcript"
        );
        assert_eq!(
            update_progress::test_probe::log_tail_reads(),
            0,
            "an old terminal record cannot show the transcript, so it is not read"
        );
        assert!(life.update.log_tail.is_empty());
        assert!(!controller::helper_may_be_replacing(&life.helper));
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn a_helper_inside_the_settle_window_still_gets_its_transcript_tail() {
        // The environment-replaced page shown while a just-finished helper
        // settles carries the installer's last lines; that tick must still
        // read them.
        let (directory, _log_path, mut life) = lifecycle_with_receipt(
            "settling",
            |log| {
                format!(
                    "{{\"stage\":\"done\",\"message\":\"8.96.13 is installed.\",\
                     \"helper_pid\":{},\"helper_done\":true,\"log\":\"{log}\"}}\n",
                    std::process::id()
                )
            },
            "Resolved 101 packages\nInstalling\n",
        );
        update_progress::test_probe::reset();
        life.refresh_helper();
        assert_eq!(update_progress::test_probe::receipt_reads(), 1);
        assert_eq!(update_progress::test_probe::log_tail_reads(), 1);
        assert!(
            matches!(
                life.helper,
                controller::Helper::Finished {
                    seconds_ago: Some(age),
                    ..
                } if age < controller::HELPER_SETTLE_SECONDS
            ),
            "{:?}",
            life.helper
        );
        assert!(controller::helper_may_be_replacing(&life.helper));
        assert_eq!(
            life.update.log_tail,
            vec!["Resolved 101 packages".to_owned(), "Installing".to_owned()]
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    // -- F-SH-1c: the status read runs on a worker and is applied on a tick --

    fn pending_request(recheck_candidate: bool) -> PendingRestatus {
        let (_sender, receiver) = mpsc::channel();
        PendingRestatus {
            rx: receiver,
            recheck_candidate,
            bootstrap: false,
        }
    }

    fn parsed_status(holder: serde_json::Value, config_dir: &str) -> Status {
        let mut document = status::sample_json();
        document["holder"] = holder;
        document["config_dir"] = serde_json::json!(config_dir);
        status::parse_status(&document.to_string()).expect("parses")
    }

    #[test]
    fn starting_a_status_read_returns_at_once_and_its_reply_is_taken_later() {
        let mut life = Lifecycle::new();
        let started = Instant::now();
        life.begin_restatus_with(false, false, |_wall| {
            std::thread::sleep(Duration::from_millis(600));
            RestatusReply::Parsed(Box::new(
                status::parse_status(&status::sample_json().to_string()).expect("sample parses"),
            ))
        });
        let waited = started.elapsed();
        assert!(
            waited < Duration::from_millis(300),
            "the tick thread waited {waited:?} on the status worker"
        );
        assert!(life.restatus_in_flight());
        assert!(
            life.poll_restatus().is_none(),
            "a reply must not be applied before the worker answered"
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut arrived = None;
        while Instant::now() < deadline {
            if let Some(pair) = life.poll_restatus() {
                arrived = Some(pair);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let (reply, pending) = arrived.expect("the worker answered inside 5 s");
        assert!(started.elapsed() >= Duration::from_millis(550));
        assert!(!life.restatus_in_flight());
        assert!(!pending.bootstrap);
        assert!(!pending.recheck_candidate);
        match reply {
            RestatusReply::Parsed(status) => assert_eq!(status.schema, 1),
            other => panic!("expected the parsed sample, got {other:?}"),
        }
    }

    #[test]
    fn a_status_read_already_in_flight_is_not_started_twice() {
        let mut life = Lifecycle::new();
        let (release, held) = mpsc::channel::<()>();
        life.begin_restatus_with(false, false, move |_wall| {
            let _ = held.recv_timeout(Duration::from_secs(5));
            RestatusReply::NotInstalled
        });
        let second_ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = std::sync::Arc::clone(&second_ran);
        life.begin_restatus_with(false, false, move |_wall| {
            flag.store(true, Ordering::SeqCst);
            RestatusReply::NotInstalled
        });
        release.send(()).expect("release the first worker");
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut arrived = None;
        while Instant::now() < deadline {
            if let Some(pair) = life.poll_restatus() {
                arrived = Some(pair);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(arrived.is_some(), "the first worker answered");
        assert!(
            !second_ran.load(Ordering::SeqCst),
            "a read already in flight must not be replaced by a second one"
        );
    }

    #[test]
    fn the_bootstrap_flag_rides_with_the_pending_read() {
        let mut life = Lifecycle::new();
        life.begin_restatus_with(true, true, |_wall| RestatusReply::NotInstalled);
        assert!(life.restatus_is_bootstrap());
        assert!(life.restatus_in_flight());
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut arrived = None;
        while Instant::now() < deadline {
            if let Some(pair) = life.poll_restatus() {
                arrived = Some(pair);
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let (reply, pending) = arrived.expect("the worker answered inside 5 s");
        assert!(matches!(reply, RestatusReply::NotInstalled), "{reply:?}");
        assert!(pending.bootstrap);
        assert!(pending.recheck_candidate);
        assert!(!life.restatus_in_flight());
    }

    #[test]
    fn every_status_run_outcome_maps_to_the_reply_the_old_match_arms_took() {
        let raw = status::sample_json().to_string();
        match classify_status_run(Ok(raw)) {
            RestatusReply::Parsed(status) => assert_eq!(status.schema, 1),
            other => panic!("parsed sample became {other:?}"),
        }
        let expected_error = match status::parse_status("not json") {
            Err(error) => error.to_string(),
            Ok(_) => panic!("not json must not parse"),
        };
        match classify_status_run(Ok("not json".to_owned())) {
            RestatusReply::Unparseable(detail) => assert_eq!(detail, expected_error),
            other => panic!("bad json became {other:?}"),
        }
        assert!(matches!(
            classify_status_run(Err(process::StatusRunError::NotInstalled)),
            RestatusReply::NotInstalled
        ));
        match classify_status_run(Err(process::StatusRunError::Broken {
            detail: "will not run".to_owned(),
        })) {
            RestatusReply::Broken { detail } => assert_eq!(detail, "will not run"),
            other => panic!("broken became {other:?}"),
        }
        match classify_status_run(Err(process::StatusRunError::Failed {
            code: Some(7),
            stderr: "boom".to_owned(),
        })) {
            RestatusReply::Failed { code, stderr } => {
                assert_eq!(code, Some(7));
                assert_eq!(stderr, "boom");
            }
            other => panic!("failed became {other:?}"),
        }
        match classify_status_run(Err(process::StatusRunError::Failed {
            code: None,
            stderr: String::new(),
        })) {
            RestatusReply::Failed { code, stderr } => {
                assert_eq!(code, None);
                assert!(stderr.is_empty());
            }
            other => panic!("failed without a code became {other:?}"),
        }
        match classify_status_run(Err(process::StatusRunError::Unrunnable(
            "no spawn".to_owned(),
        ))) {
            RestatusReply::Unrunnable(detail) => assert_eq!(detail, "no spawn"),
            other => panic!("unrunnable became {other:?}"),
        }
    }

    #[test]
    fn applying_a_parsed_status_is_the_old_success_arm() {
        let _lock = LAST_CONFIG_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut life = Lifecycle::new();
        life.status_health = controller::StatusHealth::Unreadable {
            detail: "stale".to_owned(),
        };
        INSTALLS_RUN.store(7, Ordering::SeqCst);
        let config_dir = std::env::temp_dir()
            .join("mcc-shell-restatus-none")
            .to_string_lossy()
            .into_owned();
        let status = parsed_status(
            serde_json::json!({"kind": "ours_healthy", "pid": 4242, "image": "python.exe"}),
            &config_dir,
        );
        life.apply_restatus_data(
            pending_request(false),
            RestatusReply::Parsed(Box::new(status)),
        );
        assert_eq!(INSTALLS_RUN.load(Ordering::SeqCst), 0);
        assert_eq!(life.status_health, controller::StatusHealth::Ok);
        assert!(life.broken_detail.is_none());
        assert_eq!(
            life.listener,
            controller::Listener::Held {
                pid: Some(4242),
                mcc: Some(true)
            }
        );
        assert!(life.listener_at.is_some());
        assert_eq!(life.status_pid, Some(4242));
        assert_eq!(life.holder, controller::Holder::OursHealthy);
        assert_eq!(
            life.status
                .as_ref()
                .map(|status| status.config_dir.as_str()),
            Some(config_dir.as_str())
        );
        assert_eq!(life.helper, controller::Helper::None);
        assert!(!life.recheck_now);
        assert_eq!(last_config_dir().as_deref(), Some(config_dir.as_str()));
        if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
            *guard = None;
        }
        INSTALLS_RUN.store(0, Ordering::SeqCst);
    }

    #[test]
    fn the_recheck_rule_is_the_observation_half_and_the_result_half() {
        let _lock = LAST_CONFIG_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let config_dir = std::env::temp_dir()
            .join("mcc-shell-restatus-none")
            .to_string_lossy()
            .into_owned();
        for (candidate, holder, want) in [
            (true, serde_json::json!({"kind": "absent"}), true),
            (false, serde_json::json!({"kind": "absent"}), false),
            (
                true,
                serde_json::json!({"kind": "ours_healthy", "pid": 4242}),
                false,
            ),
        ] {
            let mut life = Lifecycle::new();
            let status = parsed_status(holder, &config_dir);
            life.apply_restatus_data(
                pending_request(candidate),
                RestatusReply::Parsed(Box::new(status)),
            );
            assert_eq!(life.recheck_now, want, "candidate={candidate}");
        }
        if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
            *guard = None;
        }
    }

    #[test]
    fn every_restatus_failure_arm_sets_the_same_health_and_helper_as_before() {
        let _lock = LAST_CONFIG_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mut life = Lifecycle::new();
        life.apply_restatus_data(
            pending_request(false),
            RestatusReply::Unparseable("bad document".to_owned()),
        );
        assert_eq!(
            life.status_health,
            controller::StatusHealth::Unreadable {
                detail: "bad document".to_owned()
            }
        );

        // NotInstalled and Broken both look up the remembered configuration
        // directory for a receipt to narrate from.
        let (directory, _log, with_receipt) = lifecycle_with_receipt(
            "restatus-failure",
            |log| {
                format!(
                    "{{\"stage\":\"done\",\"message\":\"done.\",\"helper_pid\":{},\
                     \"helper_done\":true,\"at\":\"2020-01-01T00:00:00Z\",\"log\":\"{log}\"}}\n",
                    std::process::id()
                )
            },
            "transcript\n",
        );
        let config_dir = with_receipt
            .status
            .as_ref()
            .expect("a status")
            .config_dir
            .clone();
        remember_config_dir(&config_dir);

        let mut not_installed = Lifecycle::new();
        not_installed.apply_restatus_data(pending_request(false), RestatusReply::NotInstalled);
        assert_eq!(
            not_installed.status_health,
            controller::StatusHealth::NotInstalled
        );
        assert!(matches!(
            not_installed.helper,
            controller::Helper::Finished { .. }
        ));

        let mut broken = Lifecycle::new();
        broken.apply_restatus_data(
            pending_request(false),
            RestatusReply::Broken {
                detail: "the shim is broken".to_owned(),
            },
        );
        assert_eq!(broken.status_health, controller::StatusHealth::NotInstalled);
        assert_eq!(broken.broken_detail.as_deref(), Some("the shim is broken"));
        assert!(matches!(broken.helper, controller::Helper::Finished { .. }));

        let mut failed = Lifecycle::new();
        failed.apply_restatus_data(
            pending_request(false),
            RestatusReply::Failed {
                code: Some(7),
                stderr: "boom".to_owned(),
            },
        );
        assert_eq!(
            failed.status_health,
            controller::StatusHealth::Unreadable {
                detail: "mcc-desktop --print-status exited with 7. boom".to_owned()
            }
        );

        let mut failed_unknown = Lifecycle::new();
        failed_unknown.apply_restatus_data(
            pending_request(false),
            RestatusReply::Failed {
                code: None,
                stderr: String::new(),
            },
        );
        assert_eq!(
            failed_unknown.status_health,
            controller::StatusHealth::Unreadable {
                detail: "mcc-desktop --print-status exited with an unknown status. ".to_owned()
            }
        );

        let mut unrunnable = Lifecycle::new();
        unrunnable.apply_restatus_data(
            pending_request(false),
            RestatusReply::Unrunnable("could not spawn".to_owned()),
        );
        assert_eq!(
            unrunnable.status_health,
            controller::StatusHealth::Unreadable {
                detail: "mcc-desktop could not be run: could not spawn".to_owned()
            }
        );

        if let Ok(mut guard) = LAST_CONFIG_DIR.lock() {
            *guard = None;
        }
        std::fs::remove_dir_all(&directory).ok();
    }

    #[test]
    fn a_worker_that_died_without_answering_is_a_failed_status_run() {
        let mut life = Lifecycle::new();
        let (sender, receiver) = mpsc::channel::<RestatusReply>();
        life.restatus = Some(PendingRestatus {
            rx: receiver,
            recheck_candidate: false,
            bootstrap: false,
        });
        drop(sender);
        let (reply, _pending) = life
            .poll_restatus()
            .expect("a disconnected worker is a reply");
        match reply {
            RestatusReply::Failed { code, stderr } => {
                assert_eq!(code, None);
                assert!(stderr.contains("ended without a reply"), "{stderr}");
            }
            other => panic!("expected a failed run, got {other:?}"),
        }
        assert!(!life.restatus_in_flight());
    }

    // -- F-SH-1d: redundant lifecycle work removed --------------------------

    #[test]
    fn helper_state_reads_the_receipt_once() {
        // `helper_state` used to call `active_helper` and then
        // `read_stage_with_age`: two opens of the same file whenever no helper
        // was alive. One snapshot read gives the same helper.
        let now_pid = std::process::id();
        let (directory, _log, life) = lifecycle_with_receipt(
            "helper-state-finished",
            |log| {
                format!(
                    "{{\"stage\":\"done\",\"message\":\"8.96.13 is installed.\",\
                     \"helper_pid\":{now_pid},\"helper_done\":true,\
                     \"at\":\"2020-01-01T00:00:00Z\",\"log\":\"{log}\"}}\n"
                )
            },
            "transcript\n",
        );
        let config_dir = life.status.as_ref().expect("status").config_dir.clone();
        update_progress::test_probe::reset();
        let helper = helper_state(&config_dir);
        assert_eq!(update_progress::test_probe::receipt_reads(), 1);
        assert!(
            matches!(
                helper,
                controller::Helper::Finished {
                    seconds_ago: Some(_),
                    ..
                }
            ),
            "{helper:?}"
        );
        std::fs::remove_dir_all(&directory).ok();

        let (directory, _log, life) = lifecycle_with_receipt(
            "helper-state-alive",
            |log| {
                format!(
                    "{{\"stage\":\"installing\",\"message\":\"Installing the new version.\",\
                     \"helper_pid\":{now_pid},\"helper_done\":false,\"version\":\"8.96.13\",\
                     \"log\":\"{log}\"}}\n"
                )
            },
            "transcript\n",
        );
        let config_dir = life.status.as_ref().expect("status").config_dir.clone();
        update_progress::test_probe::reset();
        let helper = helper_state(&config_dir);
        assert_eq!(update_progress::test_probe::receipt_reads(), 1);
        assert!(
            matches!(helper, controller::Helper::Alive { .. }),
            "{helper:?}"
        );
        std::fs::remove_dir_all(&directory).ok();
    }

    static RESCUE_LOG_CALLS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    fn counting_log_path(_life: &Lifecycle) -> PathBuf {
        RESCUE_LOG_CALLS.fetch_add(1, Ordering::SeqCst);
        std::env::temp_dir().join(format!("mcc-shell-rescue-log-{}.log", std::process::id()))
    }

    #[test]
    fn the_rescue_log_path_is_built_only_when_a_rescue_finished() {
        RESCUE_LOG_CALLS.store(0, Ordering::SeqCst);
        let mut life = Lifecycle::new();
        assert!(!life.poll_rescue(counting_log_path));
        assert_eq!(
            RESCUE_LOG_CALLS.load(Ordering::SeqCst),
            0,
            "a tick with no rescue does not build the log path"
        );

        let (sender, receiver) = mpsc::channel();
        life.rescue_rx = Some(receiver);
        assert!(!life.poll_rescue(counting_log_path));
        assert_eq!(
            RESCUE_LOG_CALLS.load(Ordering::SeqCst),
            0,
            "a rescue still running builds nothing"
        );

        sender
            .send(controller::RescueOutcome {
                result: controller::RescueResult::PortFree,
                reason: controller::DeadReason::ProcessGone,
                known_pid: None,
                child_pid: None,
                servers: Vec::new(),
                left_alone: Vec::new(),
                detail: String::new(),
                stop_wait_seconds: 0.0,
            })
            .expect("send the outcome");
        assert!(life.poll_rescue(counting_log_path));
        assert_eq!(RESCUE_LOG_CALLS.load(Ordering::SeqCst), 1);
        assert!(life.rescue_done.is_some());
        assert!(life.rescue_rx.is_none());
        std::fs::remove_file(counting_log_path(&life)).ok();
    }

    #[test]
    fn the_tick_cadence_is_one_derivation_shared_with_facts() {
        let mut life = Lifecycle::new();
        assert_eq!(life.tick_seconds(), controller::DEFAULT_TICK_SECONDS);
        assert_eq!(
            life.tick(),
            Duration::from_secs_f64(controller::DEFAULT_TICK_SECONDS)
        );
        for (raw, want) in [
            (serde_json::Value::Null, controller::DEFAULT_TICK_SECONDS),
            (serde_json::json!(4.0), 4.0),
            (serde_json::json!(0.0), controller::DEFAULT_TICK_SECONDS),
            (serde_json::json!(-3.0), controller::DEFAULT_TICK_SECONDS),
        ] {
            let mut document = status::sample_json();
            document["tick_seconds"] = raw;
            life.status = Some(status::parse_status(&document.to_string()).expect("parses"));
            life.state = controller::State::Attached;
            assert_eq!(life.tick_seconds(), want);
            assert_eq!(
                life.facts().tick_seconds,
                want,
                "facts and tick share one derivation"
            );
            assert_eq!(life.tick(), Duration::from_secs_f64(want.max(1.0)));
            // listener_fresh's window is two of the same ticks, floored at 1.
            life.last_answer = None;
            life.listener_at = Some(Instant::now() - Duration::from_millis(100));
            assert!(life.listener_fresh());
            life.listener_at =
                Some(Instant::now() - Duration::from_secs_f64(2.0 * want.max(1.0) + 1.0));
            assert!(!life.listener_fresh());
        }

        // While a start is in flight the document's health interval applies,
        // floored at the paint tick.
        for (interval, want) in [(0.5, controller::PAINT_TICK_SECONDS), (2.5, 2.5)] {
            let mut document = status::sample_json();
            document["health_check_interval_seconds"] = serde_json::json!(interval);
            life.status = Some(status::parse_status(&document.to_string()).expect("parses"));
            life.state = controller::State::Starting {
                since: 0.0,
                attempts: 1,
            };
            assert_eq!(life.tick(), Duration::from_secs_f64(want));
        }
    }
}
