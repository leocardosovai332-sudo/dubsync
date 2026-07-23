//! Real cursor position during an external (Explorer → window) file drag.
//!
//! Neither winit nor egui can tell us where the pointer is while a file is being
//! dragged in from the OS:
//!
//! - `winit` 0.30's Windows drop target *receives* the point — `IDropTarget::
//!   DragEnter` / `DragOver` / `Drop` all take a `POINTL` — but discards it, and
//!   `DragOver` emits no event at all. So `WindowEvent::HoveredFile` /
//!   `DroppedFile` carry only a path.
//! - `egui-winit` therefore pushes into `hovered_files` / `dropped_files` without
//!   ever touching the pointer position.
//! - During the OLE drag loop the target window gets no `WM_MOUSEMOVE`, so
//!   `pointer.hover_pos()` stays `None` (or frozen at a pre-drag position) for the
//!   whole gesture.
//!
//! Without this module the drop router has nothing to hit-test against and can
//! only guess — which is why dubsync used to fall back to "fill the empty slot",
//! sending every drop to master, then always to donor once master was set.
//!
//! So we ask the OS directly and convert screen → egui coordinates.

use eframe::egui;

/// Pointer position in egui coordinates (points, origin at the client-area
/// top-left), or `None` when it can't be determined.
///
/// Prefers the live OS cursor, since that is the only source that stays correct
/// during a drag; falls back to egui's own pointer for platforms without an
/// implementation (and for ordinary in-window interaction).
pub fn drag_pointer_pos(ctx: &egui::Context) -> Option<egui::Pos2> {
    os_cursor_in_window(ctx).or_else(|| ctx.input(|i| i.pointer.hover_pos()))
}

#[cfg(target_os = "windows")]
fn os_cursor_in_window(ctx: &egui::Context) -> Option<egui::Pos2> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::UI::WindowsAndMessaging::GetCursorPos;

    let mut pt = POINT { x: 0, y: 0 };
    // SAFETY: `pt` is a live, correctly-aligned `POINT` we own for the duration
    // of the call; `GetCursorPos` only writes through the pointer.
    if unsafe { GetCursorPos(&mut pt) }.is_err() {
        return None;
    }

    let inner = ctx.input(|i| i.viewport().inner_rect)?;
    let ppp = ctx.pixels_per_point();
    if ppp <= 0.0 {
        return None;
    }
    Some(screen_px_to_window_points(
        pt.x as f32,
        pt.y as f32,
        ppp,
        inner.min,
    ))
}

/// Convert an absolute screen position in **physical pixels** into egui
/// coordinates (points, origin at the client-area top-left).
///
/// `inner_min` is `viewport().inner_rect.min`: the client area's screen position
/// expressed in *points* (egui-winit builds it as `inner_position_px / ppp`), so
/// dividing the cursor by the same scale factor first puts both in the same units
/// before we rebase onto the window origin.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
fn screen_px_to_window_points(x_px: f32, y_px: f32, ppp: f32, inner_min: egui::Pos2) -> egui::Pos2 {
    egui::pos2(x_px / ppp - inner_min.x, y_px / ppp - inner_min.y)
}

#[cfg(not(target_os = "windows"))]
fn os_cursor_in_window(_ctx: &egui::Context) -> Option<egui::Pos2> {
    // X11/Wayland/macOS have the same winit gap; until there's an equivalent
    // query here we fall back to egui's pointer, which at least stays correct on
    // backends that do deliver motion during a drag.
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At 100 % scaling the transform is a plain rebase onto the window origin.
    #[test]
    fn rebases_onto_window_origin_at_1x() {
        let inner_min = egui::pos2(100.0, 50.0);
        let p = screen_px_to_window_points(340.0, 250.0, 1.0, inner_min);
        assert!((p.x - 240.0).abs() < 1e-3, "x = {}", p.x);
        assert!((p.y - 200.0).abs() < 1e-3, "y = {}", p.y);
    }

    /// At 150 % scaling the physical cursor must be divided by the scale factor
    /// before rebasing — `inner_min` is already in points. Getting this wrong
    /// skews the hit-test further the more the window is offset from the origin,
    /// which is exactly the case that silently mis-routes drops on a HiDPI screen.
    #[test]
    fn divides_physical_pixels_by_scale_factor() {
        let ppp = 1.5;
        // Window client origin at 300 physical px = 200 points.
        let inner_min = egui::pos2(200.0, 100.0);
        // Cursor 90 points right / 60 points down of the client origin.
        let cursor_px = (300.0 + 90.0 * ppp, 150.0 + 60.0 * ppp);
        let p = screen_px_to_window_points(cursor_px.0, cursor_px.1, ppp, inner_min);
        assert!((p.x - 90.0).abs() < 1e-3, "x = {}", p.x);
        assert!((p.y - 60.0).abs() < 1e-3, "y = {}", p.y);
    }

    /// A cursor above/left of the client area yields negative coordinates, which
    /// `Rect::contains` correctly rejects — so drops outside every zone still fall
    /// through to the caller's fallback instead of hitting the first zone.
    #[test]
    fn position_outside_client_area_is_negative() {
        let inner_min = egui::pos2(200.0, 100.0);
        let p = screen_px_to_window_points(10.0, 10.0, 1.0, inner_min);
        assert!(p.x < 0.0 && p.y < 0.0, "expected negative, got {p:?}");
        let zone = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(400.0, 300.0));
        assert!(!zone.contains(p));
    }
}
