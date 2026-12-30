//! The game window's boot screen before wgpu's first frame: the renderer's
//! device and pipelines take seconds to build, and winit's window sits white
//! until a frame is presented. The game draws its boot animation
//! (`ui_theme::BootPainter`) on the CPU meanwhile and shows it with GDI here.

use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS, GetDC, ReleaseDC, SetDIBitsToDevice,
};

/// Shows `pixels` (`0x00RRGGBB`, top row first, `width` by `height`) at the top left of the
/// client area of the window at `hwnd`.
pub fn paint(hwnd: isize, pixels: &[u32], width: u32, height: u32) {
    let (Ok(w), Ok(h)) = (i32::try_from(width), i32::try_from(height)) else {
        return;
    };
    if w == 0 || h == 0 || pixels.len() as u64 != u64::from(width) * u64::from(height) {
        return;
    }
    let hwnd = hwnd as HWND;
    // SAFETY: an all-zero `BITMAPINFO` is a valid value of this plain C struct.
    let mut info: BITMAPINFO = unsafe { std::mem::zeroed() };
    info.bmiHeader = BITMAPINFOHEADER {
        biSize: size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: w,
        // Negative: the first row is the top one.
        biHeight: -h,
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        ..info.bmiHeader
    };
    // SAFETY: `hwnd` is a valid window handle owned by the caller; `pixels` holds the
    // `width * height` 32-bit texels `info` describes (checked above), and the DC is
    // released before returning.
    unsafe {
        let dc = GetDC(hwnd);
        if dc.is_null() {
            return;
        }
        SetDIBitsToDevice(
            dc,
            0,
            0,
            width,
            height,
            0,
            0,
            0,
            height,
            pixels.as_ptr().cast(),
            &info,
            DIB_RGB_COLORS,
        );
        let _ = ReleaseDC(hwnd, dc);
    }
}
