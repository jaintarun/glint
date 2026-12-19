#!/usr/bin/env bash
set -euo pipefail

# Build a native macOS Glint.app bundle with Info.plist, AppIcon.icns, and ad-hoc codesign.
#
# Usage:
#   ./scripts/bundle-macos.sh             # builds target/release/Glint.app (menu bar app, LSUIElement=true)
#   ./scripts/bundle-macos.sh --dock      # builds with Dock icon visible (LSUIElement=false)
#   ./scripts/bundle-macos.sh --install   # also copies to /Applications/Glint.app

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="Glint"
BUNDLE_ID="dev.glint.app"
VERSION="$(grep '^version = ' "$REPO_ROOT/Cargo.toml" | head -n1 | sed -E 's/.*"([^"]+)".*/\1/')"
LSUI_ELEMENT="true"
INSTALL=false

for arg in "$@"; do
  case "$arg" in
    --dock) LSUI_ELEMENT="false" ;;
    --install) INSTALL=true ;;
    *)
      echo "Unknown option: $arg" >&2
      echo "Usage: $0 [--dock] [--install]" >&2
      exit 1
      ;;
  esac
done

echo "Building release binary (glint-app)..."
cd "$REPO_ROOT"
cargo build --release -p glint-app

APP_DIR="$REPO_ROOT/target/release/${APP_NAME}.app"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$REPO_ROOT/target/release/glint" "$APP_DIR/Contents/MacOS/glint"
chmod +x "$APP_DIR/Contents/MacOS/glint"

# Generate crisp minimalist AppIcon.icns using built-in macOS CoreGraphics/sips/iconutil
ICON_TMP="$(mktemp -d)"
trap 'rm -rf "$ICON_TMP"' EXIT
ICONSET="$ICON_TMP/AppIcon.iconset"
mkdir -p "$ICONSET"

swift - "$ICON_TMP/icon_1024.png" <<'SWIFT'
import AppKit
import Foundation

let outPath = CommandLine.arguments[1]
let size = NSSize(width: 1024, height: 1024)
let rep = NSBitmapImageRep(
    bitmapDataPlanes: nil,
    pixelsWide: 1024,
    pixelsHigh: 1024,
    bitsPerSample: 8,
    samplesPerPixel: 4,
    hasAlpha: true,
    isPlanar: false,
    colorSpaceName: .deviceRGB,
    bytesPerRow: 0,
    bitsPerPixel: 0
)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

// macOS squircle background with deep slate-indigo gradient
let pad: CGFloat = 96
let rect = NSRect(x: pad, y: pad, width: 1024 - pad * 2, height: 1024 - pad * 2)
let path = NSBezierPath(roundedRect: rect, xRadius: 190, yRadius: 190)
let grad = NSGradient(colors: [
    NSColor(calibratedRed: 0.14, green: 0.19, blue: 0.34, alpha: 1.0),
    NSColor(calibratedRed: 0.06, green: 0.08, blue: 0.15, alpha: 1.0),
])!
grad.draw(in: path, angle: -90)

// Subtle border highlight
NSColor(calibratedWhite: 1.0, alpha: 0.14).setStroke()
path.lineWidth = 10
path.stroke()

// Crisp magnifying glass + sparkle glint
let lensCenter = NSPoint(x: 470, y: 554)
let lensRadius: CGFloat = 175
let lens = NSBezierPath(
    ovalIn: NSRect(
        x: lensCenter.x - lensRadius,
        y: lensCenter.y - lensRadius,
        width: lensRadius * 2,
        height: lensRadius * 2
    )
)
NSColor(calibratedRed: 0.42, green: 0.78, blue: 1.0, alpha: 0.16).setFill()
lens.fill()
NSColor(calibratedRed: 0.92, green: 0.96, blue: 1.0, alpha: 0.96).setStroke()
lens.lineWidth = 46
lens.stroke()

let handle = NSBezierPath()
handle.move(to: NSPoint(x: 598, y: 426))
handle.line(to: NSPoint(x: 736, y: 288))
handle.lineWidth = 54
handle.lineCapStyle = .round
handle.stroke()

// Four-point "glint" star inside lens
let star = NSBezierPath()
let sx: CGFloat = 470, sy: CGFloat = 554, r1: CGFloat = 68, r2: CGFloat = 18
star.move(to: NSPoint(x: sx, y: sy + r1))
star.line(to: NSPoint(x: sx + r2, y: sy + r2))
star.line(to: NSPoint(x: sx + r1, y: sy))
star.line(to: NSPoint(x: sx + r2, y: sy - r2))
star.line(to: NSPoint(x: sx, y: sy - r1))
star.line(to: NSPoint(x: sx - r2, y: sy - r2))
star.line(to: NSPoint(x: sx - r1, y: sy))
star.line(to: NSPoint(x: sx - r2, y: sy + r2))
star.close()
NSColor(calibratedRed: 0.48, green: 0.85, blue: 1.0, alpha: 1.0).setFill()
star.fill()

NSGraphicsContext.restoreGraphicsState()
let png = rep.representation(using: .png, properties: [:])!
try png.write(to: URL(fileURLWithPath: outPath))
SWIFT

for sz in 16 32 128 256 512; do
  sips -z "$sz" "$sz" "$ICON_TMP/icon_1024.png" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
  sz2=$((sz * 2))
  sips -z "$sz2" "$sz2" "$ICON_TMP/icon_1024.png" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP_DIR/Contents/Resources/AppIcon.icns"

cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleExecutable</key>
    <string>glint</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${VERSION}</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>LSUIElement</key>
    <${LSUI_ELEMENT}/>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_DIR"
echo "Built $APP_DIR (LSUIElement=${LSUI_ELEMENT}, version ${VERSION})"

if $INSTALL; then
  rm -rf "/Applications/${APP_NAME}.app"
  cp -R "$APP_DIR" "/Applications/${APP_NAME}.app"
  echo "Installed to /Applications/${APP_NAME}.app"
fi
