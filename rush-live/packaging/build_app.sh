#!/usr/bin/env bash
# Rush Live.app: native shell + embedded Python 3.12 + MLX + bundled model weights -> dist/RushLive-<ver>.dmg
#
#   bash packaging/build_app.sh                 # default: bundles rush-0.3b
#   RUSH_BUNDLE_MODELS=rush-0.3b,rush-0.8b bash packaging/build_app.sh
#
# Signing identity (same order as between-mac/scripts/bundle-app.sh): $RUSH_CODESIGN_IDENTITY, else an installed
# "Developer ID Application" cert, else "Apple Development", else ad-hoc. Notarization runs only with a Developer ID
# identity AND $RUSH_NOTARY_PROFILE (an `xcrun notarytool store-credentials` keychain profile).
# Secrets are never bundled: the app reads API keys only from the user's Keychain.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VERSION="${RUSH_VERSION:-0.1.0}"
BUILD_NO="$(date +%Y%m%d%H%M)"
MODELS="${RUSH_BUNDLE_MODELS:-rush-0.3b}"
APP="dist/Rush Live.app"
DMG="dist/RushLive-$VERSION.dmg"

if [[ -n "${RUSH_CODESIGN_IDENTITY:-}" ]]; then
  ID="$RUSH_CODESIGN_IDENTITY"
else
  ID="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Developer ID Application:[^"]*\)".*/\1/p' | head -n1)"
  [[ -z "$ID" ]] && ID="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/.*"\(Apple Development:[^"]*\)".*/\1/p' | head -n1)"
  [[ -z "$ID" ]] && ID="-"
fi
echo "==> signing identity: ${ID%%(*}"

echo "==> weights ($MODELS)"
[[ -f build/weights/MANIFEST.json ]] || python3 packaging/export_weights.py build/weights --models "$MODELS"
echo "==> embedded Python"
[[ -x build/python/bin/python3.12 ]] || bash packaging/build_python.sh build/python
echo "==> icon"
if [[ ! -f build/AppIcon.icns ]]; then
  swift packaging/make_icon.swift build/AppIcon.iconset >/dev/null
  iconutil -c icns build/AppIcon.iconset -o build/AppIcon.icns
fi
echo "==> on-device TTS helper"
mkdir -p build/bin
swiftc -O rushlive/tts/RushTTS.swift -o build/bin/rush-tts
echo "==> native shell"
(cd macos && swift build -c release --product RushLive >/dev/null)
SHELL_BIN="$(cd macos && swift build -c release --show-bin-path)/RushLive"

echo "==> assemble $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Helpers" "$APP/Contents/Resources/app/probe"
cp "$SHELL_BIN" "$APP/Contents/MacOS/RushLive"
cp build/bin/rush-tts "$APP/Contents/Helpers/rush-tts"
sed -e "s/__VERSION__/$VERSION/" -e "s/__BUILD__/$BUILD_NO/" packaging/Info.plist > "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
cp build/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
cp -cR build/python "$APP/Contents/Resources/python" 2>/dev/null || cp -R build/python "$APP/Contents/Resources/python"
cp -cR build/weights "$APP/Contents/Resources/weights" 2>/dev/null || cp -R build/weights "$APP/Contents/Resources/weights"
rsync -a --exclude "__pycache__" --exclude "*.pyc" --exclude "*.swift" rushlive "$APP/Contents/Resources/app/"
rsync -a web "$APP/Contents/Resources/app/"
rsync -a probe/audio "$APP/Contents/Resources/app/probe/"
cp README.md PROTOCOL.md "$APP/Contents/Resources/app/" 2>/dev/null || true
find "$APP" -name ".DS_Store" -delete

echo "==> sign (inside-out)"
SIGN=(codesign --force --options runtime --timestamp=none --sign "$ID")
[[ "$ID" == Developer\ ID* ]] && SIGN=(codesign --force --options runtime --timestamp --sign "$ID")
n=0
while IFS= read -r -d '' f; do
  if file -b "$f" | grep -q "Mach-O"; then "${SIGN[@]}" "$f" >/dev/null 2>&1 || { echo "sign failed: $f" >&2; exit 1; }; n=$((n+1)); fi
done < <(find "$APP/Contents/Resources" "$APP/Contents/Helpers" -type f \( -name "*.so" -o -name "*.dylib" -o -perm -u+x \) -print0)
echo "    $n embedded binaries signed"
"${SIGN[@]}" --entitlements packaging/RushLive.entitlements "$APP" >/dev/null
codesign --verify --deep --strict "$APP" && echo "    codesign verify: ok"
du -sh "$APP" | awk '{print "    app size:", $1}'

if [[ "${RUSH_NO_DMG:-0}" != "1" ]]; then
  echo "==> dmg"
  rm -rf build/dmg "$DMG"
  mkdir -p build/dmg
  cp -cR "$APP" build/dmg/ 2>/dev/null || cp -R "$APP" build/dmg/
  ln -s /Applications build/dmg/Applications
  hdiutil create -volname "Rush Live" -srcfolder build/dmg -ov -format UDZO "$DMG" >/dev/null
  rm -rf build/dmg
  [[ "$ID" != "-" ]] && codesign --force --timestamp=none --sign "$ID" "$DMG" >/dev/null 2>&1 || true
  du -h "$DMG" | awk '{print "    dmg:", $1, $2}'
  if [[ "$ID" == Developer\ ID* && -n "${RUSH_NOTARY_PROFILE:-}" ]]; then
    echo "==> notarize"
    xcrun notarytool submit "$DMG" --keychain-profile "$RUSH_NOTARY_PROFILE" --wait
    xcrun stapler staple "$DMG"
  else
    echo "==> notarization skipped (needs a Developer ID Application identity + RUSH_NOTARY_PROFILE)"
  fi
fi
shasum -a 256 "$DMG" 2>/dev/null | awk '{print "    sha256:", $1}'
