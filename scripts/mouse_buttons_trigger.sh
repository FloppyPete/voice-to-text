#!/usr/bin/env bash
# Map side mouse buttons 8/9 to Whisper TOGGLE. X11: xinput (restores map on exit).
# Wayland: execs scripts/mouse_buttons_evdev.py (python-evdev).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_PYTHON="$PROJECT_ROOT/venv/bin/python"
TOGGLE_SCRIPT="$PROJECT_ROOT/scripts/whisper_trigger_once.py"

MOUSE_NAME="${MOUSE_NAME:-BT5.0 Mouse}"
DRY_RUN=0
DEBOUNCE_MS=300
POLL_SECONDS="${MOUSE_TRIGGER_POLL_SECONDS:-1}"
MAP_CHECK_SECONDS="${MOUSE_TRIGGER_MAP_CHECK_SECONDS:-2}"

usage() {
  echo "Usage: MOUSE_NAME='Device Name' $0 [--dry-run]" >&2
  echo "       $0 [--dry-run] [mouse device name]" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      MOUSE_NAME="$1"
      shift
      ;;
  esac
done

# Wayland (or MOUSE_TRIGGER_BACKEND=evdev): hand off to the python-evdev reader,
# which reads /dev/input directly (needs the 'input' group or a udev rule).
if [[ "${MOUSE_TRIGGER_BACKEND:-}" == "evdev" || "${XDG_SESSION_TYPE:-}" == "wayland" ]]; then
  EVDEV_SCRIPT="$SCRIPT_DIR/mouse_buttons_evdev.py"
  EVDEV_PY="python3"
  [[ -x "$VENV_PYTHON" ]] && EVDEV_PY="$VENV_PYTHON"
  EVDEV_ARGS=()
  [[ "$DRY_RUN" -eq 1 ]] && EVDEV_ARGS+=(--dry-run)
  exec "$EVDEV_PY" "$EVDEV_SCRIPT" "${EVDEV_ARGS[@]}" "$MOUSE_NAME"
fi

if [[ "${XDG_SESSION_TYPE:-}" != "x11" ]]; then
  echo "mouse_buttons_trigger.sh requires X11 or Wayland (XDG_SESSION_TYPE=x11|wayland). Current: ${XDG_SESSION_TYPE:-unset}" >&2
  exit 1
fi

if ! command -v xinput >/dev/null 2>&1; then
  echo "xinput not found (install xinput)" >&2
  exit 1
fi

if [[ ! -f "$TOGGLE_SCRIPT" ]]; then
  echo "Missing $TOGGLE_SCRIPT" >&2
  exit 1
fi

if [[ -x "$VENV_PYTHON" ]]; then
  PYTHON="$VENV_PYTHON"
else
  PYTHON="python3"
fi

find_device_id() {
  local name="$1"
  local listing line id
  if ! listing="$(xinput list 2>&1)"; then
    echo "mouse_buttons_trigger.sh: xinput list failed: ${listing:-unknown error}" >&2
    return 1
  fi
  line="$(grep -F -m1 "$name" <<<"$listing" || true)"
  if [[ -z "$line" ]]; then
    echo ""
    return 0
  fi
  id="$(sed -n 's/.*id=\([0-9]*\).*/\1/p' <<<"$line")"
  if [[ -z "$id" ]]; then
    echo "mouse_buttons_trigger.sh: matched line but no id= for MOUSE_NAME='$name'" >&2
    echo "  $line" >&2
    return 1
  fi
  echo "$id"
}

ACTIVE_DEVICE_ID=""
declare -a SAVED_ORIG_MAP=()

restore_active_map() {
  if [[ -z "$ACTIVE_DEVICE_ID" || ${#SAVED_ORIG_MAP[@]} -eq 0 ]]; then
    return 0
  fi
  local current="" set_err=""
  if current="$(find_device_id "$MOUSE_NAME" 2>/dev/null || true)"; then
    if [[ "$current" == "$ACTIVE_DEVICE_ID" ]]; then
      if ! set_err="$(xinput set-button-map "$ACTIVE_DEVICE_ID" "${SAVED_ORIG_MAP[@]}" 2>&1)"; then
        echo "mouse_buttons_trigger.sh: restore set-button-map $ACTIVE_DEVICE_ID failed: $set_err" >&2
      fi
    fi
  fi
  ACTIVE_DEVICE_ID=""
  SAVED_ORIG_MAP=()
}

on_exit() {
  restore_active_map
}

ensure_buttons_8_9_disabled() {
  local device_id="$1"
  local map_out set_err
  if ! map_out="$(xinput get-button-map "$device_id" 2>&1)"; then
    echo "mouse_buttons_trigger.sh: xinput get-button-map $device_id failed: $map_out" >&2
    return 1
  fi
  local -a current=()
  read -r -a current <<<"$map_out"
  if [[ ${#current[@]} -lt 9 ]]; then
    echo "Device $device_id ('$MOUSE_NAME') has fewer than 9 buttons; cannot map 8 and 9" >&2
    return 1
  fi
  if [[ "${current[7]}" == "0" && "${current[8]}" == "0" ]]; then
    return 0
  fi
  local new_map=("${current[@]}")
  new_map[7]=0
  new_map[8]=0
  if ! set_err="$(xinput set-button-map "$device_id" "${new_map[@]}" 2>&1)"; then
    echo "mouse_buttons_trigger.sh: xinput set-button-map $device_id failed: $set_err" >&2
    return 1
  fi
  echo "re-applied map" >&2
  return 0
}

init_device_map() {
  local device_id="$1"
  local map_out
  if ! map_out="$(xinput get-button-map "$device_id" 2>&1)"; then
    echo "mouse_buttons_trigger.sh: xinput get-button-map $device_id failed: $map_out" >&2
    return 1
  fi
  if [[ ${#SAVED_ORIG_MAP[@]} -eq 0 ]]; then
    read -r -a SAVED_ORIG_MAP <<<"$map_out"
    if [[ ${#SAVED_ORIG_MAP[@]} -lt 9 ]]; then
      echo "Device $device_id ('$MOUSE_NAME') has fewer than 9 buttons; cannot map 8 and 9" >&2
      SAVED_ORIG_MAP=()
      return 1
    fi
  fi
  ACTIVE_DEVICE_ID="$device_id"
  ensure_buttons_8_9_disabled "$device_id"
}

wait_for_device() {
  local id waiting=0
  while true; do
    if ! id="$(find_device_id "$MOUSE_NAME")"; then
      exit 1
    fi
    if [[ -n "$id" ]]; then
      echo "$id"
      return 0
    fi
    if [[ "$waiting" -eq 0 ]]; then
      echo "waiting for $MOUSE_NAME" >&2
      waiting=1
    fi
    sleep "$POLL_SECONDS"
  done
}

last_ms=0
now_ms() {
  date +%s%3N 2>/dev/null || "$PYTHON" -c "import time; print(int(time.time()*1000))"
}

run_toggle() {
  local btn="$1"
  local now last
  now="$(now_ms)"
  last="$last_ms"
  if [[ -n "$last" && $((now - last)) -lt $DEBOUNCE_MS ]]; then
    return 0
  fi
  last_ms="$now"
  echo "button press $btn" >&2
  "$PYTHON" "$TOGGLE_SCRIPT" --toggle >/dev/null 2>&1 || true
}

listen_for_buttons() {
  local device_id="$1"
  local want_detail=0 line btn fifo xi2_pid
  fifo="$(mktemp -u)"
  mkfifo "$fifo"
  xinput test-xi2 --root "$device_id" >"$fifo" 2>&1 &
  xi2_pid=$!
  exec 3<"$fifo"
  while true; do
    if IFS= read -r -t "$MAP_CHECK_SECONDS" line <&3; then
      if [[ "$line" == *RawButtonPress* || "$line" == *XiRawButtonPress* || "$line" == *ButtonPress* ]]; then
        want_detail=1
        continue
      fi
      if [[ "$want_detail" -eq 1 && "$line" =~ detail:[[:space:]]*([0-9]+) ]]; then
        btn="${BASH_REMATCH[1]}"
        want_detail=0
        if [[ "$btn" == "8" || "$btn" == "9" ]]; then
          ensure_buttons_8_9_disabled "$device_id" || true
          run_toggle "$btn"
          ensure_buttons_8_9_disabled "$device_id" || true
        fi
      fi
    else
      if ! kill -0 "$xi2_pid" 2>/dev/null; then
        wait "$xi2_pid" 2>/dev/null || true
        break
      fi
      ensure_buttons_8_9_disabled "$device_id" || true
    fi
  done
  exec 3<&-
  rm -f "$fifo"
  kill "$xi2_pid" 2>/dev/null || true
  wait "$xi2_pid" 2>/dev/null || true
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "dry-run: X11 session ok"
  device_id=""
  if ! device_id="$(find_device_id "$MOUSE_NAME")"; then
    exit 1
  fi
  if [[ -z "$device_id" ]]; then
    echo "dry-run: device not present, would wait (poll every ${POLL_SECONDS}s for '$MOUSE_NAME')"
    echo "dry-run: supervisor loop until device appears; re-scan after Bluetooth disconnect"
    exit 0
  fi
  echo "dry-run: device '$MOUSE_NAME' -> id=$device_id (current; id may change after reconnect)"
  echo "dry-run: would disable physical buttons 8 and 9 (map to 0) after each (re)connect"
  echo "dry-run: would re-check map every ${MAP_CHECK_SECONDS}s and on each button 8/9 press (re-applied map if BT reset)"
  echo "dry-run: would listen with: xinput test-xi2 --root $device_id"
  echo "dry-run: on button 8/9 press would run: $PYTHON $TOGGLE_SCRIPT --toggle"
  echo "dry-run: debounce ${DEBOUNCE_MS}ms; restore map on exit if device present"
  echo "dry-run: supervisor loop when listener ends (device idle / removed from xinput list)"
  exit 0
fi

trap on_exit EXIT INT TERM

while true; do
  device_id="$(wait_for_device)"
  if ! init_device_map "$device_id"; then
    sleep "$POLL_SECONDS"
    continue
  fi
  echo "listening on $MOUSE_NAME (id=$device_id)" >&2
  listen_for_buttons "$device_id" || true
  restore_active_map
  echo "device $MOUSE_NAME disconnected or idle; rescanning..." >&2
done
