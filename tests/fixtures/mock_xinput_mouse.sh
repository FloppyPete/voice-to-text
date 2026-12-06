#!/usr/bin/env bash
# Minimal xinput stub for mouse_buttons_trigger.sh tests (--dry-run and supervisor mock).

DEFAULT_LIST_WITH_MOUSE='⎡ Virtual core pointer                          id=2	[master pointer  (3)]
⎜   ↳ Virtual core XTEST pointer                id=4	[slave  pointer  (2)]
⎜   ↳ BT5.0 Mouse                               id=17	[slave  pointer  (2)]
⎜   ↳ Logitech USB Receiver                     id=18	[slave  pointer  (2)]
⎣ Virtual core keyboard                         id=3	[master keyboard (2)]'

DEFAULT_LIST_NO_MOUSE='⎡ Virtual core pointer                          id=2	[master pointer  (3)]
⎜   ↳ Virtual core XTEST pointer                id=4	[slave  pointer  (2)]
⎜   ↳ Logitech USB Receiver                     id=18	[slave  pointer  (2)]
⎣ Virtual core keyboard                         id=3	[master keyboard (2)]'

LIST_WITH_MOUSE_22='⎡ Virtual core pointer                          id=2	[master pointer  (3)]
⎜   ↳ Virtual core XTEST pointer                id=4	[slave  pointer  (2)]
⎜   ↳ BT5.0 Mouse                               id=22	[slave  pointer  (2)]
⎣ Virtual core keyboard                         id=3	[master keyboard (2)]'

emit_list() {
  if [[ -n "${MOUSE_MOCK_LIST_FILE:-}" && -f "$MOUSE_MOCK_LIST_FILE" ]]; then
    cat "$MOUSE_MOCK_LIST_FILE"
    return 0
  fi
  if [[ -n "${MOUSE_MOCK_PHASE_FILE:-}" ]]; then
    local phase=0
    [[ -f "$MOUSE_MOCK_PHASE_FILE" ]] && phase="$(cat "$MOUSE_MOCK_PHASE_FILE")"
    local next=$((phase + 1))
    echo "$next" >"$MOUSE_MOCK_PHASE_FILE"
    case "$phase" in
      0) printf '%s\n' "$DEFAULT_LIST_WITH_MOUSE" ;;
      1) printf '%s\n' "$DEFAULT_LIST_NO_MOUSE" ;;
      2) printf '%s\n' "$LIST_WITH_MOUSE_22" ;;
      *) printf '%s\n' "$LIST_WITH_MOUSE_22" ;;
    esac
    return 0
  fi
  if [[ "${MOUSE_MOCK_ABSENT:-}" == "1" ]]; then
    printf '%s\n' "$DEFAULT_LIST_NO_MOUSE"
    return 0
  fi
  printf '%s\n' "$DEFAULT_LIST_WITH_MOUSE"
}

case "${1:-}" in
  list)
    emit_list
    ;;
  get-button-map)
    if [[ "${MOUSE_MOCK_SIMULATE_BT_RESET:-}" == "1" ]]; then
      echo "1 2 3 4 5 6 7 8 9 10 11 12"
      exit 0
    fi
    if [[ -n "${MOUSE_MOCK_MAP_FILE:-}" ]]; then
      if [[ -f "$MOUSE_MOCK_MAP_FILE" ]]; then
        cat "$MOUSE_MOCK_MAP_FILE"
      else
        echo "1 2 3 4 5 6 7 8 9 10 11 12" >"$MOUSE_MOCK_MAP_FILE"
        cat "$MOUSE_MOCK_MAP_FILE"
      fi
      exit 0
    fi
    echo "1 2 3 4 5 6 7 8 9 10 11 12"
    ;;
  set-button-map)
    shift
    shift
    if [[ -n "${MOUSE_MOCK_MAP_FILE:-}" ]]; then
      echo "$@" >"$MOUSE_MOCK_MAP_FILE"
    fi
    exit 0
    ;;
  test-xi2)
    shift
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --root)
          shift
          ;;
        *)
          shift
          ;;
      esac
    done
    if [[ "${MOUSE_MOCK_XI2_INSTANT_EXIT:-}" == "1" ]]; then
      exit 0
    fi
    if [[ "${MOUSE_MOCK_XI2_BUTTON8:-}" == "1" ]]; then
      echo "EVENT type 13 (RawButtonPress)"
      echo "      detail: 8"
      sleep 60
    fi
    if [[ "${MOUSE_MOCK_XI2_BUTTON9:-}" == "1" ]]; then
      echo "EVENT type 13 (XiRawButtonPress)"
      echo "      detail: 9"
      sleep 60
    fi
    sleep 60
    ;;
  *)
    echo "mock xinput: unsupported $*" >&2
    exit 1
    ;;
esac
