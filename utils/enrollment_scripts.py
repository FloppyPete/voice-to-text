"""Fixed enrollment reading scripts (local-only enrollment; no cloud)."""

DEFAULT_ENROLLMENT_SCRIPT = (
    "I'm setting up a voice assistant on my own computer, "
    "and everything it hears stays on this machine. The quick brown fox jumps over the lazy dog. "
    "Please turn the living room lights down to thirty percent, and remind me to call the "
    "insurance office on Tuesday at nine. The evenings are finally getting cooler this time "
    "of year. Seven, fourteen, twenty-one, twenty-eight. "
    "Add milk, eggs, and coffee to the shopping list. What time is it, and is there anything "
    "on the calendar today? Thank you, that's all for now."
)

CUSTOM_ENROLLMENT_SCRIPT = (
    "Custom enrollment script - replace this text with your own reading passage."
)

ENROLLMENT_SCRIPTS = {
    "default": ("Default script", DEFAULT_ENROLLMENT_SCRIPT),
    "custom": ("Custom script (edit utils/enrollment_scripts.py)", CUSTOM_ENROLLMENT_SCRIPT),
}
