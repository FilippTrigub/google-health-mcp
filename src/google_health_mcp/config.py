"""Configuration paths, constants and shared token checks for the Google Health MCP server."""

import math
import os
from pathlib import Path

# Default config and data paths (XDG-compatible; override via environment variables)
_DEFAULT_CONFIG_DIR = Path.home() / ".config" / "google-health-mcp"
_DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "google-health-mcp" / "google_health.db"

# Config and data paths (overridable via environment variables)
CONFIG_DIR = Path(os.environ.get("GOOGLE_HEALTH_MCP_CONFIG_DIR", _DEFAULT_CONFIG_DIR))
DB_PATH = Path(os.environ.get("GOOGLE_HEALTH_MCP_DB_PATH", _DEFAULT_DB_PATH))

# Offline / cache-only mode: when truthy, the server needs no credentials and
# makes no live API calls - it serves the local SQLite cache only. Useful for
# multi-host setups (one host syncs, others read the shared cache), CI, and
# privacy. See the "Offline / cache-only mode" section in the README.
OFFLINE_TRUTHY_VALUES = ("1", "true", "yes", "on")
# Only meaningful to `doctor`, which warns about a value in neither set - those
# are typos that silently leave offline mode off. Anything here reads as "off"
# deliberately and must not be reported as a mistake.
OFFLINE_FALSY_VALUES = ("0", "false", "no", "off")
OFFLINE_MODE = (
    os.environ.get("GOOGLE_HEALTH_MCP_OFFLINE", "").strip().lower() in OFFLINE_TRUTHY_VALUES
)

# Opt-in write mode: when truthy, `auth` also requests the `.writeonly` scopes
# in `GOOGLE_SCOPE_WRITERS` and the server registers the write tools. Off by
# default so existing installs stay strictly read-only.
WRITE_ENABLED = (
    os.environ.get("GOOGLE_HEALTH_MCP_WRITE", "").strip().lower() in OFFLINE_TRUTHY_VALUES
)

# Google Health API. The client file is Google's downloaded Desktop-client
# JSON, read as-is rather than reshaped, so a user can drop it in unedited.
GOOGLE_CLIENT_PATH = CONFIG_DIR / "google_client.json"
GOOGLE_TOKENS_PATH = CONFIG_DIR / "google_tokens.json"
GOOGLE_API_BASE = "https://health.googleapis.com/v4"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"

# Each read-only scope requested, and what is read under it: data types by
# their API path, and the calls outside the data-point collection by function
# name. Never a writeonly scope here - opt-in write scopes live in
# `GOOGLE_SCOPE_WRITERS` below and are requested only when `WRITE_ENABLED`.
#
# A grant does not gain scopes on refresh, so a scope left out costs every
# user a second consent. A scope with no reader is a permission granted for
# nothing, and `test_no_scope_is_asked_for_that_nothing_reads` holds this map
# equal to what the package actually fetches, in both directions.
#
# Each data type sits under the scope developers.google.com/health/data-types
# lists for it; a wrong placement answers 403. The discovery document's scope
# list is incomplete; check the Cloud console for which scopes exist.
GOOGLE_SCOPE_READERS: dict[str, tuple[str, ...]] = {
    "activity_and_fitness": (
        "steps",
        "distance",
        "floors",
        "total-calories",
        "active-zone-minutes",
        "exercise",
        "daily-vo2-max",
        "sedentary-period",
        "altitude",
        "swim-lengths-data",
    ),
    "health_metrics_and_measurements": (
        "daily-resting-heart-rate",
        "daily-heart-rate-zones",
        "daily-heart-rate-variability",
        "daily-oxygen-saturation",
        "daily-respiratory-rate",
        "respiratory-rate-sleep-summary",
        "daily-sleep-temperature-derivations",
        "weight",
        "body-fat",
        "core-body-temperature",
        "height",
    ),
    "sleep": ("sleep",),
    "nutrition": ("nutrition-log", "hydration-log"),
    "ecg": ("electrocardiogram",),
    "irn": ("irregular-rhythm-notification", "get_irn_profile"),
    "settings": ("list_paired_devices", "get_settings"),
    "profile": ("get_profile",),
    # Exercise routes; Google requires it together with activity_and_fitness.
    "location": ("export_exercise_tcx",),
}
GOOGLE_SCOPE_PREFIX = "https://www.googleapis.com/auth/googlehealth."

# Opt-in write scopes, requested only when GOOGLE_HEALTH_MCP_WRITE is truthy.
# Kept separate from `GOOGLE_SCOPE_READERS` so a missing write scope never
# causes read syncs to skip nutrition or activity types under the same short
# name.
GOOGLE_SCOPE_WRITERS: dict[str, tuple[str, ...]] = {
    "nutrition": ("nutrition-log",),
    "activity_and_fitness": ("exercise",),
}


def requested_scopes(write_enabled: bool | None = None) -> str:
    """Space-separated OAuth scopes requested during `auth`."""
    enabled = WRITE_ENABLED if write_enabled is None else write_enabled
    scopes = [f"{GOOGLE_SCOPE_PREFIX}{name}.readonly" for name in GOOGLE_SCOPE_READERS]
    if enabled:
        scopes.extend(f"{GOOGLE_SCOPE_PREFIX}{name}.writeonly" for name in GOOGLE_SCOPE_WRITERS)
    return " ".join(scopes)


GOOGLE_SCOPES = requested_scopes()


def missing_scopes(granted) -> list[str] | None:
    """The requested read scopes a grant lacks, by short name, or None if unknown.

    `granted` is the space-separated string Google reports; anything else,
    a blank string included, means nothing was recorded, which is not the same
    as nothing granted.
    """
    if not isinstance(granted, str) or not granted.strip():
        return None
    held = set(granted.split())
    return [n for n in GOOGLE_SCOPE_READERS if f"{GOOGLE_SCOPE_PREFIX}{n}.readonly" not in held]


def missing_write_scopes(granted) -> list[str] | None:
    """The opt-in write scopes a grant lacks, by short name, or None if unknown.

    Kept separate from `missing_scopes` so a missing `.writeonly` permission
    never makes read syncs skip data types that share the same short name.
    """
    if not isinstance(granted, str) or not granted.strip():
        return None
    held = set(granted.split())
    return [n for n in GOOGLE_SCOPE_WRITERS if f"{GOOGLE_SCOPE_PREFIX}{n}.writeonly" not in held]


def write_scope_for(data_type: str) -> str:
    """Return the short write-scope name authorising writes to `data_type`."""
    for scope, types in GOOGLE_SCOPE_WRITERS.items():
        if data_type in types:
            return scope
    raise ValueError(f"{data_type} is not a writable data type")


def is_number(value) -> bool:
    """Whether a JSON value is a number a float holds: `true` is an int, and `Infinity` parses."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_token(value) -> bool:
    """Whether a value is RFC 6749's token syntax (A.12, A.17) and not only spaces."""
    return (
        isinstance(value, str) and value.isascii() and value.isprintable() and bool(value.strip())
    )


GOOGLE_CALLBACK_PORT = 8081
GOOGLE_REDIRECT_URI = f"http://localhost:{GOOGLE_CALLBACK_PORT}"

# An access token lasts an hour, which is what `expires_in` reports when the
# response omits it.
GOOGLE_TOKEN_LIFETIME = 3600

# How long before its expiry an access token stops being sent and is refreshed.
ACCESS_TOKEN_REFRESH_BUFFER = 300

# Every type the cache holds. Read by the CLI's `--types` help and by
# `doctor`'s freshness check, and asserted equal to `GOOGLE_SYNC_HANDLERS` by
# a seam test - a type here with no handler is a table nothing can ever fill.
#
# It does NOT drive the sync: both `all` expansions read the handler map, so
# the order here is the order the help text prints, not the order a sync runs.
# Trends and compare validate against `_TREND_FNS`, which is deliberately
# narrower: episodes and records, one reading or one day's list each, have no
# daily series.
CACHED_DATA_TYPES = (
    "heart_rate",
    "heart_rate_zones",
    "activity",
    "exercises",
    "sleep",
    "weight",
    "spo2",
    "hrv",
    "azm",
    "breathing_rate",
    "skin_temperature",
    "core_temperature",
    "cardio_fitness",
    "food_log",
    "ecg",
    "irn",
    "account",
    "height",
    "exercise_routes",
    "sleep_sessions",
    "weight_readings",
    "body_fat_readings",
    "sedentary_periods",
    "altitude_gains",
    "swim_lengths",
    "respiratory_rate_sleep",
    "food_entries",
    "water_entries",
)
