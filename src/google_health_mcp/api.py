"""Google Health API client with automatic token refresh and paging.

One data type is spelled three different ways and each mistake fails
differently, so `GOOGLE_TYPES` carries all three rather than deriving them:
the request path is kebab-case, the filter field is snake_case, and the field
carrying the value in the response is camelCase. A wrong path is a 404 and a
wrong filter is a malformed request, but a wrong response field is a request
that succeeds while every page parses to nothing.

Quotas are per user: 300 requests a minute for a verified app, and 2.5 a
second for an unverified one - which is every install of this, since the
100-user cap makes verification unnecessary. Against that, a multi-year
backfill of every type is a few hundred requests.
"""

import http.client
import json
import logging
import re
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from typing import NamedTuple
from urllib.parse import quote, urlencode

from . import config
from .auth import RefreshNetworkError, TokenRefused, refresh_google_token
from .errors import GoogleHealthError, RejectedEntry

logger = logging.getLogger(__name__)


class HealthAuthError(GoogleHealthError):
    """Token expired or invalid, re-auth needed."""


ACCOUNT_NOT_LINKED_MESSAGE = (
    "The Google account this server is authorised as is not linked to Google Health. "
    "Run: google-health-mcp auth; if you have more than one Google account, choose "
    "the one your health data is in."
)


class AccountNotLinked(HealthAuthError):
    """The grant belongs to a Google account that is not linked to Google Health.

    Google answers every request with 400 `FAILED_PRECONDITION`, reason
    `ACCOUNT_NOT_LINKED`. Picking the wrong account on the consent screen is
    the cause measured here, and re-authorising is the fix for it.
    """


class HealthOfflineError(GoogleHealthError):
    """A live API call was attempted while offline/cache-only mode is on.

    Deliberately a sibling of HealthAPIError / HealthAuthError /
    HealthRateLimitError rather than one of them: run_sync() catches those per
    data type, which would swallow this and write spurious error rows to the
    cache. It is meant to propagate up to require_auth (and the CLI sync
    handler), which translate it into a single clean "offline mode" message.
    The shared GoogleHealthError base is not one of those catches.
    """


#: Longest a 429 may ask us to wait. The value is reported rather than slept
#: on today, and the bound is what makes it safe for anything that ever does:
#: a wait would happen on the thread serving an MCP tool call.
MAX_RATE_LIMIT_WAIT = 900


class HealthRateLimitError(GoogleHealthError):
    """Rate limited (429). Retry after reset seconds."""

    def __init__(self, reset_seconds: int = MAX_RATE_LIMIT_WAIT):
        self.reset_seconds = reset_seconds
        super().__init__(f"Rate limited. Retry in {reset_seconds}s.")


def _reset_seconds(error) -> int:
    """How long a 429 asks us to wait, bounded and never unparseable.

    `Retry-After` is the standard header and Google does not document whether
    it sends one, so its absence is ordinary rather than a fault. Its other
    documented form is an HTTP date, which is not read here - anything that is
    not a number of seconds falls back to the cap.
    """
    try:
        raw = error.headers.get("Retry-After", MAX_RATE_LIMIT_WAIT)
    except AttributeError:
        return MAX_RATE_LIMIT_WAIT
    try:
        # float first, so a fractional header keeps its value. OverflowError
        # is not a ValueError: int(float("inf")) raises it, where int("inf")
        # did not.
        seconds = int(float(raw))
    except (TypeError, ValueError, OverflowError):
        return MAX_RATE_LIMIT_WAIT
    if seconds < 0:
        return 0
    return min(seconds, MAX_RATE_LIMIT_WAIT)


#: Seconds to wait before asking again after a 500, 502 or 503. Every request
#: here is a read, so repeating one is safe; the total is kept short because
#: the wait happens on the thread serving a tool call.
SERVER_ERROR_WAITS = (1, 2, 4)


class HealthAPIError(GoogleHealthError):
    """General API error."""

    def __init__(self, message: str, status_code: int | None = None):
        self.status_code = status_code
        super().__init__(message)


class HealthNetworkError(HealthAPIError):
    """No answer, or a token refresh answered 200 with no token.

    The next request is likely to fare the same.
    """


# --- Google Health API ---

#: Server maximum. Larger values are truncated rather than refused, so asking
#: for more than this silently gets you this.
GOOGLE_MAX_PAGE_SIZE = 10000

#: Sleep and exercise cap at 25, for both the default and the maximum.
GOOGLE_SESSION_PAGE_SIZE = 25

#: A page loop with no ceiling hangs the thread serving a tool call if the
#: server keeps handing back tokens. Generous enough that no real window
#: reaches it: several years of intraday points at the maximum page size.
GOOGLE_MAX_PAGES = 500

#: The page count alone does not bound the wall clock - 500 requests at the
#: 30-second socket timeout is hours on the thread serving a tool call, which
#: is the same argument that bounds MAX_RATE_LIMIT_WAIT.
GOOGLE_WALK_DEADLINE = 600


class GoogleType(NamedTuple):
    """How one data type is spelled, filtered and paged.

    The three names differ and fail differently: `path` wrong is a 404,
    `filter_on` wrong is a malformed request, and `field` wrong is a request
    that succeeds while every page parses to nothing.
    """

    path: str
    field: str
    filter_on: str | None
    literal: str  # "date" or "timestamp"
    page_size: int = GOOGLE_MAX_PAGE_SIZE
    closed_range: bool = True
    #: Three types answer a list request with "List is not supported for data
    #: type X" and must be rolled up instead. They carry no filter, because
    #: sending one is always an error.
    listable: bool = True
    #: Longest range a single dailyRollUp accepts. 14 days for the calorie and
    #: heart-rate family, 90 for everything else.
    rollup_cap_days: int = 90


def _interval(path: str, field: str, **kw) -> GoogleType:
    return GoogleType(
        path, field, f"{path.replace('-', '_')}.interval.civil_start_time", "date", **kw
    )


def _daily(path: str, field: str, **kw) -> GoogleType:
    return GoogleType(path, field, f"{path.replace('-', '_')}.date", "date", **kw)


def _sample(path: str, field: str, **kw) -> GoogleType:
    return GoogleType(path, field, f"{path.replace('-', '_')}.sample_time.civil_time", "date", **kw)


def _rollup_only(path: str, field: str, cap_days: int) -> GoogleType:
    return GoogleType(path, field, None, "date", listable=False, rollup_cap_days=cap_days)


#: Every data type this package can read. Keyed by the request path, which is
#: the API's own identity for a type.
#:
#: Wider than what the sync uses: some entries here are catalogued rather
#: than read, either superseded by a `daily-*` twin or measured and rejected
#: (`activity-level`, whose reasons are in `google_sync.sync_activity`). A
#: type appearing here is not evidence that anything fetches it - the handler
#: map in `google_sync` is.
GOOGLE_TYPES: dict[str, GoogleType] = {
    t.path: t
    for t in (
        _interval("steps", "steps"),
        _interval("distance", "distance"),
        # Measured: these three refuse `list` outright. total-calories is the
        # only source for a day's total energy, BMR included - summing active
        # and basal instead is wrong, because basal returns no points at all
        # on some accounts and it is most of the number.
        _rollup_only("floors", "floors", 90),
        _rollup_only("total-calories", "totalCalories", 14),
        _rollup_only("calories-in-heart-rate-zone", "caloriesInHeartRateZone", 14),
        _interval("active-minutes", "activeMinutes", rollup_cap_days=14),
        _interval("activity-level", "activityLevel"),
        _interval("sedentary-period", "sedentaryPeriod"),
        _interval("altitude", "altitude"),
        _interval("swim-lengths-data", "swimLengthsData"),
        _interval("active-energy-burned", "activeEnergyBurned"),
        _interval("basal-energy-burned", "basalEnergyBurned"),
        _sample("heart-rate", "heartRate", rollup_cap_days=14),
        _interval("active-zone-minutes", "activeZoneMinutes"),
        _interval("time-in-heart-rate-zone", "timeInHeartRateZone"),
        _sample("heart-rate-variability", "heartRateVariability"),
        _sample("oxygen-saturation", "oxygenSaturation"),
        _sample("respiratory-rate-sleep-summary", "respiratoryRateSleepSummary"),
        _daily("daily-resting-heart-rate", "dailyRestingHeartRate"),
        _daily("daily-heart-rate-zones", "dailyHeartRateZones"),
        _daily("daily-heart-rate-variability", "dailyHeartRateVariability"),
        _daily("daily-oxygen-saturation", "dailyOxygenSaturation"),
        _daily("daily-respiratory-rate", "dailyRespiratoryRate"),
        _daily("daily-sleep-temperature-derivations", "dailySleepTemperatureDerivations"),
        _daily("daily-vo2-max", "dailyVo2Max"),
        _sample("weight", "weight"),
        _sample("body-fat", "bodyFat"),
        _sample("core-body-temperature", "coreBodyTemperature"),
        _sample("height", "height"),
        _sample("vo2-max", "vo2Max"),
        _interval("nutrition-log", "nutritionLog"),
        _interval("hydration-log", "hydrationLog"),
        # Sessions. Sleep bins on the end of the night, not its start, so a
        # night beginning on the 1st belongs to the 2nd.
        _interval("exercise", "exercise", page_size=GOOGLE_SESSION_PAGE_SIZE),
        GoogleType(
            "sleep",
            "sleep",
            "sleep.interval.civil_end_time",
            "date",
            page_size=GOOGLE_SESSION_PAGE_SIZE,
        ),
        # ECG accepts >= only; filtering on end time is unsupported, so the
        # window is open at the top and the caller drops what overruns it.
        GoogleType(
            "electrocardiogram",
            "electrocardiogram",
            "electrocardiogram.interval.start_time",
            "timestamp",
            closed_range=False,
        ),
        _interval("irregular-rhythm-notification", "irregularRhythmNotification"),
    )
}


def _google_filter(spec: GoogleType, start: date, end: date) -> str:
    """Build the range filter, in the literal form this type's field expects."""
    if spec.literal == "timestamp":
        low, high = f"{start.isoformat()}T00:00:00Z", f"{end.isoformat()}T00:00:00Z"
    else:
        low, high = start.isoformat(), end.isoformat()
    clause = f'{spec.filter_on} >= "{low}"'
    if spec.closed_range:
        clause += f' AND {spec.filter_on} < "{high}"'
    return clause


def _classify_google_api_error(error: urllib.error.HTTPError):
    """Map a refused data request to the cause a user can act on.

    A 403 is either a scope never granted or an app that never left Testing,
    and the remedies differ. The body is read to tell them apart; nothing
    from it reaches the message.
    """
    if error.code == 401:
        # Not a permissions question: the token itself was rejected, so the
        # publish-or-tester advice below would send the user somewhere useless.
        return HealthAuthError("Google rejected the access token. Run: google-health-mcp auth")
    reason = ""
    try:
        body = json.loads(error.read().decode())
        detail = (body or {}).get("error") or {}
        reason = f"{detail.get('status', '')} {detail.get('message', '')}".lower()
    except Exception:
        pass
    if "scope" in reason or "insufficient" in reason:
        return HealthAuthError(
            "Google refused the request for a scope this grant does not carry. "
            "Re-run: google-health-mcp auth"
        )
    return HealthAuthError(
        "Google refused the request. Either the OAuth app has not been published "
        "or the account is not an approved tester. Run: google-health-mcp auth"
    )


def _operation(path: str, default_method: str = "list") -> str:
    """What a request was for, fit for a message: a data type and method, never a
    resource name, since those carry the account's user id."""
    parts = path.split("/")
    if "dataTypes" in parts and parts.index("dataTypes") + 1 < len(parts):
        data_type = parts[parts.index("dataTypes") + 1]
        method = parts[-1].rsplit(":", 1)[1] if ":" in parts[-1] else default_method
        return f"{data_type} {method}"
    return parts[-1]


def _is_account_not_linked(error: urllib.error.HTTPError) -> bool:
    """Whether a 400 carries Google's ACCOUNT_NOT_LINKED reason. Reads, never quotes."""
    try:
        details = ((json.loads(error.read().decode()) or {}).get("error") or {}).get("details")
    except Exception:
        return False
    return isinstance(details, list) and any(
        isinstance(d, dict) and d.get("reason") == "ACCOUNT_NOT_LINKED" for d in details
    )


def _google_request(
    path: str,
    params: dict,
    body: dict | None = None,
    *,
    retry_server_errors: bool = True,
    is_write: bool = False,
    default_method: str | None = None,
) -> dict:
    """Send one authenticated request against the Google Health API.

    Reads retry on 500, 502 and 503 after each of `SERVER_ERROR_WAITS`. Writes
    pass `retry_server_errors=False` and `is_write=True`: create has no client
    idempotency key, so repeating a failed write risks duplicate entries, and a
    400 becomes `RejectedEntry` without quoting the response body.
    """
    if config.OFFLINE_MODE:
        raise HealthOfflineError(
            "Offline mode is on (GOOGLE_HEALTH_MCP_OFFLINE); live API calls are disabled. "
            "Query the local cache instead, or unset GOOGLE_HEALTH_MCP_OFFLINE."
        )
    try:
        token = refresh_google_token()
    except TokenRefused as e:
        raise HealthAuthError(
            "Could not obtain an access token. Run: google-health-mcp auth"
        ) from e
    except RefreshNetworkError as e:
        raise HealthNetworkError("Network error. Check your connection.") from e

    url = f"{config.GOOGLE_API_BASE}/{path}"
    if params:
        url += f"?{urlencode(params)}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    payload = None
    if body is not None:
        payload = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=payload, headers=headers)
    op = _operation(path, default_method or ("create" if is_write else "list"))
    waits = (*SERVER_ERROR_WAITS, None) if retry_server_errors else (None,)
    # The trailing None is the last attempt, whose server error is reported.
    for wait in waits:
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as e:
            if e.code in (500, 502, 503) and wait is not None:
                logger.info(
                    "Google answered %d for %s; retrying in %gs", e.code, _operation(path), wait
                )
                time.sleep(wait)
                continue
            if e.code == 429:
                raise HealthRateLimitError(_reset_seconds(e)) from e
            if e.code in (401, 403):
                raise _classify_google_api_error(e) from e
            if e.code == 504:
                msg = "Google timed out serving the request."
                if is_write:
                    msg += (
                        " The entry may or may not have been recorded; "
                        "check with live=True before trying again."
                    )
                raise GoogleGatewayTimeout(msg) from e
            if e.code == 400 and _is_account_not_linked(e):
                raise AccountNotLinked(ACCOUNT_NOT_LINKED_MESSAGE) from e
            if e.code == 400 and is_write:
                raise RejectedEntry(
                    f"API error 400 for {op}: Google rejected the entry; check the fields."
                ) from e
            msg = f"API error {e.code} for {op}"
            if is_write and e.code in (500, 502, 503):
                msg += (
                    ". The entry may or may not have been recorded; "
                    "check with live=True before trying again."
                )
            raise HealthAPIError(msg, status_code=e.code) from e
        except (OSError, http.client.HTTPException) as e:
            # A timeout, a refused or reset connection, a failed lookup, or a
            # response cut off mid-read: no answer, so the next request is
            # likely to fare the same.
            msg = "Network error. Check your connection."
            if is_write:
                msg += (
                    " The entry may or may not have been recorded; "
                    "check with live=True before trying again."
                )
            raise HealthNetworkError(msg) from e

    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise HealthAPIError("Google returned an unreadable response.") from e
    if not isinstance(parsed, dict):
        raise HealthAPIError("Google returned an unexpected response shape.")
    return parsed


def google_get(
    path: str,
    params: dict,
    body: dict | None = None,
    *,
    retry_server_errors: bool = True,
) -> dict:
    """One authenticated read request against the Google Health API.

    A body makes it the POST the rollup methods require; without one it is a
    GET with the params in the query string. A request answered with 500, 502
    or 503 is sent again after each of `SERVER_ERROR_WAITS` before the error
    is reported unless `retry_server_errors` is False.

    The token layer's two failure types are mapped to two different errors, the
    body is read and parsed in separate steps so an unreadable one is reported
    rather than escaping, and no response content reaches any message.
    """
    return _google_request(
        path,
        params,
        body,
        retry_server_errors=retry_server_errors,
        is_write=False,
    )


#: Safe short ID for a single data point (no slashes, traversal, or query chars).
_DATA_POINT_ID = re.compile(r"[A-Za-z0-9_-]+")
_DATA_POINT_NAME = re.compile(
    r"users/[^/]+/dataTypes/(?P<data_type>[a-z-]+)/dataPoints/(?P<id>[A-Za-z0-9_-]+)"
)


def google_write(path: str, body: dict) -> dict:
    """One authenticated write POST against the Google Health API.

    Never retries on 5xx: Google Health create endpoints have no client-supplied
    idempotency key, so retrying would create duplicate entries. Unwraps the
    Google `Operation` envelope and rejects failed or incomplete operations
    without quoting any response content.
    """
    op = _operation(path, "create")
    envelope = _google_request(path, {}, body, retry_server_errors=False, is_write=True)
    if "error" in envelope:
        raise HealthAPIError(f"Operation failed for {op}")
    if envelope.get("done") is False:
        raise HealthAPIError(
            f"Operation did not complete immediately for {op}. "
            "Check with live=True before trying again."
        )
    response = envelope.get("response")
    if response is None:
        return {}
    if not isinstance(response, dict):
        raise HealthAPIError("Google returned an unexpected response shape.")
    return response


def _strip_data_point_id(name, expected_type: str) -> str | None:
    """Extract the short data point ID from a resource name, stripping any user ID."""
    if not isinstance(name, str):
        return None
    match = _DATA_POINT_NAME.fullmatch(name)
    if not match or match.group("data_type") != expected_type:
        return None
    return match.group("id")


def _clean_number(value) -> int | float | None:
    """Round protobuf float32 noise while keeping milligram precision."""
    if not config.is_number(value):
        return None
    rounded = round(float(value), 4)
    return int(rounded) if rounded.is_integer() else rounded


def _extract_nutrient_grams(nutrients, target: str) -> int | float | None:
    """Return one named nutrient's weight in grams from a Google nutrients list."""
    if not isinstance(nutrients, list):
        return None
    for item in nutrients:
        if not isinstance(item, dict) or item.get("nutrient") != target:
            continue
        qty = item.get("quantity")
        if isinstance(qty, dict):
            return _clean_number(qty.get("grams"))
    return None


def _normalize_food_serving(serving) -> dict | None:
    """Normalize a Google `Food.FoodServing` without exposing any `users/...` path."""
    if not isinstance(serving, dict):
        return None
    unit_id = _strip_data_point_id(serving.get("foodMeasurementUnit"), "food-measurement-unit")
    if not unit_id:
        return None
    out: dict = {"unit_id": unit_id}
    unit_name = serving.get("foodMeasurementUnitDisplayName")
    if isinstance(unit_name, str) and unit_name.strip():
        out["unit"] = unit_name.strip()
    amount = _clean_number(serving.get("amount"))
    if amount is not None:
        out["amount"] = amount
    multiplier = _clean_number(serving.get("multiplier"))
    if multiplier is not None:
        out["multiplier"] = multiplier
    return out


def _normalize_food_point(point) -> dict | None:
    """Normalize a Google `food` DataPoint for tool output and unit validation."""
    if not isinstance(point, dict):
        return None
    food_id = _strip_data_point_id(point.get("name"), "food")
    food = point.get("food")
    if not food_id or not isinstance(food, dict):
        return None

    out: dict = {
        "food_id": food_id,
        "name": food.get("displayName"),
        "access_level": (
            "private" if food.get("accessLevel") == "FOOD_ACCESS_LEVEL_PRIVATE" else "public"
        ),
    }
    brand = food.get("brand")
    if isinstance(brand, str) and brand.strip():
        out["brand"] = brand.strip()
    lang = food.get("languageCode")
    if isinstance(lang, str) and lang.strip():
        out["language"] = lang.strip()

    energy = food.get("energyAvg")
    if isinstance(energy, dict):
        kcal = _clean_number(energy.get("kcal"))
        if kcal is not None:
            out["energy_kcal"] = kcal
    protein = _extract_nutrient_grams(food.get("nutrients"), "PROTEIN")
    if protein is not None:
        out["protein_g"] = protein
    carbs = food.get("totalCarbohydrate")
    if isinstance(carbs, dict):
        carbs_g = _clean_number(carbs.get("grams"))
        if carbs_g is not None:
            out["carbs_g"] = carbs_g
    fat = food.get("totalFat")
    if isinstance(fat, dict):
        fat_g = _clean_number(fat.get("grams"))
        if fat_g is not None:
            out["fat_g"] = fat_g

    default_serving = _normalize_food_serving(food.get("defaultServing"))
    if default_serving is not None:
        out["default_serving"] = default_serving

    servings: list[dict] = []
    seen_units: set[str] = set()
    raw_servings = food.get("servings")
    if isinstance(raw_servings, list):
        for raw in raw_servings:
            norm = _normalize_food_serving(raw)
            if norm is None or norm["unit_id"] in seen_units:
                continue
            seen_units.add(norm["unit_id"])
            servings.append(norm)
    if default_serving is not None and default_serving["unit_id"] not in seen_units:
        servings.insert(0, default_serving)
    out["servings"] = servings
    return out


def search_google_foods(query: str, page_size: int = 10) -> list[dict]:
    """Search Google Health's food catalog by display name.

    Uses the `food` data type's AIP-160 `food.display_name = "..."` filter
    under `nutrition.readonly`, returning normalized items with short `food_id`
    and `unit_id` values and never exposing account user IDs.
    """
    escaped = query.replace("\\", "\\\\").replace('"', '\\"')
    body = google_get(
        "users/me/dataTypes/food/dataPoints",
        {"filter": f'food.display_name = "{escaped}"', "pageSize": page_size},
    )
    points = body.get("dataPoints")
    if points is not None and not isinstance(points, list):
        raise HealthAPIError("Google returned an unexpected response shape.")
    return [item for p in (points or []) if (item := _normalize_food_point(p)) is not None]


def get_google_food(food_id: str) -> dict | None:
    """Fetch one Google Health food catalog item by its short ID, or None on 404."""
    if not isinstance(food_id, str) or not _DATA_POINT_ID.fullmatch(food_id):
        raise ValueError("food_id must be a single data point identifier")
    try:
        point = _google_request(
            f"users/me/dataTypes/food/dataPoints/{food_id}",
            {},
            retry_server_errors=True,
            is_write=False,
            default_method="get",
        )
    except HealthAPIError as e:
        if e.status_code == 404:
            return None
        raise
    item = _normalize_food_point(point)
    if item is None:
        raise HealthAPIError("Google returned an unexpected food catalog response shape.")
    return item


def create_google_data_point_response(data_type: str, body: dict) -> tuple[str, dict]:
    """Create one data point of a writable type and return `(entry_id, response)`.

    Validates the response's `name` and strips the `users/{user}/...` prefix
    so the account's user ID never leaves the client layer.
    """
    writable = {t for types in config.GOOGLE_SCOPE_WRITERS.values() for t in types}
    if data_type not in writable:
        raise ValueError(f"{data_type} is not a data type this package writes")
    response = google_write(f"users/me/dataTypes/{data_type}/dataPoints", body)
    name = response.get("name")
    if not isinstance(name, str):
        raise HealthAPIError(f"Google returned no entry identifier for {data_type} create.")
    entry_id = _strip_data_point_id(name, data_type)
    if not entry_id:
        raise HealthAPIError(
            f"Google returned an unexpected entry identifier for {data_type} create."
        )
    return entry_id, response


def create_google_data_point(data_type: str, body: dict) -> str:
    """Create one data point of a writable type and return its short entry ID.

    Strips the `users/{user}/...` prefix so the account's user ID never leaves
    the client layer.
    """
    entry_id, _ = create_google_data_point_response(data_type, body)
    return entry_id


def delete_google_data_point(data_type: str, entry_id: str) -> None:
    """Delete one data point this app created, addressed by its short ID."""
    writable = {t for types in config.GOOGLE_SCOPE_WRITERS.values() for t in types}
    if data_type not in writable:
        raise ValueError(f"{data_type} is not a data type this package writes")
    if not isinstance(entry_id, str) or not _DATA_POINT_ID.fullmatch(entry_id):
        raise ValueError("entry_id must be a single data point identifier")
    google_write(
        f"users/me/dataTypes/{data_type}/dataPoints:batchDelete",
        {"names": [f"users/me/dataTypes/{data_type}/dataPoints/{entry_id}"]},
    )


class GoogleGatewayTimeout(HealthAPIError):
    """A 504, which Google's own guidance says to retry with a smaller page.

    The paging loop catches it and retries. A caller that is not paging sees
    an API error like any other answered error, rather than an exception
    `run_sync` would report as unexpected.
    """


#: The two read methods that page like a list: `list` is the per-source
#: stream, `reconcile` Google's merge of the sources.
_VIEWS = {"list": "dataPoints", "reconcile": "dataPoints:reconcile"}


def list_google_data_points(
    data_type: str, start: date, end: date, view: str = "list"
) -> list[dict]:
    """Every data point of one type in [start, end), following pages to exhaustion.

    An empty page carrying a `nextPageToken` is not an empty window: Google
    can answer a first page with no points and hold them on the pages behind
    it. Only an absent or empty token ends the walk.

    Resuming *across runs* re-issues a narrowed request rather than storing a
    token: one may only be replayed with every other field unchanged, and it
    carries no documented lifetime. Within a single walk a token is replayed,
    which is why a 504 restarts rather than shrinking the page under one.

    `view` is "list", each source's own points, or "reconcile", Google's merge
    of the sources.
    """
    spec = GOOGLE_TYPES.get(data_type)
    if spec is None:
        raise ValueError(f"{data_type} is not a data type this package reads")
    if not spec.listable:
        raise ValueError(f"{data_type} cannot be listed; read it with daily_roll_up")
    if view not in _VIEWS:
        raise ValueError(f"{view} is not a way to list data points")
    if start >= end:
        # Measured: an empty closed-open window is refused with "Invalid data
        # point filter: INVALID_TIME_RANGE", not answered with no points. An
        # incremental sync produces exactly that whenever it is already up to
        # date, so asking would turn a no-op into an error row every run.
        return []

    method = _VIEWS[view]
    points: list[dict] = []
    page_size = spec.page_size
    token = None
    deadline = time.monotonic() + GOOGLE_WALK_DEADLINE
    for _ in range(GOOGLE_MAX_PAGES):
        params = {
            "filter": _google_filter(spec, start, end),
            "pageSize": page_size,
        }
        if token:
            params["pageToken"] = token
        if time.monotonic() > deadline:
            raise HealthAPIError(f"gave up walking {data_type} after {GOOGLE_WALK_DEADLINE}s")
        try:
            body = google_get(f"users/me/dataTypes/{spec.path}/{method}", params)
        except GoogleGatewayTimeout:
            if page_size <= 1:
                raise HealthAPIError("Google timed out even on a single-item page") from None
            # Halving rather than repeating: Google's guidance is explicitly
            # against re-sending the same large payload straight away. The walk
            # restarts, because a token may only be replayed with every other
            # field unchanged - so the smaller page and the old token cannot be
            # sent together.
            page_size //= 2
            token = None
            points = []
            continue
        page = body.get("dataPoints")
        if page is not None and not isinstance(page, list):
            raise HealthAPIError("Google returned an unexpected response shape.")
        points.extend(page or [])
        token = body.get("nextPageToken")
        if not token:
            return points
    raise HealthAPIError(f"too many pages for {data_type}")


#: Types with no daily rollup at all. Measured: each answers dailyRollUp with
#: "DailyRollup is not supported for data type X".
#:
#: These are facts about Google, not about this code, so no test can tell you
#: whether a name belongs here - only a live call can. Adding one costs a
#: refused request; taking one out grants a capability the API may not have,
#: so remove a name only after a real dailyRollUp for that type succeeds.
_NO_DAILY_ROLLUP = frozenset(
    {
        "basal-energy-burned",
        "activity-level",
        "heart-rate-variability",
        "oxygen-saturation",
        "respiratory-rate-sleep-summary",
        "vo2-max",
        "daily-vo2-max",
        "daily-resting-heart-rate",
        "daily-heart-rate-zones",
        "daily-heart-rate-variability",
        "daily-oxygen-saturation",
        "daily-respiratory-rate",
        "daily-sleep-temperature-derivations",
        "exercise",
        "sleep",
        "electrocardiogram",
        "irregular-rhythm-notification",
    }
)


def _civil(day: date) -> dict:
    return {"date": {"year": day.year, "month": day.month, "day": day.day}}


def daily_roll_up(data_type: str, start: date, end: date) -> list[dict]:
    """One point per day for a type, over [start, end), in cap-sized chunks.

    The read path for the three types that refuse `list`, and the cheaper one
    for any daily aggregate. Chunking is done here so a caller never has to
    know that the cap is 14 days for the calorie family and 90 for the rest.

    Days the response omits are omitted from the result: whether a missing day
    is off-wrist or a genuine zero is not something this layer can tell, and
    filling it in either direction would invent data.
    """
    spec = GOOGLE_TYPES.get(data_type)
    if spec is None:
        raise ValueError(f"{data_type} is not a data type this package reads")
    if data_type in _NO_DAILY_ROLLUP:
        raise ValueError(f"{data_type} has no daily rollup; read it with list_google_data_points")

    points: list[dict] = []
    window_start = start
    while window_start < end:
        window_end = min(window_start + timedelta(days=spec.rollup_cap_days), end)
        # No pageSize: measured, dailyRollUp answers total-calories with 400
        # when it is present, and a capped window carries no page token.
        try:
            body = google_get(
                f"users/me/dataTypes/{spec.path}/dataPoints:dailyRollUp",
                {},
                {
                    "range": {"start": _civil(window_start), "end": _civil(window_end)},
                    "windowSizeDays": 1,
                },
            )
        except GoogleGatewayTimeout as e:
            # Reported rather than retried smaller, and not for the reason the
            # list path halves a page. A page size is a transport parameter and
            # shrinking it returns the same data; the only shrinkable dimension
            # here is the window, and moving that changes which days land in
            # which request - a semantic change wearing a retry's clothes.
            raise HealthAPIError(f"Google timed out rolling up {data_type}") from e
        if body.get("nextPageToken"):
            raise HealthAPIError(f"{data_type} rollup returned a page token, which it never has")
        page = body.get("rollupDataPoints")
        if page is not None and not isinstance(page, list):
            raise HealthAPIError("Google returned an unexpected response shape.")
        points.extend(page or [])
        window_start = window_end
    return points


def get_profile() -> dict:
    """The account's profile: age, membership start, stride lengths."""
    return google_get("users/me/profile", {})


def get_settings() -> dict:
    """The account's settings: units, time zone, locale."""
    return google_get("users/me/settings", {})


def get_irn_profile() -> dict:
    """Enrolment in irregular-rhythm notifications."""
    return google_get("users/me/irnProfile", {})


_EXERCISE_NAME = re.compile(r"users/[A-Za-z0-9_-]+/dataTypes/exercise/dataPoints/[A-Za-z0-9_-]+")


def export_exercise_tcx(name: str) -> str:
    """One exercise's TCX export, as the text Google sends.

    Read through the JSON form (`tcxData`) rather than `alt=media`, so it goes
    through the same client and error handling as every other request; the two
    carry the same bytes. Google requires the location scope as well as the
    activity one for this call.

    The name comes from a response and becomes a request path with the token
    attached, so anything but an exercise's own resource name is refused.
    """
    if not isinstance(name, str) or not _EXERCISE_NAME.fullmatch(name):
        raise HealthAPIError("An exercise export was asked for something that is not an exercise.")
    body = google_get(f"{quote(name, safe='/')}:exportExerciseTcx", {})
    tcx = body.get("tcxData")
    if not isinstance(tcx, str):
        raise HealthAPIError("Google returned an exercise export with no TCX text.")
    return tcx


def list_paired_devices() -> list[dict]:
    """Every device paired with the account, following the page token.

    Paged like every other list here, and for the same reason: a response
    carrying a token is not the whole answer however short it looks, and a
    second watch missing from the list is not something a reader would query
    twice to check.
    """
    devices: list[dict] = []
    token = None
    for _ in range(GOOGLE_MAX_PAGES):
        params = {"pageToken": token} if token else {}
        body = google_get("users/me/pairedDevices", params)
        page = body.get("pairedDevices")
        if page is not None and not isinstance(page, list):
            raise HealthAPIError("Google returned an unexpected response shape.")
        devices.extend(page or [])
        token = body.get("nextPageToken")
        if not token:
            return devices
    raise HealthAPIError("Google returned more pages of devices than expected.")
