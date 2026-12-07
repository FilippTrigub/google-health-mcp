"""Tests for opt-in write tools, write API path, scopes, and doctor checks.

All fixtures use fictional data and fixed past dates (2026-03-10 / 2026-03-15).
"""

import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import get_args
from unittest.mock import MagicMock

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from google_health_mcp import api, auth, config, doctor, helpers
from google_health_mcp.errors import (
    InvalidDateError,
    InvalidEntryError,
    RejectedEntry,
    WriteNotGranted,
)
from google_health_mcp.tools import log_tools, sync_tools

_READ_SCOPES = " ".join(
    f"{config.GOOGLE_SCOPE_PREFIX}{n}.readonly" for n in config.GOOGLE_SCOPE_READERS
)
_WRITE_SCOPES = " ".join(
    f"{config.GOOGLE_SCOPE_PREFIX}{n}.writeonly" for n in config.GOOGLE_SCOPE_WRITERS
)
_ALL_SCOPES = f"{_READ_SCOPES} {_WRITE_SCOPES}"


def _write_creds(scope: str | None = _ALL_SCOPES):
    """Write fictional client and token files to the isolated test credential directory."""
    config.GOOGLE_CLIENT_PATH.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "fake-client-id.apps.googleusercontent.com",
                    "client_secret": "fake-client-secret",
                }
            }
        )
    )
    tokens = {
        "access_token": "fake-access-token",
        "refresh_token": "fake-refresh-token",
        "expires_at": 9999999999.0,
    }
    if scope is not None:
        tokens["scope"] = scope
    config.GOOGLE_TOKENS_PATH.write_text(json.dumps(tokens))


def _fake_http_response(payload: dict):
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = None
    return resp


def _fake_http_error(code: int, body: dict | str = "") -> urllib.error.HTTPError:
    raw = json.dumps(body).encode() if isinstance(body, dict) else body.encode()
    return urllib.error.HTTPError(
        "https://health.googleapis.com/v4/users/me/dataTypes/nutrition-log/dataPoints",
        code,
        "Error",
        {},
        io.BytesIO(raw),
    )


class TestGoogleWriteClient:
    """Write requests never retry 5xx, unwrap Operations, and obey leak rules."""

    @pytest.mark.parametrize("code", [500, 502, 503])
    def test_a_write_is_never_retried_on_server_error(self, monkeypatch, code):
        _write_creds()
        calls = []
        sleeps = []

        def fake_urlopen(req, timeout=30):
            calls.append(req.full_url)
            raise _fake_http_error(code, {"error": {"message": "secret-food-name 999kcal"}})

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        monkeypatch.setattr(api.time, "sleep", lambda s: sleeps.append(s))

        with pytest.raises(api.HealthAPIError) as exc_info:
            api.create_google_data_point("nutrition-log", {"nutritionLog": {}})

        assert len(calls) == 1
        assert sleeps == []
        msg = str(exc_info.value)
        assert str(code) in msg
        assert "nutrition-log create" in msg
        assert "may or may not have been recorded" in msg
        assert "live=True" in msg
        assert "secret-food-name" not in msg
        assert "999kcal" not in msg

    def test_a_400_on_write_raises_rejected_entry_with_no_body_leak(self, monkeypatch):
        _write_creds()
        sentinel = "CANARY_FOOD_SECRET_12345"

        def fake_urlopen(req, timeout=30):
            raise _fake_http_error(
                400, {"error": {"status": "INVALID_ARGUMENT", "message": f"bad field {sentinel}"}}
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        with pytest.raises(RejectedEntry) as exc_info:
            api.create_google_data_point("nutrition-log", {"nutritionLog": {}})

        msg = str(exc_info.value)
        assert "400" in msg
        assert "nutrition-log create" in msg
        assert sentinel not in msg
        assert "INVALID_ARGUMENT" not in msg

    def test_a_400_account_not_linked_stays_account_not_linked(self, monkeypatch):
        _write_creds()

        def fake_urlopen(req, timeout=30):
            raise _fake_http_error(
                400,
                {
                    "error": {
                        "status": "FAILED_PRECONDITION",
                        "details": [{"reason": "ACCOUNT_NOT_LINKED"}],
                    }
                },
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        with pytest.raises(api.AccountNotLinked):
            api.create_google_data_point("nutrition-log", {"nutritionLog": {}})

    def test_a_network_error_on_write_warns_about_uncertain_state(self, monkeypatch):
        _write_creds()

        def fake_urlopen(req, timeout=30):
            raise OSError("connection reset at /secret/local/path")

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        with pytest.raises(api.HealthNetworkError) as exc_info:
            api.create_google_data_point("exercise", {"exercise": {}})

        msg = str(exc_info.value)
        assert "may or may not have been recorded" in msg
        assert "/secret/local/path" not in msg

    def test_create_unwraps_operation_and_strips_user_id(self, monkeypatch):
        _write_creds()
        secret_user_id = "888777666555"

        point_type = "type.googleapis.com/google.devicesandservices.health.v4.DataPoint"
        point_name = f"users/{secret_user_id}/dataTypes/nutrition-log/dataPoints/entry-42"

        def fake_urlopen(req, timeout=30):
            return _fake_http_response(
                {
                    "done": True,
                    "response": {
                        "@type": point_type,
                        "name": point_name,
                    },
                }
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        entry_id = api.create_google_data_point("nutrition-log", {"nutritionLog": {}})
        assert entry_id == "entry-42"
        assert secret_user_id not in entry_id

    def test_operation_error_does_not_leak_payload(self, monkeypatch):
        _write_creds()

        def fake_urlopen(req, timeout=30):
            return _fake_http_response({"done": True, "error": {"message": "SECRET_INTERNAL_TEXT"}})

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        with pytest.raises(api.HealthAPIError) as exc_info:
            api.create_google_data_point("exercise", {"exercise": {}})

        assert "exercise create" in str(exc_info.value)
        assert "SECRET_INTERNAL_TEXT" not in str(exc_info.value)

    def test_incomplete_operation_is_reported(self, monkeypatch):
        _write_creds()

        def fake_urlopen(req, timeout=30):
            return _fake_http_response({"done": False})

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        with pytest.raises(api.HealthAPIError, match="did not complete"):
            api.create_google_data_point("exercise", {"exercise": {}})

    def test_batch_delete_rebuilds_me_path_and_accepts_empty_response(self, monkeypatch):
        _write_creds()
        captured = {}

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode())
            return _fake_http_response({"done": True})

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        api.delete_google_data_point("exercise", "ex-99")
        assert captured["url"].endswith("/users/me/dataTypes/exercise/dataPoints:batchDelete")
        assert captured["body"] == {"names": ["users/me/dataTypes/exercise/dataPoints/ex-99"]}

    def test_offline_mode_refuses_write_before_any_request(self, monkeypatch):
        monkeypatch.setattr(config, "OFFLINE_MODE", True)
        with pytest.raises(api.HealthOfflineError):
            api.create_google_data_point("nutrition-log", {"nutritionLog": {}})


class TestLogFoodTool:
    """Behaviour and payload shape for `health_log_food`."""

    async def test_builds_nutrition_log_body_and_strips_user_id(self, monkeypatch):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        captured = {}
        secret_uid = "91234567890"

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode())
            return _fake_http_response(
                {
                    "done": True,
                    "response": {
                        "name": f"users/{secret_uid}/dataTypes/nutrition-log/dataPoints/food-101"
                    },
                }
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        raw = await log_tools.health_log_food(
            name="Oatmeal",
            kcal=320,
            protein_g=12.5,
            carbs_g=54,
            fat_g=6,
            meal_type="BREAKFAST",
            time="2026-03-10 08:15",
        )
        reply = json.loads(raw)

        assert captured["url"].endswith("/users/me/dataTypes/nutrition-log/dataPoints")
        assert captured["body"]["dataSource"] == {"recordingMethod": "MANUAL"}
        nl = captured["body"]["nutritionLog"]
        assert nl["foodDisplayName"] == "Oatmeal"
        assert nl["energy"] == {"kcal": 320}
        assert nl["mealType"] == "BREAKFAST"
        assert nl["totalCarbohydrate"] == {"grams": 54}
        assert nl["totalFat"] == {"grams": 6}
        assert nl["nutrients"] == [{"nutrient": "PROTEIN", "quantity": {"grams": 12.5}}]
        assert nl["interval"]["startTime"].endswith("Z")
        assert nl["interval"]["endTime"].endswith("Z")
        assert nl["interval"]["startUtcOffset"].endswith("s")
        assert nl["interval"]["endUtcOffset"].endswith("s")

        assert reply["data_type"] == "nutrition-log"
        assert reply["entry_id"] == "food-101"
        assert reply["date"] == "2026-03-10"
        assert "live=True" in reply["note"]
        assert secret_uid not in raw

    async def test_defaults_time_to_now_and_omits_optional_macros(self, monkeypatch):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        fixed_now = datetime(2026, 3, 15, 13, 30, tzinfo=timezone(timedelta(hours=1)))
        monkeypatch.setattr(log_tools, "_now_local", lambda: fixed_now)
        captured = {}

        def fake_urlopen(req, timeout=30):
            captured["body"] = json.loads(req.data.decode())
            return _fake_http_response(
                {
                    "done": True,
                    "response": {"name": "users/1/dataTypes/nutrition-log/dataPoints/f-1"},
                }
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        raw = await log_tools.health_log_food(name="Apple", kcal=95)
        reply = json.loads(raw)
        nl = captured["body"]["nutritionLog"]

        assert nl["interval"]["startTime"] == "2026-03-15T12:30:00Z"
        assert nl["interval"]["startUtcOffset"] == "3600s"
        assert nl["interval"]["endTime"] == "2026-03-15T12:30:01Z"
        assert "mealType" not in nl
        assert "totalCarbohydrate" not in nl
        assert "totalFat" not in nl
        assert "nutrients" not in nl
        assert reply["date"] == "2026-03-15"

    @pytest.mark.parametrize(
        "kwargs,exc",
        [
            ({"name": "   ", "kcal": 100}, InvalidEntryError),
            ({"name": "Apple", "kcal": -1}, InvalidEntryError),
            ({"name": "Apple", "kcal": True}, InvalidEntryError),
            ({"name": "Apple", "kcal": float("nan")}, InvalidEntryError),
            ({"name": "Apple", "kcal": 100, "protein_g": -2}, InvalidEntryError),
            ({"name": "Apple", "kcal": 100, "meal_type": "BRUNCH"}, InvalidEntryError),
            ({"name": "Apple", "kcal": 100, "time": "2026-02-30 12:00"}, InvalidDateError),
            ({"name": "Apple", "kcal": 100, "time": "2026-03-10 12:00\n"}, InvalidDateError),
        ],
    )
    async def test_invalid_arguments_refused_before_any_request(self, monkeypatch, kwargs, exc):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        # `_no_network` fails the test if anything tries to hit urllib.
        with pytest.raises(ToolError) as exc_info:
            await log_tools.health_log_food(**kwargs)
        assert isinstance(exc_info.value.__cause__, exc)


class TestLogWorkoutTool:
    """Behaviour and payload shape for `health_log_workout`."""

    async def test_builds_exercise_body_with_millimetres_and_duration(self, monkeypatch):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        captured = {}
        secret_uid = "777666555444"

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode())
            return _fake_http_response(
                {
                    "done": True,
                    "response": {"name": f"users/{secret_uid}/dataTypes/exercise/dataPoints/wrk-7"},
                }
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        raw = await log_tools.health_log_workout(
            exercise_type="running",
            start="2026-03-10 07:00",
            duration_minutes=45,
            kcal=420,
            distance_km=7.5,
            notes="Easy morning loop",
        )
        reply = json.loads(raw)

        assert captured["url"].endswith("/users/me/dataTypes/exercise/dataPoints")
        assert captured["body"]["dataSource"] == {"recordingMethod": "MANUAL"}
        ex = captured["body"]["exercise"]
        assert ex["exerciseType"] == "RUNNING"
        assert ex["activeDuration"] == "2700s"
        assert ex["metricsSummary"] == {"caloriesKcal": 420, "distanceMillimeters": 7500000.0}
        assert ex["notes"] == "Easy morning loop"
        assert ex["interval"]["startUtcOffset"].endswith("s")
        assert ex["interval"]["endUtcOffset"].endswith("s")

        assert reply["data_type"] == "exercise"
        assert reply["entry_id"] == "wrk-7"
        assert reply["date"] == "2026-03-10"
        assert "live=True" in reply["note"]
        assert secret_uid not in raw

    async def test_minimal_workout_sends_empty_metrics_summary(self, monkeypatch):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        captured = {}

        def fake_urlopen(req, timeout=30):
            captured["body"] = json.loads(req.data.decode())
            return _fake_http_response(
                {
                    "done": True,
                    "response": {"name": "users/1/dataTypes/exercise/dataPoints/wrk-8"},
                }
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        await log_tools.health_log_workout(
            exercise_type="YOGA",
            start="2026-03-10 18:00",
            duration_minutes=30,
        )
        ex = captured["body"]["exercise"]
        assert ex["metricsSummary"] == {}
        assert "notes" not in ex

    @pytest.mark.parametrize(
        "kwargs,exc",
        [
            (
                {"exercise_type": "", "start": "2026-03-10 08:00", "duration_minutes": 30},
                InvalidEntryError,
            ),
            (
                {
                    "exercise_type": "EXERCISE_TYPE_UNSPECIFIED",
                    "start": "2026-03-10 08:00",
                    "duration_minutes": 30,
                },
                InvalidEntryError,
            ),
            (
                {"exercise_type": "bad type!", "start": "2026-03-10 08:00", "duration_minutes": 30},
                InvalidEntryError,
            ),
            (
                {"exercise_type": "RUNNING", "start": "2026-03-10 08:00", "duration_minutes": 0},
                InvalidEntryError,
            ),
            (
                {"exercise_type": "RUNNING", "start": "2026-03-10 08:00", "duration_minutes": -10},
                InvalidEntryError,
            ),
            (
                {
                    "exercise_type": "RUNNING",
                    "start": "2026-03-10 08:00",
                    "duration_minutes": 30,
                    "kcal": -5,
                },
                InvalidEntryError,
            ),
            (
                {
                    "exercise_type": "RUNNING",
                    "start": "2026-03-10 08:00",
                    "duration_minutes": 30,
                    "distance_km": -1,
                },
                InvalidEntryError,
            ),
            (
                {"exercise_type": "RUNNING", "start": "2026-03-99 08:00", "duration_minutes": 30},
                InvalidDateError,
            ),
        ],
    )
    async def test_invalid_arguments_refused_before_any_request(self, monkeypatch, kwargs, exc):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        with pytest.raises(ToolError) as exc_info:
            await log_tools.health_log_workout(**kwargs)
        assert isinstance(exc_info.value.__cause__, exc)


class TestDeleteLoggedEntryTool:
    """Behaviour and validation for `health_delete_logged_entry`."""

    @pytest.mark.parametrize("data_type", ["nutrition-log", "exercise"])
    async def test_deletes_entry_by_short_id(self, monkeypatch, data_type):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        captured = {}

        def fake_urlopen(req, timeout=30):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode())
            return _fake_http_response({"done": True})

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        raw = await log_tools.health_delete_logged_entry(data_type=data_type, entry_id="abc-123")
        reply = json.loads(raw)

        assert captured["url"].endswith(f"/users/me/dataTypes/{data_type}/dataPoints:batchDelete")
        assert captured["body"] == {"names": [f"users/me/dataTypes/{data_type}/dataPoints/abc-123"]}
        assert reply["deleted"] is True
        assert reply["data_type"] == data_type
        assert reply["entry_id"] == "abc-123"
        assert "live=True" in reply["note"]

    @pytest.mark.parametrize(
        "data_type,entry_id",
        [
            ("sleep", "abc-123"),
            ("nutrition-log", "users/me/dataTypes/nutrition-log/dataPoints/abc-123"),
            ("exercise", "../other/abc"),
            ("exercise", ""),
            ("exercise", "id with spaces"),
        ],
    )
    async def test_rejects_bad_type_or_full_path_before_request(
        self, monkeypatch, data_type, entry_id
    ):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        with pytest.raises(ToolError) as exc_info:
            await log_tools.health_delete_logged_entry(data_type=data_type, entry_id=entry_id)
        assert isinstance(exc_info.value.__cause__, InvalidEntryError)


class TestWritePermissionsAndOffline:
    """Permission checks, offline refusals, and isolation from read sync."""

    async def test_refuses_when_write_flag_is_off(self, monkeypatch):
        _write_creds()
        monkeypatch.setattr(config, "WRITE_ENABLED", False)
        with pytest.raises(ToolError, match="GOOGLE_HEALTH_MCP_WRITE=1") as exc_info:
            await log_tools.health_log_food(name="Apple", kcal=95)
        assert isinstance(exc_info.value.__cause__, WriteNotGranted)

    async def test_refuses_when_nutrition_write_scope_is_missing(self, monkeypatch):
        _write_creds(scope=_READ_SCOPES)
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        with pytest.raises(ToolError, match="nutrition.writeonly") as exc_info:
            await log_tools.health_log_food(name="Apple", kcal=95)
        assert isinstance(exc_info.value.__cause__, WriteNotGranted)

    async def test_refuses_when_activity_write_scope_is_missing(self, monkeypatch):
        _write_creds(scope=_READ_SCOPES + f" {config.GOOGLE_SCOPE_PREFIX}nutrition.writeonly")
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        with pytest.raises(ToolError, match="activity_and_fitness.writeonly") as exc_info:
            await log_tools.health_log_workout(
                exercise_type="RUNNING", start="2026-03-10 08:00", duration_minutes=30
            )
        assert isinstance(exc_info.value.__cause__, WriteNotGranted)

    async def test_unknown_token_scope_still_attempts_request(self, monkeypatch):
        """A token without a recorded scope string is treated as unknown, matching read sync."""
        _write_creds(scope=None)
        monkeypatch.setattr(config, "WRITE_ENABLED", True)

        def fake_urlopen(req, timeout=30):
            return _fake_http_response(
                {
                    "done": True,
                    "response": {"name": "users/1/dataTypes/nutrition-log/dataPoints/ok-1"},
                }
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        reply = json.loads(await log_tools.health_log_food(name="Apple", kcal=95))
        assert reply["entry_id"] == "ok-1"

    async def test_offline_mode_answers_cleanly_without_touching_tokens(self, monkeypatch):
        monkeypatch.setattr(config, "OFFLINE_MODE", True)
        monkeypatch.setattr(config, "WRITE_ENABLED", True)

        reply = json.loads(await log_tools.health_log_food(name="Apple", kcal=95))
        assert reply["offline_mode"] is True
        assert "Offline mode" in reply["error"]

    def test_missing_write_scopes_never_causes_read_sync_to_skip(self, monkeypatch):
        """Read sync must still fetch nutrition and exercises when only read scopes are held."""
        _write_creds(scope=_READ_SCOPES)
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        called = []

        monkeypatch.setattr(
            sync_tools,
            "GOOGLE_SYNC_HANDLERS",
            {
                "food_log": lambda conn, s, e: (called.append("food_log"), 0)[1],
                "exercises": lambda conn, s, e: (called.append("exercises"), 0)[1],
            },
        )
        monkeypatch.setattr(helpers, "GOOGLE_CLIENT_PATH", config.GOOGLE_CLIENT_PATH)
        monkeypatch.setattr(helpers, "GOOGLE_TOKENS_PATH", config.GOOGLE_TOKENS_PATH)

        results = sync_tools.run_sync(["food_log", "exercises"], days=1)
        assert results["food_log"]["status"] == "ok"
        assert results["exercises"]["status"] == "ok"
        assert called == ["food_log", "exercises"]


class TestAuthAndDoctorWithWriteMode:
    """Consent URL and `doctor` diagnostics when write mode is off vs on."""

    def test_auth_url_includes_write_scopes_only_when_enabled(self, monkeypatch):
        monkeypatch.setattr(config, "WRITE_ENABLED", False)
        url_off = auth._google_auth_url("challenge", "client-id")
        assert "writeonly" not in url_off

        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        url_on = auth._google_auth_url("challenge", "client-id")
        assert "nutrition.writeonly" in url_on
        assert "activity_and_fitness.writeonly" in url_on

    def test_doctor_emits_no_write_findings_when_off(self):
        assert doctor.check_write_authorisation() == []
        env_findings = doctor.check_environment()
        assert not any(f.name == "write mode" for f in env_findings)

    def test_doctor_warns_on_unrecognised_write_env_var(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_HEALTH_MCP_WRITE", "ture")
        findings = doctor.check_environment()
        assert any(f.name == "write mode" and f.severity == doctor.WARN for f in findings)

    def test_doctor_warns_when_write_and_offline_both_on(self, monkeypatch):
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        monkeypatch.setattr(config, "OFFLINE_MODE", True)
        findings = doctor.check_environment()
        assert any(f.name == "write mode" and f.severity == doctor.WARN for f in findings)
        assert doctor.check_write_authorisation() == []

    def test_doctor_warns_when_write_scopes_missing(self, monkeypatch):
        _write_creds(scope=_READ_SCOPES)
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        (finding,) = doctor.check_write_authorisation()
        assert finding.severity == doctor.WARN
        assert "nutrition" in finding.detail
        assert "activity_and_fitness" in finding.detail
        assert "GOOGLE_HEALTH_MCP_WRITE=1 google-health-mcp auth" in finding.fix

    def test_doctor_ok_when_all_write_scopes_granted(self, monkeypatch):
        _write_creds(scope=_ALL_SCOPES)
        monkeypatch.setattr(config, "WRITE_ENABLED", True)
        (finding,) = doctor.check_write_authorisation()
        assert finding.severity == doctor.OK


class TestWriteToolWireContract:
    """Registered wire schemas and server-side Literal validation in a fresh server."""

    def test_schemas_declare_enums_and_no_output_schema_and_refuse_bad_values(self):
        script = """
import asyncio, json
import google_health_mcp.cli
from google_health_mcp.mcp_instance import mcp

async def main():
    tools = {t.name: t for t in await mcp.list_tools()}
    names = ["health_log_food", "health_log_workout", "health_delete_logged_entry"]
    out = {}
    for name in names:
        t = tools[name]
        out[name] = {
            "output_schema": t.output_schema,
            "properties": t.input_schema.get("properties", {}),
        }
    for key, tool_name, args in (
        ("bad_meal_error", "health_log_food", {"name": "Apple", "kcal": 95, "meal_type": "BRUNCH"}),
        ("bad_del_error", "health_delete_logged_entry", {"data_type": "sleep", "entry_id": "x1"}),
    ):
        try:
            await mcp.call_tool(tool_name, args)
            out[key] = False
        except Exception as e:
            out[key] = True
            out[f"{key}_msg"] = str(e)
    print(json.dumps(out))

asyncio.run(main())
"""
        env = {**os.environ, "GOOGLE_HEALTH_MCP_WRITE": "1"}
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
        assert result.returncode == 0, result.stderr
        data = json.loads(result.stdout)

        for name in ("health_log_food", "health_log_workout", "health_delete_logged_entry"):
            assert data[name]["output_schema"] is None

        meal_prop = data["health_log_food"]["properties"]["meal_type"]
        meal_enums = set(meal_prop.get("enum", []))
        for branch in meal_prop.get("anyOf", []):
            meal_enums.update(branch.get("enum", []))
        assert meal_enums == set(get_args(log_tools.MealType))

        dt_prop = data["health_delete_logged_entry"]["properties"]["data_type"]
        assert set(dt_prop["enum"]) == set(get_args(log_tools.WritableDataType))

        assert data["bad_meal_error"] is True
        assert data["bad_del_error"] is True
