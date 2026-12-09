"""Tests for configuration module."""

import ast
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from google_health_mcp import api, config
from google_health_mcp.tools import google_sync
from tests.conftest import FETCHERS

_SCOPE_READERS = config.GOOGLE_SCOPE_READERS
#: Readers that are calls outside the data-point collection, so GOOGLE_TYPES
#: has no entry to name.
_NOT_A_DATA_TYPE = {
    "list_paired_devices",
    "get_settings",
    "get_profile",
    "get_irn_profile",
    "export_exercise_tcx",
}


def _readers_in(tree) -> set[str]:
    """Every data type a fetch under `tree` is given, plus the other calls."""
    fetched = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # Both spellings, or importing a function instead of reaching it
        # through its module fails a test about scopes.
        called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if called in _NOT_A_DATA_TYPE:
            fetched.add(called)
        first = node.args[0] if node.args else None
        if called in FETCHERS and isinstance(first, ast.Constant):
            fetched.add(first.value)
    return fetched


def _types_the_package_fetches() -> set[str]:
    """Every data type a fetch in the tools package is given, plus the device call.

    Read off the calls rather than off the source's string constants, because
    `GOOGLE_TYPES` catalogues a dozen types nothing fetches - so a scope could
    otherwise be justified by cataloguing a type for it, and `api.py`, which
    holds that catalogue, is not scanned.
    """
    fetched = set()
    for source in sorted(Path(google_sync.__file__).parent.glob("*.py")):
        fetched |= _readers_in(ast.parse(source.read_text()))
    return fetched


def _scope_of(reader: str) -> str:
    return next(scope for scope, readers in _SCOPE_READERS.items() if reader in readers)


class TestConfigDefaults:
    """Test default configuration values."""

    def test_default_paths_exist(self):
        from google_health_mcp.config import CONFIG_DIR, DB_PATH

        # Defaults use XDG-compatible locations under the user home directory
        assert isinstance(CONFIG_DIR, Path)
        assert isinstance(DB_PATH, Path)
        assert CONFIG_DIR.name == "google-health-mcp"
        assert str(CONFIG_DIR).startswith(str(Path.home()))
        assert DB_PATH.name == "google_health.db"
        assert str(DB_PATH).startswith(str(Path.home()))

    def test_api_constants(self):
        from google_health_mcp.config import (
            GOOGLE_API_BASE,
            GOOGLE_AUTH_URL,
            GOOGLE_CALLBACK_PORT,
            GOOGLE_REDIRECT_URI,
            GOOGLE_TOKEN_URL,
        )

        assert GOOGLE_API_BASE == "https://health.googleapis.com/v4"
        assert "oauth2" in GOOGLE_AUTH_URL
        assert "token" in GOOGLE_TOKEN_URL
        assert f"localhost:{GOOGLE_CALLBACK_PORT}" in GOOGLE_REDIRECT_URI

    def test_every_scope_is_readonly(self):
        """A write scope here would be asked for on every consent screen.

        The package only ever reads, so a scope granting more than that is a
        permission the user cannot tell they gave.
        """
        from google_health_mcp.config import GOOGLE_SCOPES

        scopes = GOOGLE_SCOPES.split()
        assert scopes
        for scope in scopes:
            assert scope.endswith(".readonly"), f"not a read-only scope: {scope}"

    def test_no_scope_is_asked_for_that_nothing_reads(self):
        """A scope with no reader is a permission the user grants for nothing.

        Nothing behavioural can see one: a granted scope changes only the
        consent screen, and prose beside the list did not hold it. So each
        scope names what is fetched under it, and those are checked against
        the calls the sync actually makes.

        The other direction matters as much and is checked by the same
        equality: a scope dropped while something still fetches its types
        fails at the request as a 403, which reads like a publishing problem
        rather than a missing permission. Asking only that each scope has
        *some* reader let a scope and its entry here be deleted together.
        """
        from google_health_mcp.config import GOOGLE_SCOPES

        granted = {scope.rsplit(".", 2)[-2] for scope in GOOGLE_SCOPES.split()}
        assert granted == set(_SCOPE_READERS), "a granted scope with no reader named"

        claimed = [reader for readers in _SCOPE_READERS.values() for reader in readers]
        # Or a scope invented for no reason is justified by naming types
        # another scope already covers, which costs one line and no reader.
        assert len(claimed) == len(set(claimed)), "a type is claimed by two scopes"

        unknown = [r for r in claimed if r not in api.GOOGLE_TYPES and r not in _NOT_A_DATA_TYPE]
        assert not unknown, f"named types that do not exist: {unknown}"

        assert _types_the_package_fetches() == set(claimed), (
            "the types this package fetches and the types its scopes authorise have parted"
        )


class TestEachHandlerIsGatedOnTheScopesItReads:
    """A sync skips a type the grant cannot read, by what `HANDLER_SCOPES` says.

    Nothing behavioural sees the map drift from the calls: a scope missing
    from a handler's entry turns a skip back into a 403 on every upgraded
    install, and a spare one skips a type the grant could have read. So each
    entry is held equal to the scopes of the readers its handler calls.
    """

    def _functions(self):
        tree = ast.parse(Path(google_sync.__file__).read_text())
        return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}, tree

    def test_every_handler_has_an_entry(self):
        assert set(google_sync.HANDLER_SCOPES) == set(google_sync.GOOGLE_SYNC_HANDLERS)

    def test_each_entry_is_the_scopes_its_handler_reads(self):
        functions, _ = self._functions()
        for dtype, handler in google_sync.GOOGLE_SYNC_HANDLERS.items():
            if dtype == "account":
                continue
            readers = _readers_in(functions[handler.__name__])
            assert readers, f"{dtype}: no reader found in {handler.__name__}"
            assert set(google_sync.HANDLER_SCOPES[dtype]) == {_scope_of(r) for r in readers}, dtype

    def test_the_account_records_are_gated_one_by_one(self):
        """The account's records sit under three scopes, one of them new, so
        the handler gates each record rather than the type."""
        assert google_sync.HANDLER_SCOPES["account"] == ()
        _, tree = self._functions()
        (table,) = [
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(getattr(t, "id", None) == "_ACCOUNT_RECORDS" for t in n.targets)
        ]
        functions, _ = self._functions()
        assert _readers_in(functions["sync_account"]) == set(), "a fetch outside the table"
        for record in table.elts:
            _resource, scope, fetch = record.elts
            (reader,) = _readers_in(fetch)
            assert scope.value == _scope_of(reader), reader


class TestMissingScopes:
    """Which requested permissions a grant lacks, from what Google reported."""

    def _full(self, *names):
        return " ".join(f"{config.GOOGLE_SCOPE_PREFIX}{n}.readonly" for n in names)

    def test_a_full_grant_lacks_nothing(self):
        assert config.missing_scopes(self._full(*config.GOOGLE_SCOPE_READERS)) == []

    def test_each_requested_scope_absent_is_named(self):
        requested = list(config.GOOGLE_SCOPE_READERS)
        granted = self._full(*requested[1:-1])
        assert config.missing_scopes(granted) == [requested[0], requested[-1]]

    def test_extra_granted_scopes_are_ignored(self):
        granted = self._full(*config.GOOGLE_SCOPE_READERS) + " openid"
        assert config.missing_scopes(granted) == []

    def test_a_write_scope_does_not_stand_in_for_the_read_one(self):
        """The package asks for `.readonly` only, so only that counts as held."""
        names = list(config.GOOGLE_SCOPE_READERS)
        granted = self._full(*names[1:]) + f" {config.GOOGLE_SCOPE_PREFIX}{names[0]}.writeonly"
        assert config.missing_scopes(granted) == [names[0]]

    @pytest.mark.parametrize(
        "granted", [None, 7, ["x"], "", "   "], ids=["none", "int", "list", "empty", "blank"]
    )
    def test_nothing_recorded_is_unknown_rather_than_everything_missing(self, granted):
        assert config.missing_scopes(granted) is None

    def test_a_grant_of_something_else_lacks_everything(self):
        assert config.missing_scopes("openid") == list(config.GOOGLE_SCOPE_READERS)


class TestConfigOverrides:
    """Test environment variable overrides."""

    def test_config_dir_override(self, tmp_path):
        with patch.dict(os.environ, {"GOOGLE_HEALTH_MCP_CONFIG_DIR": str(tmp_path)}):
            # Re-import to pick up env var
            import importlib

            import google_health_mcp.config

            importlib.reload(google_health_mcp.config)
            assert google_health_mcp.config.CONFIG_DIR == tmp_path
            # Restore
            importlib.reload(google_health_mcp.config)

    def test_db_path_override(self, tmp_path):
        db_path = tmp_path / "custom.db"
        with patch.dict(os.environ, {"GOOGLE_HEALTH_MCP_DB_PATH": str(db_path)}):
            import importlib

            import google_health_mcp.config

            importlib.reload(google_health_mcp.config)
            assert google_health_mcp.config.DB_PATH == db_path
            importlib.reload(google_health_mcp.config)


class TestOfflineMode:
    """Test GOOGLE_HEALTH_MCP_OFFLINE parsing."""

    def test_offline_default_false(self):
        import importlib

        import google_health_mcp.config

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GOOGLE_HEALTH_MCP_OFFLINE", None)
            importlib.reload(google_health_mcp.config)
            assert google_health_mcp.config.OFFLINE_MODE is False
        importlib.reload(google_health_mcp.config)

    def test_offline_truthy_values(self):
        import importlib

        import google_health_mcp.config

        for val in ("1", "true", "True", "YES", "on"):
            with patch.dict(os.environ, {"GOOGLE_HEALTH_MCP_OFFLINE": val}):
                importlib.reload(google_health_mcp.config)
                assert google_health_mcp.config.OFFLINE_MODE is True, val
        importlib.reload(google_health_mcp.config)

    def test_offline_falsy_values(self):
        import importlib

        import google_health_mcp.config

        for val in ("0", "false", "no", "off", "", "  "):
            with patch.dict(os.environ, {"GOOGLE_HEALTH_MCP_OFFLINE": val}):
                importlib.reload(google_health_mcp.config)
                assert google_health_mcp.config.OFFLINE_MODE is False, val
        importlib.reload(google_health_mcp.config)


class TestWriteMode:
    """Test GOOGLE_HEALTH_MCP_WRITE parsing and opt-in write scopes."""

    def test_write_default_false_and_scopes_readonly(self):
        import importlib

        import google_health_mcp.config

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GOOGLE_HEALTH_MCP_WRITE", None)
            importlib.reload(google_health_mcp.config)
            assert google_health_mcp.config.WRITE_ENABLED is False
            scopes = google_health_mcp.config.GOOGLE_SCOPES.split()
            assert all(s.endswith(".readonly") for s in scopes)
        importlib.reload(google_health_mcp.config)

    def test_write_truthy_values_add_exact_writeonly_scopes(self):
        import importlib

        import google_health_mcp.config

        expected_write = {
            f"{config.GOOGLE_SCOPE_PREFIX}{name}.writeonly" for name in config.GOOGLE_SCOPE_WRITERS
        }
        for val in ("1", "true", "True", "YES", "on"):
            with patch.dict(os.environ, {"GOOGLE_HEALTH_MCP_WRITE": val}):
                importlib.reload(google_health_mcp.config)
                assert google_health_mcp.config.WRITE_ENABLED is True, val
                scopes = set(google_health_mcp.config.GOOGLE_SCOPES.split())
                write_scopes = {s for s in scopes if s.endswith(".writeonly")}
                assert write_scopes == expected_write
        importlib.reload(google_health_mcp.config)

    def test_write_falsy_values(self):
        import importlib

        import google_health_mcp.config

        for val in ("0", "false", "no", "off", "", "  "):
            with patch.dict(os.environ, {"GOOGLE_HEALTH_MCP_WRITE": val}):
                importlib.reload(google_health_mcp.config)
                assert google_health_mcp.config.WRITE_ENABLED is False, val
        importlib.reload(google_health_mcp.config)

    def test_no_write_scope_is_asked_for_that_nothing_writes(self):
        """Every opt-in write scope must correspond to an actual write call."""
        claimed = [t for types in config.GOOGLE_SCOPE_WRITERS.values() for t in types]
        assert len(claimed) == len(set(claimed)), "a writable type is claimed by two scopes"
        unknown = [t for t in claimed if t not in api.GOOGLE_TYPES]
        assert not unknown, f"named writable types that do not exist: {unknown}"

        written = set()
        for source in sorted(Path(google_sync.__file__).parent.glob("*.py")):
            for node in ast.walk(ast.parse(source.read_text())):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                if called in {
                    "create_google_data_point",
                    "create_google_data_point_response",
                } and isinstance(node.args[0], ast.Constant):
                    written.add(node.args[0].value)
        assert written == set(claimed), (
            "the types this package writes and GOOGLE_SCOPE_WRITERS have parted"
        )


class TestMissingWriteScopes:
    """Write scopes are tracked separately so missing writes never break read sync."""

    def _read_only_grant(self):
        return " ".join(
            f"{config.GOOGLE_SCOPE_PREFIX}{n}.readonly" for n in config.GOOGLE_SCOPE_READERS
        )

    def _write_grant(self, *names):
        return " ".join(f"{config.GOOGLE_SCOPE_PREFIX}{n}.writeonly" for n in names)

    def test_full_write_grant_lacks_nothing(self):
        granted = self._read_only_grant() + " " + self._write_grant(*config.GOOGLE_SCOPE_WRITERS)
        assert config.missing_write_scopes(granted) == []

    def test_readonly_scopes_do_not_satisfy_write_scopes(self):
        assert config.missing_write_scopes(self._read_only_grant()) == list(
            config.GOOGLE_SCOPE_WRITERS
        )

    def test_missing_write_scopes_never_marks_read_scopes_missing(self):
        """A grant with all read scopes and no write scopes keeps read sync working."""
        assert config.missing_scopes(self._read_only_grant()) == []

    @pytest.mark.parametrize(
        "granted", [None, 7, ["x"], "", "   "], ids=["none", "int", "list", "empty", "blank"]
    )
    def test_nothing_recorded_is_unknown(self, granted):
        assert config.missing_write_scopes(granted) is None
