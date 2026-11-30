"""Box 6: the local web UI that replaced the osascript dialogs. In-process server on
127.0.0.1 only, no real browser/launchctl, no network beyond 127.0.0.1. Every test uses a
temp data dir; the API key must never be echoed into a response body or a log."""
import http.client
import io
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "daemon"))
import webui  # noqa: E402
import aigen  # noqa: E402


class FakeSetup:
    def __init__(self):
        self.calls = []

    def __call__(self, payload):
        self.calls.append(payload)
        if len(payload.get("api_key", "")) > 1000:
            raise ValueError("setup API key is invalid")


class WebUITestCase(unittest.TestCase):
    """Starts one real server per test on 127.0.0.1:0 and tears it down after."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = self.tmp.name
        self.apply_setup = FakeSetup()
        self.stop_calls = []
        self.test_calls = []
        self.forget_calls = []
        campaign = {
            "id": "campaign-1", "label": "Yvresse", "current": True, "turn": 8,
            "last_seen": 1_700_000_000, "treasury": 3533, "income": 4432,
            "net_income": -1665, "regions": 6, "armies": 10, "wars": ["Broken Axe"],
            "name": "Yvresse", "faction": "wh2_main_hef_yvresse", "reserve": 1500, "spendable": 2033,
            "orders": [], "needs": [], "needs_more": [], "caps": {"buildings": True, "skills": True},
            "context": ["Turn 8 with 6 regions.", "Buildings enabled; skills enabled."],
            "history": [{"you": "What now? <script>alert(1)</script>",
                         "alfred": "Hold cash."}],
        }
        self.dashboard_data = {
            "provider": "gemini", "model": "gemini-3.5-flash-lite",
            "key_saved": True, "keys_saved": {"gemini": True, "anthropic": False},
            "probe": {"ok": True, "message": "model check passed"},
            "campaigns": [campaign], "selected": campaign, "game_running": True,
        }
        self.reserve_calls = []

        def dashboard(selected=None):
            data = dict(self.dashboard_data)
            if selected:
                data["selected"] = next(
                    (row for row in data["campaigns"] if row["id"] == selected),
                    data.get("selected"))
            return data

        self.server, self.thread, self.port, self.token = webui.start(
            self.data_dir, self.apply_setup, lambda: self.stop_calls.append(True),
            lambda: (True, "Alfred is ready. Start Warhammer III."), dashboard,
            lambda: (self.test_calls.append(True) or (True, "model check passed")),
            lambda provider=None: self.forget_calls.append(provider),
            save_reserve_fn=lambda cid, value: self.reserve_calls.append((cid, value)))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def _conn(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)

    def _post(self, path, body, host=None):
        conn = self._conn()
        data = body.encode()
        if host is None:
            conn.request("POST", path, body=data,
                         headers={"Content-Type": "application/x-www-form-urlencoded"})
        else:
            conn.putrequest("POST", path, skip_host=True)
            conn.putheader("Host", host)
            conn.putheader("Content-Type", "application/x-www-form-urlencoded")
            conn.putheader("Content-Length", str(len(data)))
            conn.endheaders()
            conn.send(data)
        resp = conn.getresponse()
        return resp.status, resp.read().decode()


class Get(WebUITestCase):
    def _get(self, path):
        conn = self._conn()
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode()

    def test_home_shows_the_campaign_and_escapes_chat(self):
        status, body = self._get("/?c=campaign-1")
        self.assertEqual(status, 200)
        self.assertIn("Yvresse", body)
        self.assertIn("Turn 8 · At war: Broken Axe", body)
        self.assertIn("Last chat", body)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", body)
        self.assertNotIn("<script>alert(1)</script>", body)
        self.assertIn('href="/?c=campaign-1&amp;view=settings"', body)
        self.assertNotIn("SECRET-XYZ", body)

    def test_start_screen_is_the_campaign_browser(self):
        status, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("Most recent", body)
        self.assertIn('href="/?c=campaign-1"', body)

    def test_app_settings_shows_per_provider_key_fields(self):
        status, body = self._get("/?view=app")
        self.assertEqual(status, 200)
        self.assertIn('name="provider" value="gemini" checked', body)
        self.assertIn('name="gemini_key"', body)
        self.assertIn('name="claude_key"', body)
        self.assertNotIn('name="api_key"', body)
        self.assertIn("Saved on this computer", body)  # the Gemini key is saved
        self.assertIn("Get a Claude key", body)  # the Claude key is not
        self.assertIn('formaction="/forget_key"', body)
        self.assertIn('formaction="/stop"', body)
        self.assertNotIn('http-equiv="refresh"', body)  # Settings never auto-refreshes

    def test_live_info_accepts_only_the_running_alfred_server(self):
        self.assertEqual(webui.live_info(self.data_dir)["port"], self.port)
        webui._write_info(self.data_dir, 1, "stale")
        self.assertIsNone(webui.live_info(self.data_dir, timeout=0.1))


class Security(WebUITestCase):
    def test_post_without_token_is_forbidden(self):
        status, _ = self._post("/setup", "provider=gemini&model=x")
        self.assertEqual(status, 403)
        self.assertEqual(self.apply_setup.calls, [])

    def test_post_with_wrong_host_is_forbidden(self):
        status, _ = self._post("/setup", f"token={self.token}&provider=gemini&model=x",
                                host="evil.example.com")
        self.assertEqual(status, 403)
        self.assertEqual(self.apply_setup.calls, [])

    def test_server_binds_only_127_0_0_1(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")


class Setup(WebUITestCase):
    def test_valid_setup_calls_apply_and_never_echoes_key(self):
        status, body = self._post(
            "/setup", f"token={self.token}&provider=gemini&gemini_key=SECRET-XYZ")
        self.assertEqual(status, 200)
        self.assertEqual(self.apply_setup.calls,
                         [{"provider": "gemini", "model": "gemini-3.5-flash-lite",
                           "api_key": "SECRET-XYZ"}])
        self.assertNotIn("SECRET-XYZ", body)
        self.assertIn("Test passed.", body)

    def test_old_api_key_field_still_works(self):
        self._post("/setup", f"token={self.token}&provider=gemini&api_key=SECRET-XYZ")
        self.assertEqual(self.apply_setup.calls[0]["api_key"], "SECRET-XYZ")

    def test_posted_model_is_ignored(self):
        status, body = self._post(
            "/setup", f"token={self.token}&provider=gemini&model=some-other-model&gemini_key=K")
        self.assertEqual(status, 200)
        self.assertEqual(self.apply_setup.calls[0]["model"], "gemini-3.5-flash-lite")
        self.assertNotIn("some-other-model", body)

    def test_claude_picker_sends_model_and_effort(self):
        status, _ = self._post("/setup", f"token={self.token}&provider=anthropic&claude_model=claude-haiku-5-5"
                               "&claude_effort=medium&claude_key=K")
        self.assertEqual(status, 200)
        self.assertEqual(self.apply_setup.calls,
                         [{"provider": "anthropic", "model": "claude-haiku-5-5", "effort": "medium", "api_key": "K"}])

    def test_claude_picker_junk_falls_back_to_sonnet_low(self):
        self._post("/setup", f"token={self.token}&provider=anthropic&claude_model=gpt-x&claude_effort=max&claude_key=K")
        self.assertEqual(self.apply_setup.calls,
                         [{"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "low", "api_key": "K"}])

    def test_key_only_post_keeps_the_saved_claude_pick(self):
        self.dashboard_data.update(provider="anthropic", model="claude-fable-5-2", effort="high",
                                   keys_saved={"gemini": False, "anthropic": True})
        self._post("/setup", f"token={self.token}&from=alert&provider=anthropic&claude_key=NEW")
        self.assertEqual(self.apply_setup.calls,
                         [{"provider": "anthropic", "model": "claude-fable-5-2", "effort": "high", "api_key": "NEW"}])

    def test_gemini_uses_its_own_key_field(self):
        self._post("/setup", f"token={self.token}&provider=gemini&claude_model=claude-opus-5-5"
                   "&claude_effort=high&claude_key=WRONG&gemini_key=RIGHT")
        self.assertEqual(self.apply_setup.calls, [{"provider": "gemini", "model": "gemini-3.5-flash-lite",
                                                   "api_key": "RIGHT"}])

    def test_ollama_uses_default_model_and_needs_no_key(self):
        status, body = self._post("/setup", f"token={self.token}&provider=ollama&gemini_key=IGNORED")
        self.assertEqual(status, 200)
        self.assertEqual(self.apply_setup.calls,
                         [{"provider": "ollama", "model": "qwen3.5:4b"}])

    def test_unchanged_setup_makes_no_model_call(self):
        # plan: Save and test only calls the model when provider, model, thinking time or key changed
        status, body = self._post("/setup", f"token={self.token}&provider=gemini&gemini_key=")
        self.assertEqual(status, 200)
        self.assertEqual(self.apply_setup.calls, [])
        self.assertIn("Saved.", body)

    def test_missing_key_says_paste_first_and_calls_nothing(self):
        status, body = self._post("/setup", f"token={self.token}&from=settings&provider=anthropic&claude_key=")
        self.assertEqual(self.apply_setup.calls, [])
        self.assertIn("Paste your key first.", body)
        self.assertIn('name="provider" value="anthropic" checked', body)  # posted tile stays checked

    def test_invalid_key_shows_error_and_writes_nothing(self):
        long_key = "A" * 2000
        status, body = self._post(
            "/setup", f"token={self.token}&provider=gemini&gemini_key={long_key}")
        self.assertEqual(status, 200)
        self.assertIn("setup API key is invalid", body)
        self.assertNotIn(long_key, body)

    def test_failed_test_shows_the_line_and_old_setup_note(self):
        self.server.apply_setup_request = lambda payload: (False, "key", "rejected")
        status, body = self._post("/setup", f"token={self.token}&from=settings&provider=anthropic&claude_key=BAD")
        self.assertIn("That key didn't work. Check you copied all of it, then test again. Your old setup is still on.",
                      body)
        self.assertIn('name="provider" value="anthropic" checked', body)
        for kind, line in (("busy", "Claude is busy right now. Try again in a minute."),
                           ("net", "Couldn't reach Claude. Check your internet, then try again.")):
            self.server.apply_setup_request = lambda payload, k=kind: (False, k, "x")
            _, body = self._post("/setup", f"token={self.token}&from=settings&provider=anthropic&claude_key=BAD")
            self.assertIn(line, body)
        self.server.apply_setup_request = lambda payload: (False, "ollama", "x")
        _, body = self._post("/setup", f"token={self.token}&from=settings&provider=ollama")
        self.assertIn("Ollama isn't running. Open the Ollama app, then Test Ollama again.", body)

    def test_reserve_saves_for_the_shown_campaign_and_is_clamped(self):
        status, body = self._post("/prefs", f"token={self.token}&c=campaign-1&reserve_floor=900")
        self.assertEqual(status, 200)
        self.assertEqual(self.reserve_calls, [("campaign-1", 1500)])
        self._post("/prefs", f"token={self.token}&c=campaign-1&reserve_floor=4200")
        self.assertEqual(self.reserve_calls[-1], ("campaign-1", 4200))

    def test_reserve_rejects_unknown_or_missing_campaign_and_bad_token(self):
        for body in ("c=nope&reserve_floor=3000", "reserve_floor=3000", "c=&reserve_floor=3000",
                     "c=campaign-1&reserve_floor=lots", "c=campaign-1&reserve_floor=inf"):
            status, _ = self._post("/prefs", f"token={self.token}&{body}")
            self.assertEqual(status, 400, body)
        status, _ = self._post("/prefs", "token=wrong&c=campaign-1&reserve_floor=3000")
        self.assertEqual(status, 403)
        self.assertEqual(self.reserve_calls, [])

    def test_settings_save_sends_the_reserve_without_a_model_call(self):
        status, body = self._post("/setup", f"token={self.token}&from=settings&c=campaign-1&provider=gemini"
                                  "&reserve_floor=2500&gemini_key=")
        self.assertEqual(self.reserve_calls, [("campaign-1", 2500)])
        self.assertEqual(self.apply_setup.calls, [])
        self.assertIn("Saved.", body)

    def test_reserve_only_save_never_retests_a_failing_setup(self):
        self.dashboard_data["probe"] = {"ok": False, "message": "rate limited", "kind": "busy"}
        self._post("/setup", f"token={self.token}&from=settings&c=campaign-1&provider=gemini&reserve_floor=2000")
        self.assertEqual(self.apply_setup.calls, [])
        self.assertEqual(self.reserve_calls, [("campaign-1", 2000)])

    def test_settings_save_with_unknown_campaign_saves_nothing(self):
        status, _ = self._post("/setup", f"token={self.token}&from=settings&c=other&provider=gemini"
                               "&reserve_floor=2500&gemini_key=NEW")
        self.assertEqual(status, 400)
        self.assertEqual(self.reserve_calls, [])
        self.assertEqual(self.apply_setup.calls, [])

    def test_connection_test_is_an_explicit_action(self):
        status, body = self._post("/test-model", f"token={self.token}&c=campaign-1")
        self.assertEqual(status, 200)
        self.assertEqual(self.test_calls, [True])
        self.assertIn("Test passed.", body)


class DangerousButtons(WebUITestCase):
    def test_forget_key_needs_a_confirm_then_forgets_one_provider(self):
        status, body = self._post("/forget_key", f"token={self.token}&forget=gemini&c=campaign-1")
        self.assertEqual(status, 200)
        self.assertEqual(self.forget_calls, [])
        self.assertIn("Forget the saved Gemini key? Alfred stops answering until you paste a new one.", body)
        self.assertIn('name="confirmed" value="1"', body)
        self.assertIn("Cancel", body)
        status, body = self._post("/forget_key", f"token={self.token}&forget=gemini&c=campaign-1&confirmed=1"
                                  "&gemini_key=NEVER&provider=anthropic&reserve_floor=9999")
        self.assertEqual(self.forget_calls, ["gemini"])
        self.assertEqual(self.apply_setup.calls, [])  # every other Settings field is ignored
        self.assertEqual(self.reserve_calls, [])

    def test_forget_key_and_stop_are_token_checked(self):
        for path in ("/forget_key", "/stop"):
            status, _ = self._post(path, "token=wrong&forget=gemini&confirmed=1")
            self.assertEqual(status, 403)
        self.assertEqual(self.forget_calls, [])
        self.assertEqual(self.stop_calls, [])

    def test_stop_without_confirm_shows_the_confirm_page(self):
        status, body = self._post("/stop", f"token={self.token}")
        self.assertEqual(status, 200)
        self.assertEqual(self.stop_calls, [])
        self.assertIn("Stop Alfred? The in-game chat stops answering until you open the Alfred app again.", body)


class SetupWithRealAigen(unittest.TestCase):
    """Same invalid-key case through the real apply_setup_request, proving no credential
    file gets written."""

    def test_invalid_key_writes_no_credential_file(self):
        with tempfile.TemporaryDirectory() as home:
            data_dir = Path(home) / "data"
            with mock.patch.dict(os.environ, {"ALFRED_DATA_DIR": str(data_dir)}):
                server, thread, port, token = webui.start(
                    str(data_dir), aigen.apply_setup_request, lambda: None,
                    lambda: (True, "ok"))
                try:
                    long_key = "A" * 2000
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    body = f"token={token}&provider=gemini&api_key={long_key}".encode()
                    conn.request("POST", "/setup", body=body,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
                    resp = conn.getresponse()
                    text = resp.read().decode()
                    self.assertEqual(resp.status, 200)
                    self.assertNotIn(long_key, text)
                finally:
                    server.shutdown()
                    server.server_close()
            cred = data_dir / "alfred-credentials.json"
            self.assertFalse(cred.exists())

    def test_blank_gemini_key_reuses_saved_key_without_revealing_it(self):
        with tempfile.TemporaryDirectory() as home:
            data_dir = Path(home) / "data"
            marker = "SAVED-SECRET-XYZ"
            with mock.patch.dict(os.environ, {"ALFRED_DATA_DIR": str(data_dir)}):
                aigen.apply_setup_request({"provider": "gemini",
                                           "model": "gemini-3.5-flash-lite",
                                           "api_key": marker})
                server, thread, port, token = webui.start(
                    str(data_dir), aigen.apply_setup_request, lambda: None,
                    lambda: (True, "ok"))
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    body = f"token={token}&provider=gemini&gemini_key=".encode()
                    conn.request("POST", "/setup", body=body,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
                    resp = conn.getresponse()
                    text = resp.read().decode()
                    self.assertEqual(resp.status, 200)
                    self.assertNotIn(marker, text)
                finally:
                    server.shutdown()
                    server.server_close()
                self.assertEqual(aigen._stored_api_key(), marker)


class Stop(WebUITestCase):
    def test_stop_calls_injected_stop_fn(self):
        status, body = self._post("/stop", f"token={self.token}&confirmed=1")
        self.assertEqual(status, 200)
        self.assertEqual(self.stop_calls, [True])


class StopUnavailable(unittest.TestCase):
    """Box 3's bare-daemon mode passes stop_fn=None; the page must not offer a Stop button
    that would silently no-op, and a direct POST must not crash the handler."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.apply_setup = FakeSetup()
        self.server, self.thread, self.port, self.token = webui.start(
            self.tmp.name, self.apply_setup, None,
            lambda: (True, "Alfred is ready. Start Warhammer III."))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def _conn(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)

    def test_page_has_no_stop_form_when_stop_fn_is_none(self):
        conn = self._conn()
        conn.request("GET", "/")
        body = conn.getresponse().read().decode()
        self.assertNotIn('action="/stop"', body)

    def test_post_stop_with_no_stop_fn_does_not_call_anything_and_is_not_ok(self):
        conn = self._conn()
        data = f"token={self.token}&confirmed=1".encode()
        conn.request("POST", "/stop", body=data,
                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        resp = conn.getresponse()
        resp.read()
        self.assertNotEqual(resp.status, 200)


class PostBodyValidation(WebUITestCase):
    """Content-Length is parsed defensively BEFORE any token/setup work: a malformed or
    oversized value must be refused without ever touching apply_setup_request, and without
    hanging the handler waiting on a body that never fully arrives."""

    def _raw_post(self, content_length_header):
        conn = self._conn()
        conn.putrequest("POST", "/setup", skip_host=True)
        conn.putheader("Host", "127.0.0.1")
        conn.putheader("Content-Type", "application/x-www-form-urlencoded")
        conn.putheader("Content-Length", content_length_header)
        conn.endheaders()
        conn.send(b"token=x")  # deliberately short/absent vs. the claimed length
        resp = conn.getresponse()
        status = resp.status
        resp.read()
        conn.close()
        return status

    def test_non_numeric_content_length_is_rejected(self):
        status = self._raw_post("abc")
        self.assertEqual(status, 400)
        self.assertEqual(self.apply_setup.calls, [])

    def test_negative_content_length_is_rejected(self):
        status = self._raw_post("-1")
        self.assertGreaterEqual(status, 400)
        self.assertLess(status, 500)
        self.assertEqual(self.apply_setup.calls, [])

    def test_oversized_content_length_is_rejected(self):
        status = self._raw_post("200000")
        self.assertEqual(status, 413)
        self.assertEqual(self.apply_setup.calls, [])


class Logging(WebUITestCase):
    def test_key_never_printed(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self._post("/setup",
                      f"token={self.token}&provider=gemini&gemini_key=SECRET-XYZ")
        self.assertNotIn("SECRET-XYZ", buf.getvalue())


class UrlFor(unittest.TestCase):
    def test_token_never_rides_the_url(self):
        self.assertNotIn("tok-abc", webui.url_for(54321, "tok-abc"))


class DashboardSnapshot(unittest.TestCase):
    def test_snapshot_combines_current_and_historical_campaigns_without_secrets(self):
        with tempfile.TemporaryDirectory() as d:
            paths = {name: str(Path(d) / filename) for name, filename in {
                "STATE": "state.json", "CHAT_HISTORY": "chat.json",
                "JOURNAL": "journal.json", "PREFS": "prefs.json"}.items()}
            Path(paths["STATE"]).write_text(json.dumps({
                "campaign_id": "current", "faction": "faction_key",
                "faction_names": {"faction_key": "Yvresse", "enemy": "Broken Axe"},
                "turn": 8, "treasury": 3533, "income": 4432, "net_income": -1665,
                "regions": [{}, {}], "armies": [{}],
                "diplomacy": {"at_war_with": ["enemy"]},
            }))
            Path(paths["CHAT_HISTORY"]).write_text(json.dumps({
                "current": [{"you": "hello", "alfred": "ready"}],
                "old": [{"you": "old", "alfred": "memory"}],
            }))
            Path(paths["JOURNAL"]).write_text(json.dumps({
                "old": [{"turn": 3, "faction_name": "Eataine", "recorded_at": 123,
                         "treasury": 1000, "net_income": 200, "regions": 2,
                         "armies": 1, "at_war_with": []}],
            }))
            Path(paths["PREFS"]).write_text(json.dumps({
                "current": {"stance": "hold", "reserve_floor": 4000,
                            "capabilities": {"buildings": True, "skills": False}},
            }))
            with mock.patch.multiple(aigen, **paths), \
                 mock.patch.object(aigen, "load_model_config", return_value={
                     "provider": "gemini", "model": "gemini-3.5-flash-lite"}), \
                 mock.patch.object(aigen, "_stored_api_key", return_value="NEVER-RETURN-ME"), \
                 mock.patch.object(aigen, "_PROBE", (("gemini", "gemini-3.5-flash-lite"),
                                                      True, "model check passed")):
                snapshot = aigen.dashboard_snapshot("old")
            self.assertTrue(snapshot["key_saved"])
            self.assertNotIn("NEVER-RETURN-ME", repr(snapshot))
            self.assertEqual([c["id"] for c in snapshot["campaigns"]], ["current", "old"])
            self.assertEqual(snapshot["campaigns"][0]["label"], "Yvresse")
            self.assertEqual(snapshot["campaigns"][0]["wars"], ["Broken Axe"])
            self.assertEqual(snapshot["selected"]["label"], "Eataine")
            self.assertIn("reserve floor 4000", " ".join(snapshot["campaigns"][0]["context"]))

    def test_same_faction_campaigns_are_told_apart_and_never_merged(self):
        # #13/#14: two campaigns of one faction (the second possibly a re-minted id after
        # reloading a pre-first-save game) stay separate and carry id tail + latest turn.
        with tempfile.TemporaryDirectory() as d:
            paths = {name: str(Path(d) / filename) for name, filename in {
                "STATE": "state.json", "CHAT_HISTORY": "chat.json",
                "JOURNAL": "journal.json", "PREFS": "prefs.json"}.items()}
            Path(paths["STATE"]).write_text("{}")
            Path(paths["CHAT_HISTORY"]).write_text("{}")
            Path(paths["PREFS"]).write_text("{}")
            Path(paths["JOURNAL"]).write_text(json.dumps({
                "aaaaaa111111": [{"turn": 3, "faction_name": "Yvresse", "recorded_at": 1}],
                "bbbbbb222222": [{"turn": 9, "faction_name": "Yvresse", "recorded_at": 2}],
                "cccccc333333": [{"turn": 5, "faction_name": "Eataine", "recorded_at": 3}],
            }))
            with mock.patch.multiple(aigen, **paths), \
                 mock.patch.object(aigen, "load_model_config", return_value={
                     "provider": "ollama", "model": "m"}), \
                 mock.patch.object(aigen, "_stored_api_key", return_value=None), \
                 mock.patch.object(aigen, "_PROBE", None):
                snap = aigen.dashboard_snapshot()
            labels = {c["id"]: c["label"] for c in snap["campaigns"]}
            self.assertEqual(len(labels), 3)
            self.assertEqual(len(set(labels.values())), 3)
            self.assertIn("111111", labels["aaaaaa111111"])
            self.assertIn("turn 3", labels["aaaaaa111111"])
            self.assertIn("222222", labels["bbbbbb222222"])
            self.assertIn("turn 9", labels["bbbbbb222222"])
            self.assertEqual(labels["cccccc333333"], "Eataine")  # unique faction: unchanged

    def test_corrupt_campaign_files_degrade_to_an_empty_dashboard(self):
        with tempfile.TemporaryDirectory() as d:
            paths = {name: str(Path(d) / filename) for name, filename in {
                "STATE": "state.json", "CHAT_HISTORY": "chat.json",
                "JOURNAL": "journal.json", "PREFS": "prefs.json"}.items()}
            for path in paths.values():
                Path(path).write_text("not json")
            with mock.patch.multiple(aigen, **paths), \
                 mock.patch.object(aigen, "load_model_config", return_value={
                     "provider": "ollama", "model": "qwen3.5:4b"}), \
                 mock.patch.object(aigen, "_stored_api_key", return_value=None), \
                 mock.patch.object(aigen, "_PROBE", None):
                snapshot = aigen.dashboard_snapshot()
            self.assertEqual(snapshot["campaigns"], [])
            self.assertIsNone(snapshot["selected"])


class AtomicWrites(unittest.TestCase):
    """Box 6 bounce item 4: both credential-adjacent files land via tmp+os.replace, so a
    crash mid-write never leaves a truncated file for the webui/daemon to load next boot."""

    def test_write_info_leaves_no_tmp_and_is_0600(self):
        with tempfile.TemporaryDirectory() as d:
            path = webui._write_info(d, 4242, "tok")
            self.assertFalse(os.path.exists(path + ".tmp"))
            if sys.platform != "win32":
                self.assertEqual(stat_mode_bits(path), 0o600)

    def test_write_setup_config_leaves_no_tmp_and_is_0600(self):
        with tempfile.TemporaryDirectory() as home:
            data_dir = Path(home) / "data"
            # _config_path() resolves to the real repo root by default — never let this test
            # write alfred.local.json there (it would clobber the owner's real config and,
            # under scripts/check.sh, silently repoint the live daemon at "https://x").
            with mock.patch.object(aigen, "_config_path", lambda: str(Path(home) / "alfred.local.json")), \
                 mock.patch.dict(os.environ, {"ALFRED_DATA_DIR": str(data_dir)}):
                aigen._write_setup_config({"provider": "ollama", "model": "m",
                                            "base_url": "http://127.0.0.1:11434"})
                cfg_path = aigen._config_path()
                cred_path = aigen._credentials_path()
                aigen._write_setup_config({"provider": "gemini", "model": "m",
                                            "base_url": "https://x", "api_key_source": "stored"},
                                           api_key="SECRET")
            self.assertFalse(os.path.exists(cfg_path + ".tmp"))
            self.assertFalse(os.path.exists(cred_path + ".tmp"))
            if sys.platform != "win32":
                self.assertEqual(stat_mode_bits(cfg_path), 0o600)
                self.assertEqual(stat_mode_bits(cred_path), 0o600)

NOW = 1_800_000_000


def _camp(cid, name, faction, turn, seen, **kw):
    row = {"id": cid, "name": name, "label": name, "faction": faction, "turn": turn, "last_seen": seen,
           "current": False, "wars": [], "history": [], "prefs": {"reserve_floor": 1500},
           "caps": {"buildings": True, "skills": True, "taxes": False, "research": False, "stances": False,
                    "diplomacy": False},
           "autonomy": 3, "stance": "balanced", "reserve": 1500, "cheats": False,
           "diplomacy_orders": {"war": False, "peace": True, "trade": True, "nap": True, "alliance": True},
           "game_caps": {"buildings": None, "skills": None}, "coming": ["recruit"]}
    row.update(kw)
    return row


def _snap(**kw):
    mid = _camp("c-mid", "Middenland", "wh_main_emp_middenland", 1, NOW - 120, current=True,
                wars=["Clan Gnaw"], treasury=5727, net_income=1778, reserve=1500, spendable=4227,
                orders=[{"id": "a", "kind": "building", "place": "Middenheim", "what": "Weaving House",
                         "status": "done", "cost": 900, "turns": 4},
                        {"id": "b", "kind": "skill", "place": "Emil Valgeir", "what": "Battle Howl",
                         "status": "refused", "why": "needs a higher rank"},
                        {"id": "c", "kind": "building", "place": "Carroburg", "what": "Barracks",
                         "status": "pending", "cost": 500, "turns": 2}],
                needs=[{"who": "Weismund", "text": "has an empty building slot"},
                       {"who": "Wolfric Gausser", "text": "has a skill point to spend"}], needs_more=[],
                history=[{"you": "testing new campaign",
                          "alfred": "Ready when you are. Nothing sent to the game."}])
    others = [_camp("c-yv", "Yvresse", "wh2_main_hef_yvresse", 13, NOW - 3600),
              _camp("c-ea", "Eataine", "wh2_main_hef_eataine", 1, NOW - 7200)]
    snap = {"provider": "anthropic", "model": "claude-sonnet-5-5", "effort": "low", "key_saved": True,
            "keys_saved": {"gemini": False, "anthropic": True}, "probe": {"ok": True, "message": "ok"},
            "campaigns": [mid] + others, "selected": mid, "game_running": True, "last_error": None,
            "old_app": False}
    snap.update(kw)
    return snap


def _render(snap, view=None, ok=True, msg="ready", **kw):
    return webui._page(ok, msg, "TOK", view=view, dashboard=snap, now=NOW, **kw)


class States(unittest.TestCase):
    """Every confirmed-mockup page rendered from stub snapshots that follow the contract."""

    def test_home(self):
        body = _render(_snap())
        for text in ('<span class="status">Ready</span>', '<main class="body">', '<h2 id="camp-h" tabindex="-1">Middenland',
                     "Turn 1 · At war: Clan Gnaw · Updated 2 min ago", 'href="/">', "All campaigns",
                     'href="/?c=c-mid" aria-current="page"', 'href="/?c=c-mid&amp;view=settings"', "Alfred may spend",
                     "4,227", "5,727 treasury − 1,500 reserve", "+1,778", "Income per turn", "Before End Turn",
                     "Empty building slot", "1 skill point", "Since your last End Turn", "1 queued", "1 refused",
                     "1 pending", "Weaving House", "Middenheim · 900 gold · 4 turns", "Emil Valgeir · Needs a higher rank",
                     "Queued", "Refused", "Pending", "Setup:", "When asked", "2 order types on", "Change", "Last chat",
                     "testing new campaign", "Ready when you are. Nothing sent to the game.", 'data-poll="1"',
                     'http-equiv="refresh" content="30"', 'aria-label="Campaigns"', 'aria-label="App settings"'):
            self.assertIn(text, body)
        self.assertLess(body.index("Before End Turn"), body.index("Since your last End Turn"))
        self.assertLess(body.index("Refused</span>"), body.index("Queued</span>"), "refused orders come first")
        self.assertNotIn("Cheats on", body)
        self.assertNotIn("Off in Mod Settings", body)
        self.assertNotIn("Other campaigns", body)  # one band per campaign page, no pill column
        self.assertNotIn("Carroburg · ", body)  # the Pending chip says it

    def test_home_cheats_and_mod_settings_conflict(self):
        snap = _snap()
        snap["selected"].update(cheats=True, game_caps={"buildings": True, "skills": False})
        body = _render(snap)
        self.assertIn("Cheats on", body)
        self.assertIn("Skill points: Off in Mod Settings", body)
        snap["selected"].update(autonomy=1)
        body = _render(snap)
        self.assertIn("Advice only", body)
        self.assertNotIn("order types on", body)

    def test_browse_empty(self):
        body = _render(_snap(campaigns=[], selected=None))
        self.assertIn('<h2 id="empty-h" tabindex="-1">No campaigns yet.</h2>', body)
        self.assertIn("Start or load one in the game and it shows up here.", body)
        self.assertNotIn("Past campaigns", body)
        self.assertNotIn('data-poll', body)

    def test_browse_one_campaign(self):
        snap = _snap(start="browse")
        snap["campaigns"] = [snap["selected"]]
        body = _render(snap)
        for text in ("Most recent", '<h2 id="recent-name" tabindex="-1">Middenland</h2>', "Turn 1", "2 min ago",
                     "At war: Clan Gnaw", 'href="/?c=c-mid"', "Open<span class=\"sr-only\"> Middenland, turn 1</span>",
                     'href="/" aria-label="Campaigns" aria-current="page"'):
            self.assertIn(text, body)
        self.assertNotIn("Past campaigns", body)
        self.assertNotIn("Since your last End Turn", body)

    def test_browse_fourteen_past_campaigns(self):
        snap = _snap(start="browse")
        snap["campaigns"] += [_camp(f"p{i}", f"Land{i}", f"f{i}", i, NOW - 100000 - i * 1000) for i in range(12)]
        body = _render(snap)
        self.assertIn("Most recent", body)
        self.assertIn('id="count">(14)</span>', body)
        self.assertEqual(body.count('class="ccard"'), 14)  # without scripts every campaign is listed
        self.assertIn('<label class="search" hidden>', body)  # the filter only appears with scripts
        self.assertIn('id="showall" hidden>Show all (14)</button>', body)
        self.assertIn('id="nomatch" role="status"', body)
        self.assertIn('data-name="yvresse"', body)
        self.assertLess(body.index('data-name="yvresse"'), body.index('data-name="eataine"'), "newest first")
        self.assertIn("Yesterday", body)

    def test_browse_two_saves_of_one_faction(self):
        snap = _snap(start="browse")
        snap["campaigns"] = [snap["selected"],
                             _camp("e1", "Eataine", "wh2_main_hef_eataine", 1, NOW - 90000),
                             _camp("e2", "Eataine", "wh2_main_hef_eataine", 1, NOW - 95000),
                             _camp("m41", "Middenland", "wh_main_emp_middenland", 41, NOW - 40 * 86400)]
        body = _render(snap)
        whens = [webui._card_when(c, snap["campaigns"], NOW) for c in snap["campaigns"][1:3]]
        self.assertNotEqual(whens[0], whens[1])
        for w in whens:
            self.assertIn(w, body)
        self.assertIn("Turn 41", body)

    def test_settings_dial_shows_each_step(self):
        for step, name, mean in webui.STEPS:
            snap = _snap()
            snap["selected"]["autonomy"] = step
            body = _render(snap, view="settings")
            self.assertIn(f'name="autonomy" value="{step}" aria-describedby="m{step}" checked', body)
            self.assertEqual(body.count('name="autonomy"'), 5)
            self.assertEqual(body.count(" checked><span class=\"dot\">"), 1)
            self.assertIn(f'class="mean m{step} on" id="m{step}"', body)
            self.assertIn(f'<span class="nm">{name}</span>', body)
        # junk reads as step 3
        snap = _snap()
        snap["selected"]["autonomy"] = "lots"
        self.assertIn('value="3" aria-describedby="m3" checked', _render(snap, view="settings"))

    def test_settings_page(self):
        body = _render(_snap(), view="settings")
        for text in ('<form class="sgrid" method="post" action="/prefs" id="cform">', 'name="c" value="c-mid"',
                     'aria-current="page"><svg class="ico" aria-hidden="true" focusable="false"><use href="#i-sliders"/>',
                     "How much Alfred does", "Never sends orders.",
                     "Offers each order as Yes and No buttons. Nothing runs until you click.", "Sends orders when you ask.",
                     "Each turn, spends up to a quarter of the gold above your reserve.",
                     "Each turn, spends down to your reserve.", "Reserve", 'name="reserve_floor" min="1500"',
                     'value="1500"', "Never spent. Lowest 1,500.", 'Alfred may spend <b id="spendable">4,227</b> now.',
                     "Priority", 'name="stance" value="balanced" checked', 'value="hold"', "Save gold", "Allowed orders",
                     'name="caps_present" value="1">', 'name="cap_buildings" value="on" data-n="Buildings"',
                     "Tax exemption", "Army stance", "Diplomacy", "Peace treaty", "Trade agreement",
                     "Non-aggression pact", "Alliance", 'name="diplo_war"', "Declare war", "Risky",
                     "Asks you first. They can refuse.", "Recruiting", "Coming soon", "Cheats", "Asks in chat each time.",
                     "Free gold", "Instant builds", "Forced peace", "Forced confederation",
                     '<noscript><div class="span2"><button class="btn" type="submit" formnovalidate>Save</button>',
                     '<span class="chip ok">Buildings</span><span class="chip ok">Skill points</span>',
                     'role="switch"', 'aria-labelledby="t-skills"', '<span class="onoff" aria-hidden="true">'):
            self.assertIn(text, body)
        self.assertNotIn("cap_recruit", body)
        self.assertNotIn('http-equiv="refresh"', body)
        self.assertNotIn("data-poll", body)
        self.assertIn('<details class="types" id="types">', body)  # closed: no conflict with the game
        self.assertNotIn("Save and test", body)  # each control saves on change

    def test_settings_off_in_mod_settings(self):
        snap = _snap()
        snap["selected"]["game_caps"] = {"buildings": True, "skills": False}
        body = _render(snap, view="settings")
        self.assertIn('id="off-skills"', body)
        self.assertIn("Off in Mod Settings", body)
        self.assertIn("Mod Settings: on", body)
        self.assertIn('<details class="types" id="types" open>', body)  # a conflict opens the list by itself
        self.assertIn('data-off aria-labelledby="t-skills" aria-describedby="off-skills"', body)
        snap["selected"]["game_caps"] = {"buildings": None, "skills": None}
        body = _render(snap, view="settings")
        self.assertNotIn("Off in Mod Settings", body)
        self.assertNotIn("Mod Settings: on", body)

    def test_settings_advice_only_dims_and_disables_orders(self):
        snap = _snap()
        snap["selected"]["autonomy"] = 1
        body = _render(snap, view="settings")
        self.assertIn('class="card span2 typescard dim"', body)
        self.assertIn('<span class="chip ghost">Advice only</span>', body)
        self.assertIn('name="caps_present" value="1" disabled>', body)  # a plain Save cannot wipe the switches
        self.assertIn('name="diplo_present" value="1" disabled>', body)
        for k in webui.CAP_KEYS:
            self.assertRegex(body, rf'name="cap_{k}"[^>]* disabled>')

    def test_settings_no_order_type_on_means_only_advice(self):
        snap = _snap()
        snap["selected"].update(autonomy=4, caps={k: False for k in webui.CAP_KEYS})
        body = _render(snap, view="settings")
        self.assertIn(f'class="mean m4 on" id="m4" data-full="Each turn, spends up to a quarter of the gold above your '
                      f'reserve.">{webui.NO_ORDERS}</p>', body)
        self.assertIn('<span class="chip ghost">None</span>', body)

    def test_diplomacy_with_no_order_ticked_counts_as_off(self):
        snap = _snap()
        snap["selected"].update(caps={**snap["selected"]["caps"], "diplomacy": True},
                                diplomacy_orders={k: False for k in webui.DIPLO_KEYS})
        body = _render(snap, view="settings")
        self.assertNotIn('<span class="chip ok">Diplomacy</span>', body)
        self.assertIn('name="diplo_present" value="1">', body)  # Diplomacy is on, so its boxes post
        self.assertIn("2 order types on", _render(snap))
        snap["selected"]["diplomacy_orders"] = {"peace": True}
        self.assertIn('<span class="chip ok">Diplomacy</span>', _render(snap, view="settings"))
        self.assertIn("3 order types on", _render(snap))
        # Diplomacy off: its boxes and their marker are disabled together
        snap["selected"]["caps"]["diplomacy"] = False
        body = _render(snap, view="settings")
        self.assertIn('name="diplo_present" value="1" disabled>', body)
        self.assertRegex(body, r'name="diplo_peace" value="on" checked disabled>')

    def test_settings_cheats_switch(self):
        body = _render(_snap(), view="settings")
        self.assertIn('name="cheats" value="off">', body)  # a plain Save can switch cheats off
        self.assertIn('data-ask="Turn on cheats for Middenland? Alfred can then give free gold, finish builds at once, '
                      'force peace and force confederation. He still asks in chat each time."><span', body)
        self.assertIn('class="card cheats span2" id="cheatcard"', body)
        snap = _snap()
        snap["selected"]["cheats"] = True
        body = _render(snap, view="settings")
        self.assertIn('class="card cheats span2 on"', body)
        self.assertIn('chat each time." checked><span', body)

    def test_app_settings(self):
        body = _render(_snap(), view="app")
        for text in ('<h2 tabindex="-1">App settings</h2>', "All campaigns", "Who answers", "#i-cloud", "#i-quill", "#i-pc",
                     "Free, can be slow", "Paid, best answers", "Runs on this computer", "Claude model",
                     "· cost per message", "Haiku<small>0.1¢</small>", "Sonnet<small>2 to 4¢ · best value</small>",
                     "Opus<small>4 to 5¢</small>", "Fable<small>9¢ · best advice</small>",
                     'value="claude-sonnet-5-5" checked', "Thinking time", "Quick<small>cheapest</small>",
                     "Careful<small>costs more</small>", 'value="low" checked', "Claude key", "Saved on this computer",
                     "Forget key", "Replace key", "Gemini key", "Get a free key", "No key needed.", "Save and test",
                     "Last test passed", "Stopping keeps campaigns and keys.", "Stop Alfred", 'formaction="/stop"',
                     'href="/?view=app" aria-label="App settings" aria-current="page"', 'name="from" value="app"'):
            self.assertIn(text, body)
        self.assertNotIn('name="reserve_floor"', body)
        self.assertNotIn('http-equiv="refresh"', body)

    def test_saved_picker_shows_the_saved_choice(self):
        body = _render(_snap(model="claude-fable-5-2", effort="high"), view="app")
        self.assertIn('value="claude-fable-5-2" checked', body)
        self.assertIn('value="high" checked', body)

    def test_new(self):
        body = _render({})
        for text in ("Welcome", "Two steps to set up.", "Pick who answers in the game", "Add your Gemini key",
                     "Add your Claude key", "Check Ollama", "Get a free key", "Get a Claude key",
                     'href="https://aistudio.google.com/"', 'href="https://console.anthropic.com/"',
                     'name="gemini_key"', 'name="claude_key"', "Test Ollama", "Paste your key, then Test key. Stays on this "
                     "computer.", "No key needed. Failed? Open Ollama, retry.", 'name="provider" value="gemini" checked',
                     'name="from" value="new"', "Chat in the game:", "Free, can be slow"):
            self.assertIn(text, body)
        self.assertNotIn("App settings", body)
        body = _render({}, provider="anthropic", result="Paste your key first.")
        self.assertIn('name="provider" value="anthropic" checked', body)
        self.assertIn("Paste your key first.", body)

    def test_done(self):
        body = _render(_snap(campaigns=[], selected=None), view="done")
        self.assertIn("Alfred answered. You're all set.", body)
        self.assertIn("No Ask Alfred button? Tick Alfred and Mod Configuration Tool in the launcher's mod list.", body)

    def test_bad_key_alert_has_its_own_form_and_no_refresh(self):
        body = _render(_snap(last_error={"kind": "key", "provider": "anthropic"}))
        self.assertIn("Needs attention", body)
        self.assertIn("<b>Claude stopped answering.</b> Paste a new Claude key below.", body)
        self.assertIn('name="claude_key" aria-label="New Claude key"', body)
        self.assertIn('name="from" value="alert"', body)
        self.assertNotIn('http-equiv="refresh"', body)
        self.assertNotIn('data-poll="1"', body)
        self.assertIn("Claude stopped answering.", _render(_snap(last_error={"kind": "key", "provider": "anthropic"},
                                                                  start="browse")))

    def test_other_problem_lines(self):
        cases = (({"last_error": {"kind": "busy", "provider": "gemini"}},
                  "Gemini is busy right now.</b> Alfred will try again on your next message."),
                 ({"last_error": {"kind": "ollama", "provider": "ollama"}},
                  "Ollama isn't running.</b> Open the Ollama app, then ask again."),
                 ({"old_app": True}, "This Alfred is older than your game."))
        for extra, line in cases:
            body = _render(_snap(**extra))
            self.assertIn(line, body)
            self.assertIn('http-equiv="refresh"', body)  # no form in these alerts
        self.assertIn(webui.RELEASES_URL, _render(_snap(old_app=True)))
        self.assertNotIn("stopped answering", _render(_snap(last_error=None)))

    def test_closed(self):
        body = _render(_snap(game_running=False))
        self.assertIn('<span class="status off">Game closed</span>', body)
        self.assertIn("Warhammer III is closed. Figures update next time you play.", body)
        self.assertIn("Last seen 2 min ago", body)
        self.assertIn("Unverified. The game closed before it answered", body)
        self.assertIn("As of turn 1", body)
        # Windows: running state unknown, so no Game closed state at all
        self.assertNotIn("Game closed", _render(_snap(game_running=None)))

    def test_busy(self):
        snap = _snap()
        sel = snap["selected"]
        sel.update(turn=112, treasury=900, net_income=-320, spendable=0, wars=["Clan Gnaw", "a", "b", "c"])
        sel["orders"] = ([{"kind": "building", "place": "Marienburg", "what": "Merchants' Guild",
                           "status": "refused", "why": "treasury below your reserve"}] * 8
                         + [{"kind": "skill", "place": "Boris", "what": "Wolf-kin", "status": "done"}] * 4)
        sel["needs"] = [{"who": "A", "text": "x"}, {"who": "B", "text": "control is low, unrest is close", "warn": True},
                        {"who": "C", "text": "z"}]
        sel["needs_more"] = [{"who": "D", "text": "has a skill point to spend"}]
        body = _render(snap)
        self.assertIn("At war: Clan Gnaw and 3 more", body)
        self.assertIn("8 refused", body)
        self.assertIn("4 learned", body)
        self.assertEqual(body.count('<li class="row"><span class="badge"><svg class="ico l" aria-hidden="true" '
                                    'focusable="false"><use href="#i-'), 5)
        self.assertIn("And 7 more", body)
        self.assertIn("3 buildings refused (treasury below your reserve), 4 skill points learned.", body)
        self.assertIn("Treasury is 600 below your reserve and losing 320 a turn. Alfred won't spend until it recovers.",
                      body)
        self.assertIn('<b class="neg">−320</b>', body)
        self.assertIn("And 1 more", body)
        self.assertIn('<span class="badge warn">', body)
        self.assertIn("Control is low, unrest is close", body)
        self.assertIn('<span class="chip gold">4</span>', body)

    def test_quiet(self):
        snap = _snap()
        snap["selected"].update(orders=[], needs=[], history=[])
        body = _render(snap)
        self.assertIn("No orders yet this turn. Ask Alfred in the game.", body)
        self.assertNotIn("gold spent", body)
        self.assertIn("Nothing to check.", body)
        self.assertNotIn("Last chat", body)
        self.assertIn("Talk to Alfred in the game with", body)

    def test_older_campaign_has_no_needs_section(self):
        snap = _snap()
        snap["selected"].update(needs=None)
        body = _render(snap)
        self.assertNotIn("Before End Turn", body)
        self.assertNotIn("Nothing to check.", body)
        self.assertIn("Since your last End Turn", body)

    def test_switched_off_type_never_shows_pending(self):
        snap = _snap()
        snap["selected"]["caps"] = {"buildings": False, "skills": True}
        body = _render(snap)
        self.assertNotIn("1 pending", body)
        self.assertIn("Carroburg · Buildings: off in Settings", body)
        self.assertIn("1 order type on", body)
        snap = _snap()
        snap["selected"]["game_caps"] = {"buildings": False, "skills": True}
        body = _render(snap)
        self.assertNotIn("1 pending", body)
        self.assertIn("Carroburg · Buildings: Off in Mod Settings", body)

    def test_no_em_dash_in_any_page(self):
        snap = _snap()
        pages = [_render(snap), _render({}), _render(snap, view="settings"), _render(snap, view="app"),
                 _render(_snap(start="browse")), _render(_snap(campaigns=[], selected=None)), _render(snap, view="done"),
                 _render(_snap(game_running=False)), _render(_snap(old_app=True)),
                 _render(_snap(), ok=False, msg="the game differs — re-run"),
                 webui.confirm_page("t", "/prefs", webui.CHEATS_CONFIRM.format(name="Middenland"), "Turn on", {}, "/")]
        for body in pages:
            self.assertNotIn("—", body)

    def test_no_api_key_in_any_page(self):
        secret = "sk-ant-SECRET-KEY-123"
        snap = _snap(api_key=secret, key=secret)
        snap["selected"].update(api_key=secret)
        for body in (_render(snap), _render(snap, view="settings"), _render(snap, view="app"),
                     _render(dict(snap, start="browse")), _render(snap, view="done")):
            self.assertNotIn(secret, body)

    def test_scripts_off_and_accessibility_basics(self):
        body = _render(_snap(), view="app")
        self.assertIn('type="radio" name="provider"', body)  # tiles are radios styled by sibling
        self.assertIn('<details class="replace">', body)
        self.assertIn('data-confirm=', body)  # scripts add the dialog; the server confirm page is the fallback
        self.assertIn('<dialog class="confirm" id="confirm" aria-labelledby="confirm-text">', body)
        self.assertNotIn("fonts.googleapis", body)  # offline: nothing is fetched
        self.assertIn("@media (forced-colors:active) { .sw { border:1px solid CanvasText }", body)
        self.assertIn(".sw:checked + .onoff::after", body)  # On/Off works without :has


class PageRoutes(WebUITestCase):
    """GET routes and POST /prefs (contract) through the real server."""

    def setUp(self):
        super().setUp()
        self.prefs_calls = []
        self.prefs_result = (True, "Saved.")
        self.server.save_prefs_fn = lambda cid, changes: (self.prefs_calls.append((cid, changes)) or self.prefs_result)

    def _get(self, path):
        conn = self._conn()
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read().decode()

    def _prefs(self, body, autosave=False):
        conn = self._conn()
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
        if autosave:
            headers["X-Alfred-Autosave"] = "1"
        conn.request("POST", "/prefs", body=body.encode(), headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode()

    def test_routes(self):
        for path, text in (("/", "Most recent"), ("/?c=campaign-1", "Since your last End Turn"),
                           ("/?c=campaign-1&view=settings", "How much Alfred does"), ("/?view=app", "App settings"),
                           ("/settings", "App settings"), ("/?c=nope", "Most recent"),
                           ("/?c=nope&view=settings", "Most recent"),
                           ("/?c=campaign-1&view=log", "Every order is checked in the game after it runs."),
                           ("/?c=nope&view=log", "Most recent"), ("/?view=log", "Most recent")):
            status, body = self._get(path)
            self.assertEqual(status, 200, path)
            self.assertIn(text, body, path)

    def test_token_checked(self):
        status, _ = self._prefs("token=wrong&c=campaign-1&autonomy=2")
        self.assertEqual(status, 403)
        self.assertEqual(self.prefs_calls, [])

    def test_unknown_or_missing_campaign_rejected(self):
        for body in ("c=nope&autonomy=2", "autonomy=2", "c=&autonomy=2"):
            for autosave in (False, True):
                status, _ = self._prefs(f"token={self.token}&{body}", autosave)
                self.assertEqual(status, 400, body)
        self.assertEqual(self.prefs_calls, [])

    def test_reserve_under_the_minimum_saves_as_the_minimum(self):
        status, body = self._prefs(f"token={self.token}&c=campaign-1&reserve_floor=900")
        self.assertEqual(status, 200)
        self.assertEqual(self.prefs_calls, [("campaign-1", {"reserve_floor": 1500})])
        self.assertIn("Saved.", body)
        status, _ = self._prefs(f"token={self.token}&c=campaign-1&reserve_floor=lots")
        self.assertEqual(status, 400)

    def test_only_present_fields_are_passed(self):
        self._prefs(f"token={self.token}&c=campaign-1&autonomy=4", autosave=True)
        self._prefs(f"token={self.token}&c=campaign-1&cap_buildings=on", autosave=True)  # no caps_present: ignored
        self._prefs(f"token={self.token}&c=campaign-1&caps_present=1&cap_buildings=on&cap_recruit=on", autosave=True)
        self._prefs(f"token={self.token}&c=campaign-1&diplo_present=1&diplo_peace=on&diplo_war=on", autosave=True)
        self._prefs(f"token={self.token}&c=campaign-1&stance=hold&autonomy=9", autosave=True)
        self.assertEqual([c for _, c in self.prefs_calls], [
            {"autonomy": 4},
            {"capabilities": {"buildings": True, "skills": False, "taxes": False, "research": False, "stances": False,
                              "diplomacy": False}},
            {"diplomacy_orders": {"peace": True, "trade": False, "nap": False, "alliance": False, "war": True}},
            {"stance": "hold"}])

    def test_autosave_gets_204_and_a_plain_post_gets_the_page(self):
        status, body = self._prefs(f"token={self.token}&c=campaign-1&stance=economy", autosave=True)
        self.assertEqual((status, body), (204, ""))
        status, body = self._prefs(f"token={self.token}&c=campaign-1&stance=economy")
        self.assertEqual(status, 200)
        self.assertIn('id="cform"', body)

    def test_a_refused_save_is_shown(self):
        self.prefs_result = (False, "That campaign is not known to Alfred.")
        status, _ = self._prefs(f"token={self.token}&c=campaign-1&autonomy=2", autosave=True)
        self.assertEqual(status, 400)
        status, body = self._prefs(f"token={self.token}&c=campaign-1&autonomy=2")
        self.assertEqual(status, 400)
        self.assertIn("That campaign is not known to Alfred.", body)

    def test_cheats_need_cheats_confirmed(self):
        status, body = self._prefs(f"token={self.token}&c=campaign-1&cheats=off&cheats=on")
        self.assertEqual(status, 200)
        self.assertEqual(self.prefs_calls, [])
        self.assertIn("Turn on cheats for Yvresse?", body)
        self.assertIn('name="cheats_confirmed" value="1"', body)
        self.assertIn('name="cheats" value="on"', body)
        _, body = self._prefs(f"token={self.token}&c=campaign-1&cheats=on&gemini_key=SECRET-XYZ&stance=hold")
        self.assertNotIn("SECRET-XYZ", body)  # only settings fields are carried to the confirm page
        self.assertIn('name="stance" value="hold"', body)
        status, _ = self._prefs(f"token={self.token}&c=campaign-1&cheats=on", autosave=True)
        self.assertEqual(status, 400)
        self.assertEqual(self.prefs_calls, [])
        self._prefs(f"token={self.token}&c=campaign-1&cheats=on&cheats_confirmed=1&confirmed=1")
        self._prefs(f"token={self.token}&c=campaign-1&cheats=off", autosave=True)
        self.assertEqual([c for _, c in self.prefs_calls], [{"cheats": True, "cheats_confirmed": True},
                                                            {"cheats": False}])

    def test_cheats_already_on_are_left_alone_by_a_plain_save(self):
        self.dashboard_data["campaigns"][0]["cheats"] = True
        status, _ = self._prefs(f"token={self.token}&c=campaign-1&cheats=off&cheats=on&stance=military")
        self.assertEqual(status, 200)
        self.assertEqual(self.prefs_calls, [("campaign-1", {"stance": "military"})])

    def test_reserve_only_server_still_saves_the_reserve(self):
        self.server.save_prefs_fn = None
        self._prefs(f"token={self.token}&c=campaign-1&reserve_floor=2600", autosave=True)
        self.assertEqual(self.reserve_calls, [("campaign-1", 2600)])
        status, _ = self._prefs(f"token={self.token}&c=campaign-1&autonomy=2", autosave=True)
        self.assertEqual(status, 400)
class FreshInstall(unittest.TestCase):
    def test_no_config_reaches_first_run(self):
        # load_model_config() reads a missing config as the old "claude" CLI path
        with tempfile.TemporaryDirectory() as home:
            data_dir = Path(home) / "data"
            with mock.patch.object(aigen, "_config_path", lambda: str(Path(home) / "alfred.local.json")), \
                 mock.patch.object(aigen, "ROOT", home), \
                 mock.patch.dict(os.environ, {"ALFRED_DATA_DIR": str(data_dir)}), \
                 mock.patch.multiple(aigen, STATE=str(Path(home) / "s.json"), CHAT_HISTORY=str(Path(home) / "c.json"),
                                     JOURNAL=str(Path(home) / "j.json"), PREFS=str(Path(home) / "p.json")), \
                 mock.patch.object(aigen, "game_running", return_value=None), \
                 mock.patch.object(aigen, "build_gate", return_value=("ok", "")):
                snap = aigen.dashboard_snapshot()
        self.assertEqual(snap["provider"], "claude")
        self.assertEqual(webui.view_for(snap), "new")
        body = webui._page(False, "Set your model and API key, then Save.", "t", dashboard=snap)
        self.assertIn("Welcome", body)
        self.assertNotIn("You're all set", body)

    def test_enter_in_app_settings_submits_save_not_forget(self):
        body = _render(_snap(), view="app")
        form = body[body.index('<form class="card" method="post" action="/setup"'):]
        first = form[form.index("<button"):]
        self.assertTrue(first.startswith('<button type="submit" class="sr-only"'), first[:80])
        self.assertLess(form.index("Save and test"), form.index("Forget key"))
class Pieces(unittest.TestCase):
    def test_crest_is_stable_and_from_sha256(self):
        import hashlib
        crest = webui.crest_for("wh_main_emp_middenland")
        self.assertEqual(crest, webui.crest_for("wh_main_emp_middenland"))
        # the in-game window's rule (tools/make_crests.py): i = int(sha256) % 18
        i = int(hashlib.sha256(b"wh_main_emp_middenland").hexdigest(), 16) % 18
        self.assertEqual(webui.CREST_COUNT, 18)
        self.assertEqual(crest["index"], i)
        self.assertEqual(crest["field"], webui.TINCTURES[i // 3][0])
        self.assertEqual(crest["ordinary"], ["chevron", "bend", "chief"][i % 3])
        self.assertGreater(len({webui.crest_for(f"f{i}")["field"] for i in range(40)}), 1)

    def test_warnline_cases(self):
        self.assertEqual(webui.warnline(900, 1500, -320), "Treasury is 600 below your reserve and losing 320 a turn. "
                                                          "Alfred won't spend until it recovers.")
        self.assertEqual(webui.warnline(900, 1500, 50),
                         "Treasury is 600 below your reserve. Alfred won't spend until it recovers.")
        self.assertEqual(webui.warnline(5000, 1500, -200), "Losing 200 a turn. Alfred keeps to your reserve.")
        self.assertEqual(webui.warnline(5000, 1500, 200), "")
        self.assertEqual(webui.warnline(None, 1500, 200), "")

    def test_ago(self):
        self.assertEqual(webui._ago(NOW - 5, NOW), "just now")
        self.assertEqual(webui._ago(NOW - 60, NOW), "1 min ago")
        self.assertEqual(webui._ago(NOW - 2 * 3600, NOW), "2 hours ago")
        self.assertEqual(webui._ago(NOW - 30 * 3600, NOW), "Yesterday")
        self.assertEqual(webui._ago(NOW - 3 * 86400, NOW), "3 days ago")
        self.assertEqual(webui._ago(NOW - 30 * 86400, NOW), webui._month_day(NOW - 30 * 86400))
class PageData(unittest.TestCase):
    """aigen side of the page (plan build steps 1 and 2): journal orders, needs, last_error,
    save only on a passed test, per-provider forget, the reserve."""

    RULES = {"buildings": {"levels": {"b_weave": {"name": "Weaving House"}, "b_bar": {"name": "Barracks"},
                                      "b_mine": {"name": "Mine"}}}, "locations": {"regions": {"r1": "Middenheim"}}}
    STATE = {"campaign_id": "cid", "turn": 4, "treasury": 5000,
             "characters": [{"cqi": 7, "name_display": "Emil", "points": 2}],
             "regions": [{"region": "r1", "public_order": 5, "slots": [
                 {"idx": 1, "building": "EMPTY", "kind": "secondary"}]}]}

    def test_journal_orders_keep_refused_and_settle_late(self):
        cmds = [{"id": "ok1", "kind": "building", "region": "r1", "slot_idx": 1, "building": "b_weave",
                 "cost": 900, "turns": 4},
                {"id": "no1", "kind": "building", "region": "r1", "slot_idx": 2, "building": "b_bar",
                 "cost": 500, "turns": 2},
                {"id": "wt1", "kind": "building", "region": "r1", "slot_idx": 3, "building": "b_mine",
                 "cost": 400, "turns": 3}]
        results = {"ok1": ("ok", ""), "no1": ("refused", "slot already building"), "wt1": ("unconfirmed", "")}
        dropped = [{"kind": "building", "label": "Mine in Middenheim", "reason": "under your reserve floor"},
                   {"kind": "building", "label": "Mine in Middenheim", "reason": "order already sent this turn"}]
        rows = aigen.order_rows(self.RULES, self.STATE, cmds, results, dropped)
        self.assertEqual([(r["place"], r["what"], r["status"]) for r in rows],
                         [("Middenheim", "Weaving House", "done"), ("Middenheim", "Barracks", "refused"),
                          ("Middenheim", "Mine", "pending"), ("Middenheim", "Mine", "refused")])
        self.assertEqual(rows[0]["cost"], 900)
        self.assertEqual(rows[0]["turns"], 4)
        self.assertEqual(rows[1]["why"], "slot already building")
        self.assertEqual(rows[3]["why"], "under your reserve floor")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(aigen, "JOURNAL", str(Path(d) / "j.json")):
            aigen.journal_record("cid", self.STATE, [cmds[0]], rows)
            aigen.journal_record("cid", self.STATE, [], rows[:1])  # a second chat the same turn merges
            row = aigen.load_journal("cid")[-1]
            self.assertEqual(len(row["orders"]), 4)
            self.assertEqual(row["issued"], [{"kind": "building", "what": "b_weave", "cost": 900}])
            aigen.journal_settle("cid", {"wt1": ("done", "")})
            self.assertEqual(aigen.load_journal("cid")[-1]["orders"][2]["status"], "done")

    def test_needs_max_three_and_skips_orders_in_flight(self):
        state = {"regions": [{"region": f"r{i}", "public_order": -40 if i == 0 else 5,
                              "slots": [{"idx": 1, "building": "EMPTY"}, {"idx": 2, "building": "EMPTY", "locked": True}]}
                             for i in range(3)],
                 "characters": [{"cqi": 1, "name_display": "Emil", "points": 1},
                                {"cqi": 2, "name_display": "Boris", "points": 3},
                                {"cqi": 3, "name_display": "Unknown", "points": "unknown"}]}
        found = aigen.needs(state, [], self.RULES)
        self.assertEqual([n["text"] for n in found[:4]], ["has an empty building slot"] * 3
                         + ["control is low, unrest is close"])
        self.assertIn({"who": "Boris", "text": "has 3 skill points to spend"}, found)
        self.assertNotIn("Unknown", [n["who"] for n in found])
        busy = [{"kind": "building", "region": "r0", "slot_idx": 1, "status": "pending"},
                {"kind": "building", "region": "r1", "slot_idx": 1, "status": "done"},
                {"kind": "building", "region": "r2", "slot_idx": 1, "status": "refused"},
                {"kind": "skill", "cqi": 1, "status": "done"}]
        found = aigen.needs(state, busy, self.RULES)
        self.assertEqual([n["who"] for n in found if "slot" in n["text"]], ["r2"])
        self.assertNotIn("Emil", [n["who"] for n in found])

    def test_snapshot_needs_capped_at_three_with_the_rest_behind(self):
        with tempfile.TemporaryDirectory() as d:
            paths = {name: str(Path(d) / fn) for name, fn in {"STATE": "s.json", "CHAT_HISTORY": "c.json",
                                                              "JOURNAL": "j.json", "PREFS": "p.json"}.items()}
            state = dict(self.STATE, faction="f", regions=[{"region": f"r{i}", "slots": [{"idx": 1, "building": "EMPTY"}]}
                                                           for i in range(5)])
            Path(paths["STATE"]).write_text(json.dumps(state))
            Path(paths["PREFS"]).write_text(json.dumps({"cid": {"reserve_floor": 3000}}))
            with mock.patch.multiple(aigen, **paths), \
                 mock.patch.object(aigen, "load_model_config", return_value={"provider": "ollama", "model": "m"}), \
                 mock.patch.object(aigen, "_stored_api_key", return_value=None), \
                 mock.patch.object(aigen, "_PROBE", None), \
                 mock.patch.object(aigen, "game_running", return_value=False), \
                 mock.patch.object(aigen, "build_gate", return_value=("ok", "")):
                snap = aigen.dashboard_snapshot("nope")  # unknown ?c= falls back to the newest
            sel = snap["selected"]
            self.assertEqual(sel["id"], "cid")
            self.assertEqual(len(sel["needs"]), 3)
            self.assertEqual(len(sel["needs_more"]), 3)  # 2 more slots + Emil's points
            self.assertEqual(sel["reserve"], 3000)
            self.assertEqual(sel["spendable"], 2000)
            self.assertIs(snap["game_running"], False)
            self.assertEqual(snap["keys_saved"], {"gemini": False, "anthropic": False})

    def test_error_kinds(self):
        import urllib.error
        def wrapped(code):
            try:
                try:
                    raise urllib.error.HTTPError("u", code, "m", {}, None)
                except urllib.error.HTTPError as e:
                    err = RuntimeError(f"model service returned HTTP {code}; no commands were issued")
                    err.status = code
                    raise err from e
            except RuntimeError as e:
                return e
        self.assertEqual(aigen._error_kind(wrapped(401)), "key")
        self.assertEqual(aigen._error_kind(wrapped(529)), "busy")
        self.assertEqual(aigen._error_kind(wrapped(429), "gemini"), "busy")
        off = RuntimeError("model service request failed (URLError); no commands were issued")
        self.assertEqual(aigen._error_kind(off, "ollama"), "ollama")
        self.assertEqual(aigen._error_kind(off, "anthropic"), "net")
        self.assertEqual(aigen._error_kind(ValueError("bad json")), "other")

    def test_last_error_clears_on_success(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(aigen, "STATUS_FILE", str(Path(d) / "st.json")):
            self.assertIsNone(aigen.last_error())
            aigen.note_provider(False, "key", "anthropic")
            self.assertEqual(aigen.last_error(), {"kind": "key", "provider": "anthropic"})
            aigen.note_provider(True)
            self.assertIsNone(aigen.last_error())
        with mock.patch.object(aigen, "STATUS_FILE", None):
            aigen.note_provider(False, "key")  # outside the app: never writes
            self.assertIsNone(aigen.last_error())

    def test_chat_call_records_last_error(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(aigen, "STATUS_FILE", str(Path(d) / "st.json")), \
             mock.patch.object(aigen, "_config_provider", return_value="gemini"), \
             mock.patch.object(aigen, "request_decision",
                               side_effect=RuntimeError("model service returned HTTP 429; no commands were issued")), \
             redirect_stdout(io.StringIO()):
            reply, decision, err = aigen._chat_call("p")
            self.assertIsNone(decision)
            self.assertEqual(aigen.last_error(), {"kind": "busy", "provider": "gemini"})

    def _setup_env(self, home):
        data_dir = Path(home) / "data"
        return (mock.patch.object(aigen, "_config_path", lambda: str(Path(home) / "alfred.local.json")),
                mock.patch.dict(os.environ, {"ALFRED_DATA_DIR": str(data_dir)}))

    def test_save_only_on_a_passed_test(self):
        with tempfile.TemporaryDirectory() as home:
            p1, p2 = self._setup_env(home)
            with p1, p2, mock.patch.object(aigen, "_PROBE", None):
                aigen.apply_setup_request({"provider": "gemini", "model": "gemini-3.5-flash-lite", "api_key": "OLD"})
                aigen._PROBE = (("gemini", "gemini-3.5-flash-lite"), True, "model check passed")
                cfg, cred = aigen._config_path(), aigen._credentials_path()
                before = (Path(cfg).read_bytes(), Path(cred).read_bytes(), aigen._PROBE)

                def failing():
                    aigen._PROBE_KIND = "key"
                    aigen._PROBE = (("anthropic", "claude-sonnet-5-5"), False, "rejected")
                    return False, "The model rejected the API key."
                with mock.patch.object(aigen, "test_model", side_effect=failing):
                    ok, kind, _ = aigen.save_setup({"provider": "anthropic", "model": "claude-sonnet-5-5",
                                                    "effort": "low", "api_key": "BAD"})
                self.assertEqual((ok, kind), (False, "key"))
                self.assertEqual((Path(cfg).read_bytes(), Path(cred).read_bytes(), aigen._PROBE), before)
                self.assertIsNone(aigen._stored_api_key("anthropic"))
                with mock.patch.object(aigen, "test_model", return_value=(True, "model check passed")):
                    ok, kind, _ = aigen.save_setup({"provider": "anthropic", "model": "claude-sonnet-5-5",
                                                    "effort": "low", "api_key": "GOOD"})
                self.assertTrue(ok)
                self.assertEqual(aigen._stored_api_key("anthropic"), "GOOD")
                self.assertEqual(aigen._stored_api_key("gemini"), "OLD")

    def test_first_failed_setup_leaves_no_files(self):
        with tempfile.TemporaryDirectory() as home:
            p1, p2 = self._setup_env(home)
            with p1, p2, mock.patch.object(aigen, "_PROBE", None), \
                 mock.patch.object(aigen, "test_model", return_value=(False, "no")):
                ok, kind, _ = aigen.save_setup({"provider": "gemini", "model": "gemini-3.5-flash-lite", "api_key": "X"})
                self.assertFalse(ok)
                self.assertFalse(os.path.exists(aigen._config_path()))
                self.assertFalse(os.path.exists(aigen._credentials_path()))

    def test_forgetting_the_unused_key_keeps_the_probe(self):
        with tempfile.TemporaryDirectory() as home:
            p1, p2 = self._setup_env(home)
            with p1, p2, mock.patch.object(aigen, "_PROBE", None):
                aigen.apply_setup_request({"provider": "anthropic", "model": "claude-sonnet-5-5", "api_key": "C"})
                aigen._PROBE = (("anthropic", "claude-sonnet-5-5"), True, "ok")
                aigen.forget_api_key("gemini")
                self.assertIsNotNone(aigen._PROBE)
                aigen.forget_api_key("anthropic")
                self.assertIsNone(aigen._PROBE)

    def test_forget_one_provider_keeps_the_other(self):
        with tempfile.TemporaryDirectory() as home:
            p1, p2 = self._setup_env(home)
            with p1, p2, mock.patch.object(aigen, "_PROBE", None):
                aigen.apply_setup_request({"provider": "gemini", "model": "gemini-3.5-flash-lite", "api_key": "G"})
                aigen.apply_setup_request({"provider": "anthropic", "model": "claude-sonnet-5-5", "api_key": "C"})
                aigen.forget_api_key("anthropic")
                self.assertIsNone(aigen._stored_api_key("anthropic"))
                self.assertEqual(aigen._stored_api_key("gemini"), "G")

    def test_save_reserve_clamps(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(aigen, "PREFS", str(Path(d) / "p.json")):
            self.assertEqual(aigen.save_reserve("cid", 900), 1500)
            self.assertEqual(aigen.save_reserve("cid", 4200), 4200)
            self.assertEqual(aigen.load_prefs("cid")["reserve_floor"], 4200)


def stat_mode_bits(path):
    import stat
    return stat.S_IMODE(os.stat(path).st_mode)


class SameSaves(unittest.TestCase):
    def test_two_saves_with_the_same_name_turn_and_day_are_told_apart(self):
        # 11-30: his two Eataine saves both read "Eataine, turn 1"
        a = {"id": "a", "name": "Eataine", "turn": 1, "last_seen": NOW - 90000}
        b = {"id": "b", "name": "Eataine", "turn": 1, "last_seen": NOW - 99000}
        c = {"id": "c", "name": "Yvresse", "turn": 13, "last_seen": NOW - 99000}
        allc = [a, b, c]
        wa, wb = webui._card_when(a, allc, NOW), webui._card_when(b, allc, NOW)
        self.assertNotEqual(wa, wb)
        self.assertEqual(wa, webui._month_day(a["last_seen"], with_time=True))
        self.assertEqual(webui._card_when(c, allc, NOW), "Yesterday")

def _log_snap(**kw):
    snap = _snap()
    sel = snap["selected"]
    sel["turn"] = 14
    sel["caps"] = {**sel["caps"], "diplomacy": True}
    sel["order_log"] = [
        {"turn": 12, "orders": [
            {"kind": "tax", "place": "Kreutzhofen", "what": "Tax exemption", "status": "unconfirmed", "at": 1_700_000_000},
            {"kind": "skill", "place": "Boris", "what": "Route Marcher", "status": "weird"},
            {"kind": "building", "place": "Weismund", "what": "Temple of Ulric", "status": "done"},
            {"kind": "skill", "place": "Boris", "what": "Wolf-kin", "status": "done"}]},
        {"turn": 14, "orders": [
            {"kind": "building", "place": "Middenheim", "what": "Weaving House", "status": "done", "cost": 900,
             "turns": 4, "at": 1_700_000_000},
            {"kind": "building", "place": "Carroburg", "what": "Barracks", "status": "pending"},
            {"kind": "diplomacy", "place": "Clan Gnaw", "what": "Peace treaty", "status": "pending",
             "why": "Needs your yes"}]},
        {"turn": 13, "orders": [
            {"kind": "tax", "place": "Middenland province", "what": "Tax exemption", "status": "done", "auto": True},
            {"kind": "building", "place": "Middenheim", "what": "Gunnery School", "status": "refused",
             "why": "not enough gold above your reserve"},
            {"kind": "building", "place": "Talabheim", "what": "Old Pending", "status": "pending"}]},
        {"turn": 11, "orders": []}]
    sel.update(kw)
    return snap


class OrdersLog(unittest.TestCase):
    """The Orders page (contract docs/plans/2026-11-30-order-log-contract.md, Page)."""

    def test_page_and_turns_newest_first_two_open(self):
        body = _render(_log_snap(), view="log")
        for text in ('<h2 id="olog-h" tabindex="-1">Orders</h2>', "Every order is checked in the game after it runs.",
                     "4 applied", "1 refused", "2 not confirmed", "2 pending", "1 needs your yes", "10 orders"):
            self.assertIn(text, body)
        i14, i13, i12 = (body.index(f"<b>Turn {t}</b>") for t in (14, 13, 12))
        self.assertLess(i14, i13)
        self.assertLess(i13, i12)
        self.assertNotIn("Turn 11", body)  # a turn with no rows is not drawn
        self.assertEqual(body.count('<details class="card types" open>'), 2)
        self.assertEqual(body.count('<details class="card types">'), 1)
        self.assertLess(body.index("Weaving House"), body.index("Barracks"), "rows in the order sent")
        # per-turn words as mocked: the current turn says queued or learned, past turns say done
        self.assertIn('<b>Turn 14</b><span class="sumline"><span class="chip ok">1 queued</span>', body)
        self.assertIn('<b>Turn 12</b><span class="sumline"><span class="chip ok">2 done</span>', body)
        self.assertNotIn("learned", body)
        self.assertNotIn("data-poll", body)

    def test_three_tabs_with_aria_current(self):
        snap = _log_snap()
        for view, cur in ((None, 'href="/?c=c-mid"'), ("log", 'href="/?c=c-mid&amp;view=log"'),
                          ("settings", 'href="/?c=c-mid&amp;view=settings"')):
            body = _render(snap, view=view)
            self.assertEqual(body.count('class="tab"'), 3, view)
            self.assertEqual(body.split("<body")[1].count('aria-current="page"'), 1, view)
            self.assertIn(f'<a class="tab" {cur} aria-current="page">', body)
            self.assertLess(body.index(">Home</a>"), body.index(">Orders</a>"))
            self.assertLess(body.index(">Orders</a>"), body.index(">Settings</a>"))

    def test_every_status_draws_its_chip(self):
        cases = {"done": ("chip ok", "Queued"), "refused": ("chip no", "Refused"),
                 "pending": ("chip wait", "Pending"), "unconfirmed": ("chip gold", "Not confirmed"),
                 "settled": ("chip gold", "Not confirmed"), None: ("chip gold", "Not confirmed"),
                 "": ("chip gold", "Not confirmed")}
        for st, (cls, word) in cases.items():
            row = {"kind": "building", "place": "Carroburg", "what": "Barracks", "status": st, "cost": 500, "turns": 2}
            for view in (None, "log"):
                snap = _snap()
                snap["selected"]["orders"] = [row]
                snap["selected"].pop("order_log", None)
                body = _render(snap, view=view)
                self.assertIn(f'<span class="{cls}">', body, (st, view))
                self.assertIn(word + "</span>", body, (st, view))
                part = body[body.index('id="ord-h"' if view is None else 'id="olog-h"'):].split("Setup:")[0].split("</main>")[0]
                if st != "done":
                    self.assertNotIn('<span class="chip ok">', part, (st, view))
                    self.assertNotIn("1 queued", body, (st, view))
                    self.assertNotIn("applied", body, (st, view))
            if cls == "chip gold":
                self.assertIn("Carroburg · The game did not show the change", body, st)
        snap = _snap()
        snap["selected"]["orders"] = [{"kind": "building", "place": "Carroburg", "what": "Barracks", "status": "pending",
                                       "why": "Needs your yes"}]
        for view in (None, "log"):
            body = _render(snap, view=view)
            self.assertIn("Needs your yes</span>", body)
            self.assertIn('<span class="chip wait"><svg class="ico" aria-hidden="true" focusable="false"><use '
                          'href="#i-bubble"/></svg>Needs your yes</span>', body)
        snap["selected"]["orders"][0].update(status="unconfirmed", why="the slot stayed empty")
        self.assertIn("Carroburg · The slot stayed empty", _render(snap, view="log"))

    def test_home_more_summary_fails_closed(self):
        snap = _snap()
        snap["selected"]["orders"] = [{"kind": "skill", "what": "x", "status": "refused"}] * 5 + \
            [{"kind": "skill", "what": "y", "status": "mystery"}, {"kind": "skill", "what": "z", "status": "unconfirmed"}]
        body = _render(snap)
        self.assertIn("2 skill points not confirmed.", body)
        self.assertIn("2 not confirmed", body)
        self.assertNotIn("learned", body)

    def test_auto_chip_and_time(self):
        body = _render(_log_snap(), view="log")
        self.assertIn('<b>Tax exemption</b> <span class="chip ghost">Auto</span>', body)
        self.assertEqual(body.count('<span class="chip ghost">Auto</span>'), 1)
        hhmm = time.strftime("%H:%M", time.localtime(1_700_000_000))
        self.assertIn(f"Middenheim · 900 gold · 4 turns · {hhmm}", body)
        self.assertIn(f"Kreutzhofen · The game did not show the change · {hhmm}", body)
        self.assertEqual(body.count(f" · {hhmm}<"), 2)  # only the rows that carry "at"
        self.assertNotIn(hhmm, _render(_log_snap()).split("Since your last End Turn")[1])  # home rows show no time

    def test_effective_orders_only_on_the_current_turn(self):
        snap = _log_snap(caps={"buildings": False, "skills": True})
        body = _render(snap, view="log")
        self.assertIn("Carroburg · Buildings: off in Settings", body)  # turn 14 = current
        self.assertNotIn("Talabheim · Buildings", body)  # turn 13: what happened then
        self.assertIn("<b>Old Pending</b><small>Talabheim</small></span><span class=\"chip wait\">", body)

    def test_fallback_without_order_log(self):
        snap = _snap()
        body = _render(snap, view="log")
        self.assertIn("<b>Turn 1</b>", body)
        self.assertEqual(body.count("<details class=\"card types\" open>"), 1)
        for text in ("Weaving House", "Battle Howl", "Barracks", "3 orders", "1 applied"):
            self.assertIn(text, body)

    def test_empty_state(self):
        for log in ([], [{"turn": 3, "orders": []}]):
            body = _render(_log_snap(order_log=log), view="log")
            self.assertIn("<b>No orders yet.</b> Ask Alfred in the game.", body)
            self.assertNotIn('id="ofilter"', body)
            self.assertNotIn("<details", body)

    def test_filter_markup_and_no_script_dependence(self):
        body = _render(_log_snap(), view="log")
        self.assertIn('<fieldset class="chips" id="ofilter" hidden><legend class="sr-only">Show orders</legend>', body)
        for v, n in (("all", "All"), ("refused", "Refused"), ("unconfirmed", "Not confirmed")):
            self.assertRegex(body, f'<label class="chipr"><input type="radio" name="ofilter" value="{v}"( checked)?>'
                                   f'<span class="chipr-body">{n}</span></label>')
        self.assertIn('<p class="muted" id="ocount" role="status">10 orders</p>', body)
        # every row is in the markup and none is hidden: scripts only narrow it
        self.assertEqual(body.count('<li class="row" data-k='), 10)
        main = body.split('<main class="body">')[1].split("</main>")[0]
        self.assertNotIn("<li class=\"row\" hidden", main)
        for k in ("done", "refused", "pending", "ask", "unconfirmed"):
            self.assertIn(f'data-k="{k}"', main)

    def test_no_em_dash(self):
        for snap in (_log_snap(), _log_snap(order_log=[]), _snap()):
            self.assertNotIn("—", _render(snap, view="log"))

    def test_escaping(self):
        bad = "<script>alert(1)</script>"
        snap = _log_snap(order_log=[{"turn": 14, "orders": [
            {"kind": "building", "place": bad, "what": bad, "status": "refused", "why": bad},
            {"kind": "building", "place": bad, "what": bad, "status": "unconfirmed", "why": bad}]}])
        for view in ("log", None):
            snap["selected"]["orders"] = snap["selected"]["order_log"][0]["orders"]
            body = _render(snap, view=view)
            self.assertNotIn(bad, body.split('<main class="body">')[1].split("</main>")[0], view)
            self.assertIn("&lt;script&gt;", body)

    def test_pending_building_shows_cost_and_a_bad_time_never_crashes(self):
        snap = _log_snap(order_log=[{"turn": 14, "orders": [
            {"kind": "building", "place": "Carroburg", "what": "Barracks", "status": "pending", "cost": 2400,
             "turns": 3, "at": 1e300},
            {"kind": "building", "place": "Middenheim", "what": "Smithy", "status": "done", "cost": 900,
             "turns": 4, "at": float("nan")}]}])
        body = _render(snap, view="log")
        self.assertIn("<small>Carroburg · 2,400 gold · 3 turns</small>", body)
        self.assertIn("<small>Middenheim · 900 gold · 4 turns</small>", body)

    def test_diplomacy_not_built_shows_as_coming_soon(self):
        snap = _snap()
        snap["selected"]["coming"] = ["recruit", "diplomacy"]
        snap["selected"]["caps"] = dict(snap["selected"].get("caps") or {}, diplomacy=True)
        body = _render(snap, view="settings")
        self.assertIn('id="diplomacy-soon">Coming soon', body)
        self.assertNotIn('name="cap_diplomacy"', body)
        self.assertNotIn('name="diplo_war"', body)
        self.assertNotIn(("diplomacy", "Diplomacy"), webui.types_on(snap["selected"]))

    def test_home_card_links_to_all_orders(self):
        for orders in (None, []):
            snap = _snap()
            if orders is not None:
                snap["selected"]["orders"] = orders
            self.assertIn('<a class="more" href="/?c=c-mid&amp;view=log">All orders', _render(snap))

    def test_unknown_campaign_log_falls_back_to_browse(self):
        self.assertIn("Most recent", _render(_snap(selected=None, start="browse"), view="log"))


if __name__ == "__main__":
    unittest.main()
