import http.server
import io
import json
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from auto_router_pool import headroom

REMOTE = "http://192.0.2.10:8687"
LOCAL = ["http://127.0.0.1:8687", "http://127.0.0.1:8688", "http://127.0.0.1:8689"]

DYNAMIC = f"""http:
  routers:
    litellm:
      rule: "PathPrefix(`/`)"
      entryPoints:
        - web
      service: litellm
    headroom:
      rule: "PathPrefix(`/`)"
      entryPoints:
        - headroom
      service: headroom

  services:
    litellm:
      loadBalancer:
        passHostHeader: true
        healthCheck:
          # comment that must survive
          path: /health/liveliness
          interval: 10s
        servers:
          - url: "http://127.0.0.1:4001"
          - url: "http://127.0.0.1:4002"
    headroom:
      loadBalancer:
        passHostHeader: true
        healthCheck:
          path: /health
          interval: 10s
          timeout: 8s
        servers:
          - url: "{LOCAL[0]}"
          - url: "{LOCAL[1]}"
          - url: "{LOCAL[2]}"
          - url: "{REMOTE}"

  serversTransports:
    litellm:
      forwardingTimeouts:
        idleConnTimeout: 300s
"""

STATIC = """entryPoints:
  web:
    address: "127.0.0.1:4000"
  headroom:
    # comment
    address: "172.21.0.1:8787"
"""


def healthy(version="0.43.1"):
    return {"status": 200, "body": {"status": "healthy", "ready": True, "version": version}, "error": None}


DOWN = {"status": None, "body": None, "error": "ConnectionRefusedError"}


def fetcher(answers, default=None):
    def fetch(url, _path="/health"):
        return answers.get(url, default or healthy())
    return fetch


def log_line(backend, router="headroom@file"):
    return (f'172.24.0.6 - - [20/Dec/2026:09:22:47 +0000] "POST /v1/compress HTTP/1.1" 200 96877 "-" "-" '
            f'302366 "{router}" "{backend}" 143ms')


class InventoryTest(unittest.TestCase):
    def test_reads_only_the_named_service(self):
        self.assertEqual(headroom.servers(DYNAMIC, "headroom"), LOCAL + [REMOTE])
        self.assertEqual(headroom.servers(DYNAMIC, "litellm"), ["http://127.0.0.1:4001", "http://127.0.0.1:4002"])
        self.assertEqual(headroom.health_check_path(DYNAMIC, "headroom"), "/health")
        self.assertEqual(headroom.health_check_path(DYNAMIC, "litellm"), "/health/liveliness")
        self.assertEqual(headroom.servers(DYNAMIC, "missing"), [])

    def test_reads_compact_same_indent_sequence(self):
        """A `- url:` sequence at the same indent as the `servers:` key is read."""
        compact = f"""http:
  services:
    headroom:
      loadBalancer:
        servers:
        - url: "{LOCAL[0]}"
        - url: "{LOCAL[1]}"
        - url: "{REMOTE}"
"""
        self.assertEqual(headroom.servers(compact, "headroom"), [LOCAL[0], LOCAL[1], REMOTE])
        self.assertEqual(headroom.server_lines(compact, "headroom")[0][0], 5)
        self.assertEqual(headroom.server_lines(compact, "headroom")[-1][0], 7)

    def test_strips_inline_comment_from_server_url(self):
        """A comment after the closing quote is not part of the URL, and the quotes are removed."""
        commented = f"""http:
  services:
    headroom:
      loadBalancer:
        servers:
          - url: "{LOCAL[0]}"  # old loopback
          - url: '{LOCAL[1]}' # single quoted
          - url: {LOCAL[2]}   # bare
          - url: "{REMOTE}"
"""
        self.assertEqual(headroom.servers(commented, "headroom"), LOCAL + [REMOTE])
        self.assertEqual(headroom.check(commented, "headroom", None, fetch=fetcher({}))["rollback_servers"], LOCAL)

    def test_hash_inside_quotes_or_without_space_is_not_a_comment(self):
        """YAML starts a comment at `#` preceded by whitespace and outside quotes."""
        text = f"""http:
  services:
    headroom:
      loadBalancer:
        servers:
          - url: "{LOCAL[0]}/a # b"
          - url: {LOCAL[1]}/page#frag
"""
        self.assertEqual(headroom.servers(text, "headroom"), [f"{LOCAL[0]}/a # b", f"{LOCAL[1]}/page#frag"])

    def test_comment_after_the_servers_key_keeps_the_list_attached(self):
        text = f"""http:
  services:
    headroom:
      loadBalancer:
        servers:  # the list
        - url: "{LOCAL[0]}"
"""
        self.assertEqual(headroom.servers(text, "headroom"), [LOCAL[0]])


    def test_entrypoint_comes_from_static_config(self):
        self.assertEqual(headroom.entrypoint_url(STATIC, "headroom"), "http://172.21.0.1:8787")
        self.assertEqual(headroom.entrypoint_url(':\n', "headroom"), None)
        self.assertEqual(headroom.entrypoint_url('entryPoints:\n  x:\n    address: ":80"\n', "x"),
                         "http://127.0.0.1:80")

    def test_loopback_is_structural(self):
        self.assertTrue(headroom.is_loopback("http://127.0.0.1:8687"))
        self.assertTrue(headroom.is_loopback("http://localhost:1"))
        self.assertTrue(headroom.is_loopback("http://[::1]:1"))
        self.assertFalse(headroom.is_loopback(REMOTE))
        self.assertFalse(headroom.is_loopback("http://headroom:8787"))


class SetServersTest(unittest.TestCase):
    def test_rollback_keeps_everything_but_the_server_lines(self):
        rolled = headroom.set_servers(DYNAMIC, "headroom", LOCAL)
        self.assertEqual(headroom.servers(rolled, "headroom"), LOCAL)
        self.assertNotIn(REMOTE, rolled)
        # The other service, comments and trailing blocks are untouched.
        self.assertEqual(headroom.servers(rolled, "litellm"), headroom.servers(DYNAMIC, "litellm"))
        self.assertIn("# comment that must survive", rolled)
        self.assertEqual(rolled, DYNAMIC.replace(f'          - url: "{REMOTE}"\n', ""))

    def test_adding_back_restores_the_balanced_file(self):
        rolled = headroom.set_servers(DYNAMIC, "headroom", LOCAL)
        self.assertEqual(headroom.set_servers(rolled, "headroom", LOCAL + [REMOTE]), DYNAMIC)

    def test_refuses_what_it_cannot_rewrite_safely(self):
        with self.assertRaises(ValueError):
            headroom.set_servers(DYNAMIC, "headroom", [])
        with self.assertRaises(ValueError):
            headroom.set_servers(DYNAMIC, "missing", LOCAL)
        split = DYNAMIC.replace(f'          - url: "{LOCAL[2]}"\n',
                                f'          weight: 1\n          - url: "{LOCAL[2]}"\n')
        with self.assertRaises(ValueError):
            headroom.set_servers(split, "headroom", LOCAL)

    def test_a_kept_server_keeps_its_own_line_and_comment(self):
        text = DYNAMIC.replace(f'- url: "{LOCAL[0]}"', f'- url: {LOCAL[0]}  # local replica')
        text = text.replace(f'- url: "{REMOTE}"', f'- url: "{REMOTE}"  # remote replica')
        rolled = headroom.set_servers(text, "headroom", LOCAL)
        self.assertIn(f"- url: {LOCAL[0]}  # local replica\n", rolled)
        # The comment of a removed server leaves with it.
        self.assertNotIn("remote replica", rolled)
        # Re-applying the same list is a no-op, so no write happens.
        self.assertEqual(headroom.set_servers(text, "headroom", LOCAL + [REMOTE]), text)

    def test_refuses_an_item_whose_dash_is_on_its_own_line(self):
        """Rewriting `url:` as `- url:` under a bare `-` would nest the list one level deeper."""
        text = f"""http:
  services:
    headroom:
      loadBalancer:
        servers:
          -
            url: "{LOCAL[0]}"
"""
        with self.assertRaises(ValueError):
            headroom.set_servers(text, "headroom", [LOCAL[0]])

    def test_crlf_file_keeps_crlf_on_kept_and_added_lines(self):
        crlf = DYNAMIC.replace("\n", "\r\n")
        rolled = headroom.set_servers(crlf, "headroom", LOCAL)
        self.assertEqual(rolled, DYNAMIC.replace(f'          - url: "{REMOTE}"\n', "").replace("\n", "\r\n"))
        added = headroom.set_servers(rolled, "headroom", LOCAL + [REMOTE])
        self.assertEqual(added, crlf)
        self.assertNotIn("\n", added.replace("\r\n", ""))

    def test_two_backups_in_the_same_second_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dynamic.yml"
            path.write_text("first")
            now = headroom.datetime(2026, 12, 28, 1, 2, 3, tzinfo=headroom.timezone.utc)
            one = headroom.write(path, "second", now=now)
            two = headroom.write(path, "third", now=now)
            self.assertNotEqual(one, two)
            self.assertEqual(one.read_text(), "first")
            self.assertEqual(two.read_text(), "second")
            self.assertEqual(path.read_text(), "third")

    def test_write_through_a_symlink_keeps_the_link(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "real-dynamic.yml"
            target.write_text("first")
            link = Path(directory) / "dynamic.yml"
            link.symlink_to(target)
            backup = headroom.write(link, "second")
            self.assertTrue(link.is_symlink())
            self.assertEqual(target.read_text(), "second")
            self.assertEqual(link.read_text(), "second")
            self.assertEqual(backup.read_text(), "first")
            self.assertEqual(backup.parent, target.parent)

    def test_an_added_server_must_answer_first(self):
        plan = headroom.plan_servers(headroom.set_servers(DYNAMIC, "headroom", LOCAL), "headroom",
                                     LOCAL + [REMOTE], fetch=fetcher({REMOTE: DOWN}))
        self.assertEqual(plan["added"], [REMOTE])
        self.assertEqual(plan["refused"], [REMOTE])

    def test_removing_a_dead_server_is_never_blocked(self):
        plan = headroom.plan_servers(DYNAMIC, "headroom", LOCAL, fetch=fetcher({REMOTE: DOWN}))
        self.assertEqual(plan["removed"], [REMOTE])
        self.assertEqual(plan["refused"], [])


class CheckTest(unittest.TestCase):
    def test_all_healthy_and_balanced(self):
        lines = [log_line(url) for url in LOCAL + [REMOTE] for _ in range(25)]
        lines.append(log_line("http://127.0.0.1:4001", router="litellm@file"))
        report = headroom.check(DYNAMIC, "headroom", "http://172.21.0.1:8787", fetch=fetcher({}),
                                access_lines=lines)
        self.assertTrue(report["ok"], report["problems"])
        self.assertEqual(report["split"]["requests"], 100)
        self.assertEqual(report["split"]["by_backend"][REMOTE], 25)
        self.assertEqual(report["hosts"], ["127.0.0.1", "192.0.2.10"])
        self.assertEqual(report["rollback_servers"], LOCAL)

    def test_unhealthy_instance_and_version_drift_are_problems(self):
        report = headroom.check(DYNAMIC, "headroom", "http://172.21.0.1:8787",
                                fetch=fetcher({REMOTE: DOWN, LOCAL[0]: healthy("0.44.0")}))
        self.assertFalse(report["ok"])
        self.assertIn(f"server_unhealthy:{REMOTE}", report["problems"])
        self.assertIn("version_mismatch", report["problems"])

    def test_listed_but_idle_instance_is_not_balanced(self):
        lines = [log_line(url) for url in LOCAL for _ in range(headroom.IDLE_EVIDENCE)]
        report = headroom.check(DYNAMIC, "headroom", "http://172.21.0.1:8787", fetch=fetcher({}),
                                access_lines=lines)
        self.assertEqual(report["problems"], [f"server_without_traffic:{REMOTE}"])

    def test_thin_log_does_not_accuse_an_instance(self):
        report = headroom.check(DYNAMIC, "headroom", "http://172.21.0.1:8787", fetch=fetcher({}),
                                access_lines=[log_line(LOCAL[0])])
        self.assertTrue(report["ok"])

    def test_missing_health_check_means_no_ejection(self):
        text = DYNAMIC.replace("          path: /health\n", "")
        report = headroom.check(text, "headroom", "http://172.21.0.1:8787", fetch=fetcher({}))
        self.assertIn("no_health_check", report["problems"])

    def test_unknown_entrypoint_is_reported(self):
        report = headroom.check(DYNAMIC, "headroom", None, fetch=fetcher({}))
        self.assertIn("entrypoint_unknown", report["problems"])

    def test_non_object_health_body_is_unhealthy_not_a_crash(self):
        """A health endpoint returning a string/array/null body is coerced to None."""
        non_dict = {"status": 200, "body": "ok", "error": None}
        report = headroom.check(DYNAMIC, "headroom", "http://172.21.0.1:8787",
                                fetch=fetcher({REMOTE: non_dict}))
        self.assertFalse(report["ok"])
        self.assertIn(f"server_unhealthy:{REMOTE}", report["problems"])
        self.assertFalse(headroom._healthy(non_dict))

    def test_non_string_version_is_reported_not_a_crash(self):
        for version in (["0.43.1"], {"v": 1}, 43):
            with self.subTest(version=version):
                body = {"status": 200, "body": {"status": "healthy", "ready": True, "version": version},
                        "error": None}
                report = headroom.check(DYNAMIC, "headroom", "http://172.21.0.1:8787",
                                        fetch=fetcher({LOCAL[0]: body}))
                self.assertIn("version_mismatch", report["problems"])
                self.assertIsNone(report["servers"][0]["version"])
                json.dumps(report)

    def test_null_body_is_unhealthy(self):
        report = headroom.check(DYNAMIC, "headroom", "http://172.21.0.1:8787",
                                fetch=fetcher({REMOTE: {"status": 200, "body": None, "error": None}}))
        self.assertFalse(report["ok"])
        self.assertFalse(headroom._healthy({"status": 200, "body": None, "error": None}))



class CliTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.dynamic = self.root / "dynamic.yml"
        self.dynamic.write_text(DYNAMIC)
        (self.root / "traefik.yml").write_text(STATIC)

    def tearDown(self):
        self.directory.cleanup()

    def args(self, **overrides):
        values = dict(traefik_dynamic=str(self.dynamic), headroom_service="headroom", headroom_entrypoint=None,
                      headroom_servers=None, headroom_access_log=None, headroom_settle=0.0, apply=False)
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_rollback_apply_backs_up_writes_and_reads_back(self):
        output = io.StringIO()
        with mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(output):
            code = headroom.run(self.args(headroom_servers=",".join(LOCAL), apply=True))
        self.assertEqual(code, 0)
        self.assertEqual(headroom.servers(self.dynamic.read_text(), "headroom"), LOCAL)
        backups = list(self.root.glob("dynamic.yml.bak-headroom-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(), DYNAMIC)
        self.assertIn('"readback": true', output.getvalue())
        self.assertIn('"entrypoint"', output.getvalue())

    def test_preview_writes_nothing(self):
        with mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(io.StringIO()):
            code = headroom.run(self.args(headroom_servers=",".join(LOCAL)))
        self.assertEqual(code, 0)
        self.assertEqual(self.dynamic.read_text(), DYNAMIC)
        self.assertEqual(list(self.root.glob("*.bak-headroom-*")), [])

    def test_unhealthy_addition_is_refused_without_writing(self):
        self.dynamic.write_text(headroom.set_servers(DYNAMIC, "headroom", LOCAL))
        before = self.dynamic.read_text()
        with mock.patch.object(headroom, "fetch_health", fetcher({REMOTE: DOWN})), redirect_stdout(io.StringIO()):
            code = headroom.run(self.args(headroom_servers=",".join(LOCAL + [REMOTE]), apply=True))
        self.assertEqual(code, 1)
        self.assertEqual(self.dynamic.read_text(), before)

    def test_check_derives_entrypoint_and_reads_access_log(self):
        log = self.root / "access.log"
        log.write_text("\n".join(log_line(url) for url in LOCAL + [REMOTE] for _ in range(30)))
        output = io.StringIO()
        with mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(output):
            code = headroom.run(self.args(headroom_access_log=str(log)))
        self.assertEqual(code, 0)
        report = json.loads(output.getvalue())["headroom"]
        self.assertEqual(report["entrypoint"]["url"], "http://172.21.0.1:8787")
        self.assertEqual(report["split"]["by_backend"][REMOTE], 30)

    def test_missing_inventory_is_an_explicit_error(self):
        output = io.StringIO()
        with mock.patch.dict("os.environ", {}, clear=True), redirect_stdout(output):
            code = headroom.run(self.args(traefik_dynamic=None))
        self.assertEqual(code, 1)
        self.assertIn("HEADROOM_TRAEFIK_DYNAMIC", output.getvalue())

    def test_cli_flag_routes_without_master_key(self):
        from auto_router_pool import cli

        args = cli.parse_args(["--headroom-check", "--traefik-dynamic", str(self.dynamic)])
        with mock.patch.dict("os.environ", {}, clear=True), \
                mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(io.StringIO()):
            self.assertEqual(cli.run(args), 0)

    def test_apply_creates_a_missing_state_directory_for_the_lock(self):
        from auto_router_pool import cli

        home = self.root / "not" / "yet" / "state"
        args = cli.parse_args(["--headroom-servers", ",".join(LOCAL), "--apply", "--headroom-settle", "0",
                               "--traefik-dynamic", str(self.dynamic), "--home", str(home)])
        output = io.StringIO()
        with mock.patch.dict("os.environ", {}, clear=True), \
                mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(output):
            code = cli.run(args)
        self.assertEqual(code, 0, output.getvalue())
        self.assertTrue((home / "auto-pool-refresh.lock").exists())
        self.assertEqual(headroom.servers(self.dynamic.read_text(), "headroom"), LOCAL)

    def test_a_held_refresh_lock_skips_the_apply_without_writing(self):
        import fcntl

        from auto_router_pool import cli

        args = cli.parse_args(["--headroom-servers", ",".join(LOCAL), "--apply", "--headroom-settle", "0",
                               "--traefik-dynamic", str(self.dynamic), "--home", str(self.root)])
        lock = self.root / "auto-pool-refresh.lock"
        lock.touch()
        output = io.StringIO()
        with lock.open("r") as held, mock.patch.dict("os.environ", {}, clear=True), \
                mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(output):
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            code = cli.run(args)
        self.assertEqual(code, 0)
        self.assertIn('"skipped": "locked"', output.getvalue())
        self.assertEqual(self.dynamic.read_text(), DYNAMIC)

    def test_a_headroom_flag_with_another_job_flag_is_refused_not_dropped(self):
        from auto_router_pool import cli

        for other in ("--maintenance", "--live-fallbacks", "--sync-client-catalog", "--tune"):
            with self.subTest(other=other):
                args = cli.parse_args(["--headroom-check", other, "--traefik-dynamic", str(self.dynamic)])
                output = io.StringIO()
                with mock.patch.dict("os.environ", {}, clear=True), \
                        mock.patch.object(headroom, "fetch_health") as probe, \
                        redirect_stdout(output):
                    code = cli.run(args)
                self.assertEqual(code, 1)
                report = json.loads(output.getvalue())
                self.assertEqual(report["error"], "headroom_cannot_combine_with_other_jobs")
                self.assertEqual(report["flags"], [other.lstrip("-").replace("-", "_")])
                probe.assert_not_called()
                self.assertEqual(self.dynamic.read_text(), DYNAMIC)

    def test_apply_does_not_claim_traefik_adopted_the_list(self):
        """The readback proves the file. No Traefik API is exposed, so adoption is unproven."""
        output = io.StringIO()
        with mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(output):
            headroom.run(self.args(headroom_servers=",".join(LOCAL), apply=True))
        plan, _ = json.JSONDecoder().raw_decode(output.getvalue())
        self.assertEqual(plan["headroom_servers"]["traefik_adoption"], "unverified")

    def test_apply_preserves_crlf_bytes_outside_the_server_lines(self):
        original = DYNAMIC.replace("\n", "\r\n").encode()
        self.dynamic.write_bytes(original)
        with mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(io.StringIO()):
            code = headroom.run(self.args(headroom_servers=",".join(LOCAL), apply=True))
        self.assertEqual(code, 0)
        expected = DYNAMIC.replace(f'          - url: "{REMOTE}"\n', "").replace("\n", "\r\n").encode()
        self.assertEqual(self.dynamic.read_bytes(), expected)
        self.assertEqual(next(self.root.glob("dynamic.yml.bak-headroom-*")).read_bytes(), original)

    def test_the_apply_lock_belongs_to_the_target_file_not_the_state_directory(self):
        """Two operators with different --home still write one file, so the file carries the lock."""
        import fcntl

        from auto_router_pool import cli

        args = cli.parse_args(["--headroom-servers", ",".join(LOCAL), "--apply", "--headroom-settle", "0",
                               "--traefik-dynamic", str(self.dynamic), "--home", str(self.root / "other-home")])
        output = io.StringIO()
        other = self.dynamic.with_name(self.dynamic.name + ".headroom.lock")
        other.touch()
        with other.open("r") as held, mock.patch.dict("os.environ", {}, clear=True), \
                mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(output):
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            code = cli.run(args)
        self.assertEqual(code, 0, output.getvalue())
        self.assertIn('"skipped": "locked"', output.getvalue())
        self.assertEqual(self.dynamic.read_text(), DYNAMIC)
        self.assertEqual(list(self.root.glob("*.bak-headroom-*")), [])

    def test_apply_and_both_headroom_flags_together_are_allowed(self):
        from auto_router_pool import cli

        args = cli.parse_args(["--headroom-check", "--headroom-servers", ",".join(LOCAL), "--apply",
                               "--headroom-settle", "0", "--traefik-dynamic", str(self.dynamic),
                               "--home", str(self.root)])
        output = io.StringIO()
        with mock.patch.dict("os.environ", {}, clear=True), \
                mock.patch.object(headroom, "fetch_health", fetcher({})), redirect_stdout(output):
            self.assertEqual(cli.run(args), 0, output.getvalue())
        self.assertEqual(headroom.servers(self.dynamic.read_text(), "headroom"), LOCAL)


class _Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.server.redirect_to:
            self.send_response(302)
            self.send_header("Location", self.server.redirect_to + self.path)
            self.end_headers()
            return
        body = json.dumps({"status": "healthy", "ready": True, "version": "0.43.1"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class FetchHealthTest(unittest.TestCase):
    def serve(self, redirect_to=""):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Health)
        server.redirect_to = redirect_to
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_a_server_that_answers_directly_is_healthy(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertTrue(headroom._healthy(headroom.fetch_health(self.serve())))

    def test_a_redirect_is_not_followed_so_another_servers_health_cannot_vouch(self):
        healthy_elsewhere = self.serve()
        redirecting = self.serve(redirect_to=healthy_elsewhere)
        with mock.patch.dict("os.environ", {}, clear=True):
            probe = headroom.fetch_health(redirecting)
            plan = headroom.plan_servers(DYNAMIC, "headroom", LOCAL + [REMOTE, redirecting])
        self.assertEqual(probe["status"], 302)
        self.assertFalse(headroom._healthy(probe))
        self.assertIn(redirecting, plan["refused"])


    def test_a_truncated_response_is_reported_not_raised(self):
        import http.client
        with mock.patch.object(
            headroom.urllib.request, "build_opener",
            side_effect=http.client.IncompleteRead(b"partial"),
        ):
            probe = headroom.fetch_health("http://127.0.0.1:9")
        self.assertIsNone(probe["status"])
        self.assertEqual(probe["error"], "IncompleteRead")
        self.assertFalse(headroom._healthy(probe))


class DocsTest(unittest.TestCase):
    def test_the_adr_names_no_host_address(self):
        """AGENTS.md: never put a host address in the repository; loopback is not a host."""
        adr = Path(__file__).resolve().parent.parent / "docs" / "adr" / "0019-headroom-balance-through-traefik.md"
        found = [a for a in re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", adr.read_text()) if not a.startswith("127.")]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
