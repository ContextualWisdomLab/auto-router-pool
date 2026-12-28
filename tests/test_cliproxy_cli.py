"""The proxy-only maintenance command cannot trigger other provider writers."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import TestCase, mock

from auto_router_pool import cli


class CLIProxyCommandTest(TestCase):
    """Keep targeted registration distinct from broad catalogue maintenance."""

    def test_target_selection_is_repeatable_and_preview_is_default(self):
        """A target is upstream identity, with no implicit apply or broad sync."""
        args = cli.parse_args([
            "--sync-cliproxy", "--cliproxy-model", "vendor/a",
            "--cliproxy-model", "vendor/b",
        ])
        self.assertTrue(args.sync_cliproxy)
        self.assertEqual(args.cliproxy_model, ["vendor/a", "vendor/b"])
        self.assertFalse(args.apply)
        self.assertFalse(args.sync_catalogs)

    def test_only_saved_proxy_catalogue_is_synchronized(self):
        """A proxy-only preview makes no recovery or other provider call."""
        with TemporaryDirectory() as home:
            settings = cli.Settings(home=Path(home), key="fixture")
            gateway = mock.Mock()
            rows = [{"model_name": "existing", "model_info": {"id": "deployment"}}]
            result = {"created": 0, "planned": 1, "verified": True}
            with mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                    mock.patch.object(cli, "Client", return_value=gateway), \
                    mock.patch.object(cli, "models", return_value=rows), \
                    mock.patch("auto_router_pool.cliproxy_catalog.sync", return_value=result) as sync, \
                    mock.patch.object(cli, "sync_provider_catalogs") as broad, \
                    mock.patch.object(cli, "cliproxy_recovery_sweep") as recovery, \
                    redirect_stdout(io.StringIO()) as output:
                code = cli.run(cli.parse_args([
                    "--sync-cliproxy", "--cliproxy-model", "vendor/a",
                ]))
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["cliproxy_catalog"], result)
            sync.assert_called_once_with(gateway, settings.home, rows, apply=False,
                                         targets=["vendor/a"])
            broad.assert_not_called()
            recovery.assert_not_called()

    def test_proxy_failure_is_a_nonzero_command(self):
        """A skipped or partially applied target cannot look like success."""
        with TemporaryDirectory() as home:
            settings = cli.Settings(home=Path(home), key="fixture")
            for report in ({"skipped": "credential_missing_or_ambiguous"},
                           {"errors": [{"error": "deployment_readback_mismatch"}]}):
                with self.subTest(report=report), \
                        mock.patch.object(cli.Settings, "from_env", return_value=settings), \
                        mock.patch.object(cli, "Client"), \
                        mock.patch.object(cli, "models", return_value=[]), \
                        mock.patch("auto_router_pool.cliproxy_catalog.sync", return_value=report), \
                        redirect_stdout(io.StringIO()):
                    code = cli.run(cli.parse_args(["--sync-cliproxy", "--cliproxy-model", "m"]))
                self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
