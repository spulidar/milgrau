"""Offline SCC credential resolution using only synthetic local settings."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from milgrau.scc.client import SCCCredentials, SCCRemoteError

WEB = 'MILGRAU_SCC_USERNAME = "web"\nMILGRAU_SCC_PASSWORD = "pass"\n'
BASIC = 'MILGRAU_SCC_BASIC_USERNAME = "gate"\nMILGRAU_SCC_BASIC_PASSWORD = "key"\n'


class TestCredentials(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "credentials.py"
        self.enterContext(patch("milgrau.scc.client._CREDENTIALS_FILE", self.path))
        self.enterContext(patch.dict(os.environ, clear=True))

    def test_missing_file_and_missing_login(self):
        with self.assertRaisesRegex(SCCRemoteError, "MILGRAU_SCC_USERNAME"):
            SCCCredentials.from_environment()

    def test_literal_settings_do_not_execute_or_export(self):
        self.path.write_text(WEB + "raise RuntimeError()\n", encoding="utf-8")
        self.assertEqual(SCCCredentials.from_environment(), SCCCredentials("web", "pass"))
        self.assertNotIn("MILGRAU_SCC_PASSWORD", os.environ)

    def test_both_pairs_from_file(self):
        self.path.write_text(WEB + BASIC, encoding="utf-8")
        self.assertEqual(
            SCCCredentials.from_environment(), SCCCredentials("web", "pass", "gate", "key")
        )

    def test_environment_overrides_whole_pairs(self):
        self.path.write_text(WEB + BASIC, encoding="utf-8")
        os.environ.update(MILGRAU_SCC_USERNAME="other", MILGRAU_SCC_PASSWORD="override")
        self.assertEqual(
            SCCCredentials.from_environment(), SCCCredentials("other", "override", "gate", "key")
        )
        os.environ.update(MILGRAU_SCC_BASIC_USERNAME="a", MILGRAU_SCC_BASIC_PASSWORD="b")
        self.path.write_text("broken =", encoding="utf-8")
        self.assertEqual(
            SCCCredentials.from_environment(), SCCCredentials("other", "override", "a", "b")
        )

    def test_partial_environment_does_not_borrow_password(self):
        self.path.write_text(WEB + BASIC, encoding="utf-8")
        os.environ["MILGRAU_SCC_USERNAME"] = "other"
        with self.assertRaisesRegex(SCCRemoteError, "both"):
            SCCCredentials.from_environment()

    def test_partial_basic_file_rejected(self):
        self.path.write_text(WEB + 'MILGRAU_SCC_BASIC_PASSWORD = "key"', encoding="utf-8")
        with self.assertRaisesRegex(SCCRemoteError, "both"):
            SCCCredentials.from_environment()

    def test_invalid_settings_hide_source(self):
        for value in ['"private', 'str("private")']:
            self.path.write_text("MILGRAU_SCC_PASSWORD = " + value, encoding="utf-8")
            with self.assertRaises(SCCRemoteError) as error:
                SCCCredentials.from_environment()
            self.assertNotIn("private", str(error.exception))
