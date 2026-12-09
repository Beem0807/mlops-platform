"""GitHub App authentication for the ingestion worker's push.

The worker mints an installation token per Job rather than reading a stored
one. These tests generate a throwaway RSA key and verify the assertion
cryptographically - a test that only checked "a string came back" would not
catch a malformed JWT, which is the failure mode that actually happens.

No network: requests.post is replaced.
"""

from __future__ import annotations

import json
import time

import pytest

jwt = pytest.importorskip("jwt")
from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402

import ingestion.github_auth as auth  # noqa: E402
from ingestion.github_auth import (  # noqa: E402
    CLOCK_SKEW_SECONDS,
    JWT_TTL_SECONDS,
    GitHubAuthError,
    installation_token,
    resolve_token,
)

APP_ID = "123456"
INSTALL_ID = "7891011"


@pytest.fixture(scope="module")
def keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    return pem, key.public_key()


class FakeResponse:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    @property
    def text(self):
        return json.dumps(self._body)

    def json(self):
        return self._body


@pytest.fixture
def captured(monkeypatch):
    """Capture the request instead of sending it."""
    calls = {}

    def fake_post(url, headers=None, timeout=None):
        calls["url"] = url
        calls["headers"] = headers
        calls["timeout"] = timeout
        return FakeResponse(201, {"token": "ghs_faketoken", "expires_at": "2026-01-01T00:00:00Z"})

    monkeypatch.setattr(auth.requests, "post", fake_post)
    return calls


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (
        "GITHUB_TOKEN",
        "GITHUB_APP_ID",
        "GITHUB_APP_ID_FILE",
        "GITHUB_APP_INSTALLATION_ID",
        "GITHUB_APP_INSTALLATION_ID_FILE",
        "GITHUB_APP_PRIVATE_KEY",
        "GITHUB_APP_PRIVATE_KEY_FILE",
    ):
        monkeypatch.delenv(key, raising=False)


class TestMinting:
    def test_returns_the_token(self, keypair, captured):
        pem, _ = keypair
        assert installation_token(APP_ID, INSTALL_ID, pem) == "ghs_faketoken"

    def test_calls_the_installation_endpoint(self, keypair, captured):
        pem, _ = keypair
        installation_token(APP_ID, INSTALL_ID, pem)
        assert captured["url"].endswith(f"/app/installations/{INSTALL_ID}/access_tokens")

    def test_sends_the_api_version_header(self, keypair, captured):
        pem, _ = keypair
        installation_token(APP_ID, INSTALL_ID, pem)
        assert captured["headers"]["X-GitHub-Api-Version"] == "2022-11-28"

    def test_sets_a_timeout(self, keypair, captured):
        # Without one, a hung GitHub endpoint holds the Job until its
        # activeDeadlineSeconds.
        pem, _ = keypair
        installation_token(APP_ID, INSTALL_ID, pem)
        assert captured["timeout"] > 0


class TestTheAssertion:
    def _claims(self, keypair, captured):
        pem, public = keypair
        installation_token(APP_ID, INSTALL_ID, pem)
        assertion = captured["headers"]["Authorization"].split()[1]
        return jwt.decode(assertion, public, algorithms=["RS256"])

    def test_signature_verifies_with_the_public_key(self, keypair, captured):
        # The whole point: a malformed or wrongly-signed JWT is the failure
        # GitHub reports as an opaque 401.
        assert self._claims(keypair, captured)["iss"] == APP_ID

    def test_iat_is_backdated_for_clock_skew(self, keypair, captured):
        claims = self._claims(keypair, captured)
        assert claims["iat"] <= int(time.time())
        assert claims["exp"] - claims["iat"] == CLOCK_SKEW_SECONDS + JWT_TTL_SECONDS

    def test_expiry_is_inside_githubs_ten_minute_ceiling(self, keypair, captured):
        # GitHub rejects an App JWT with exp more than 600s ahead.
        claims = self._claims(keypair, captured)
        assert claims["exp"] - int(time.time()) <= 600

    def test_uses_rs256(self, keypair, captured):
        pem, _ = keypair
        installation_token(APP_ID, INSTALL_ID, pem)
        assertion = captured["headers"]["Authorization"].split()[1]
        assert jwt.get_unverified_header(assertion)["alg"] == "RS256"


class TestFailures:
    def test_malformed_pem(self, captured):
        with pytest.raises(GitHubAuthError, match="could not sign"):
            installation_token(APP_ID, INSTALL_ID, "-----BEGIN RSA PRIVATE KEY-----\nnope\n-----")

    def test_error_does_not_leak_key_material(self, captured):
        secret = "-----BEGIN RSA PRIVATE KEY-----\nSUPERSECRETKEYMATERIAL\n-----"
        with pytest.raises(GitHubAuthError) as excinfo:
            installation_token(APP_ID, INSTALL_ID, secret)
        assert "SUPERSECRETKEYMATERIAL" not in str(excinfo.value)

    def test_github_rejects_the_jwt(self, keypair, monkeypatch):
        pem, _ = keypair
        monkeypatch.setattr(
            auth.requests,
            "post",
            lambda *a, **k: FakeResponse(401, {"message": "A JSON web token could not be decoded"}),
        )
        with pytest.raises(GitHubAuthError, match="401"):
            installation_token(APP_ID, INSTALL_ID, pem)

    def test_response_without_a_token(self, keypair, monkeypatch):
        pem, _ = keypair
        monkeypatch.setattr(auth.requests, "post", lambda *a, **k: FakeResponse(201, {}))
        with pytest.raises(GitHubAuthError, match="no token"):
            installation_token(APP_ID, INSTALL_ID, pem)

    def test_network_failure_is_wrapped(self, keypair, monkeypatch):
        pem, _ = keypair

        def boom(*args, **kwargs):
            raise auth.requests.RequestException("connection reset")

        monkeypatch.setattr(auth.requests, "post", boom)
        with pytest.raises(GitHubAuthError, match="token request failed"):
            installation_token(APP_ID, INSTALL_ID, pem)

    def test_missing_credential(self):
        with pytest.raises(GitHubAuthError, match="not set"):
            installation_token()


class TestA404SaysWhatIsWrong:
    """The real incident, as tests.

    A truncated installation id - 18514880 recorded for an installation that
    is 185148801 - produced `token request returned 404: {"message":"Not
    Found"}`. The JWT was fine; GitHub returns 404, not 401, when the
    credential authenticates and the installation id does not belong to it.
    "Not Found" reads like a wrong URL, and diagnosing it took a detour through
    the API by hand.

    So a 404 now asks the App which installations it has and puts the
    comparison in the message. These tests pin the comparison, because an error
    string nobody asserts on is an error string that quietly loses its detail.
    """

    def _wire(self, monkeypatch, pem, installations, listing_status=200):
        monkeypatch.setattr(
            auth.requests, "post",
            lambda *a, **k: FakeResponse(404, {"message": "Not Found"}),
        )
        monkeypatch.setattr(
            auth.requests, "get",
            lambda *a, **k: FakeResponse(listing_status, installations),
        )

    def test_names_the_configured_id_and_the_real_one(self, keypair, monkeypatch):
        pem, _ = keypair
        self._wire(monkeypatch, pem, [
            {"id": 185148801, "account": {"login": "Beem0807"}},
        ])
        with pytest.raises(GitHubAuthError) as caught:
            installation_token(app_id=APP_ID, installation_id="18514880", private_key=pem)
        message = str(caught.value)
        # Both numbers, so the dropped digit is visible side by side.
        assert "18514880" in message
        assert "185148801" in message
        assert "Beem0807" in message

    def test_says_the_jwt_was_accepted(self, keypair, monkeypatch):
        """Which half to stop suspecting.

        Without this the natural next step is regenerating the private key,
        which cannot help: a bad key gives 401.
        """
        pem, _ = keypair
        self._wire(monkeypatch, pem, [{"id": 1, "account": {"login": "x"}}])
        with pytest.raises(GitHubAuthError) as caught:
            installation_token(app_id=APP_ID, installation_id="9", private_key=pem)
        assert "JWT was accepted" in str(caught.value)

    def test_an_app_installed_nowhere_says_so(self, keypair, monkeypatch):
        """A different state with a different fix - no id would have worked."""
        pem, _ = keypair
        self._wire(monkeypatch, pem, [])
        with pytest.raises(GitHubAuthError) as caught:
            installation_token(app_id=APP_ID, installation_id="9", private_key=pem)
        assert "NO installations" in str(caught.value)

    def test_a_failed_listing_does_not_mask_the_original_error(self, keypair, monkeypatch):
        """Best effort means best effort.

        The 404 is the error. If the extra lookup also fails there is nothing
        to add, and swallowing the status code to report a secondary failure
        would be worse than saying nothing.
        """
        pem, _ = keypair
        self._wire(monkeypatch, pem, {}, listing_status=500)
        with pytest.raises(GitHubAuthError) as caught:
            installation_token(app_id=APP_ID, installation_id="9", private_key=pem)
        message = str(caught.value)
        assert "returned 404" in message
        assert "500" in message

    def test_a_401_is_not_given_the_installation_treatment(self, keypair, monkeypatch):
        """401 means the credential is wrong, so listing installations needs it too.

        Reporting "this App has no installations" for a rejected JWT would send
        the reader after the wrong half.
        """
        pem, _ = keypair
        monkeypatch.setattr(
            auth.requests, "post",
            lambda *a, **k: FakeResponse(401, {"message": "Bad credentials"}),
        )
        def must_not_be_called(*a, **k):  # pragma: no cover
            raise AssertionError("listed installations for a 401")
        monkeypatch.setattr(auth.requests, "get", must_not_be_called)
        with pytest.raises(GitHubAuthError) as caught:
            installation_token(app_id=APP_ID, installation_id="9", private_key=pem)
        assert "returned 401" in str(caught.value)
        assert "JWT was accepted" not in str(caught.value)


class TestCredentialSources:
    def test_private_key_from_a_file(self, keypair, captured, tmp_path, monkeypatch):
        # The production path. A multi-line PEM through an env var is liable to
        # have its newlines mangled somewhere in the chain.
        pem, _ = keypair
        path = tmp_path / "key.pem"
        path.write_text(pem)
        monkeypatch.setenv("GITHUB_APP_ID", APP_ID)
        monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", INSTALL_ID)
        monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_FILE", str(path))
        assert resolve_token() == "ghs_faketoken"

    def test_unreadable_key_file(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GITHUB_APP_ID", APP_ID)
        monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", INSTALL_ID)
        monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_FILE", str(tmp_path / "missing.pem"))
        with pytest.raises(GitHubAuthError, match="cannot read"):
            resolve_token()


class TestResolveTokenPrecedence:
    def test_no_credentials_returns_none(self):
        # Valid for --dry-run, which never pushes.
        assert resolve_token() is None

    def test_explicit_token_wins(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "ghp_direct")
        monkeypatch.setenv("GITHUB_APP_ID", APP_ID)
        assert resolve_token() == "ghp_direct"

    def test_app_is_used_when_no_token(self, keypair, captured, monkeypatch):
        pem, _ = keypair
        monkeypatch.setenv("GITHUB_APP_ID", APP_ID)
        monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", INSTALL_ID)
        monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", pem)
        assert resolve_token() == "ghs_faketoken"
