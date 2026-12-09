"""Mint a short-lived GitHub App installation token.

The worker needs write access to push the dataset pointer commit. Three ways to
get it, and the choice matters:

  personal access token    long-lived, tied to a human, and as broad as that
                           human. Rejected.

  ESO GithubAccessToken    External Secrets has a generator that mints
  generator                installation tokens into a Secret. Idiomatic, and it
                           would mean no code here - but installation tokens
                           expire after 60 minutes and that is not
                           configurable, so the Secret has to be refreshed
                           faster than it expires. A Job that starts in the gap
                           gets a dead token and fails its push. The generator
                           also appears in ESO's docs against
                           external-secrets.io/v1, while this platform runs ESO
                           0.10.7 on v1beta1.

  mint it here             what this does. The private key arrives via a plain
                           ExternalSecret - the pattern the platform already
                           uses for arc-github-app - and the token is created
                           at the moment it is needed. A Job runs for about a
                           minute, so the token is always fresh, and it never
                           persists in a Secret where it could outlive its use.

The flow is GitHub's documented App authentication: sign a short JWT with the
App's private key, then exchange it for an installation token scoped to one
installation.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import jwt
import requests

LOG = logging.getLogger("ingestion.auth")

GITHUB_API = "https://api.github.com"

# GitHub rejects a JWT with iat in the future, and clock skew between a node
# and GitHub is normal. Backdating by 60s is what GitHub's own documentation
# recommends.
CLOCK_SKEW_SECONDS = 60

# GitHub caps App JWTs at 10 minutes. Asking for more is rejected outright, so
# this is deliberately well under the ceiling - the JWT is used once,
# immediately, and only to obtain the installation token.
JWT_TTL_SECONDS = 300

REQUEST_TIMEOUT = 15


class GitHubAuthError(Exception):
    """Could not obtain a token. Always transient from the worker's point of view."""


def _read(value: str | None, path_value: str | None, label: str) -> str:
    """Take a credential from its value or from a mounted file.

    Both forms are supported because the private key is a multi-line PEM.
    Through an env var it is prone to having its newlines mangled somewhere in
    the chain; mounted as a file it arrives byte-exact. The file form is
    preferred and is what the ScaledJob uses.
    """
    if path_value:
        try:
            return Path(path_value).read_text().strip()
        except OSError as exc:
            raise GitHubAuthError(f"cannot read {label} from {path_value}: {exc}") from exc
    if value:
        return value.strip()
    raise GitHubAuthError(f"{label} is not set")


def installation_token(
    app_id: str | None = None,
    installation_id: str | None = None,
    private_key: str | None = None,
) -> str:
    """Return an installation access token, valid for about an hour.

    Reads from the environment when arguments are omitted:
        GITHUB_APP_ID              / GITHUB_APP_ID_FILE
        GITHUB_APP_INSTALLATION_ID / GITHUB_APP_INSTALLATION_ID_FILE
        GITHUB_APP_PRIVATE_KEY     / GITHUB_APP_PRIVATE_KEY_FILE
    """
    # Either the numeric App ID or the App's Client ID (Iv23li...) works here:
    # GitHub accepts both as the JWT issuer, and now suggests the Client ID.
    # This is passed through verbatim, so whichever is configured is what gets
    # signed - no parsing, no assumption that it is numeric.
    app_id = app_id or _read(
        os.getenv("GITHUB_APP_ID"), os.getenv("GITHUB_APP_ID_FILE"), "app id"
    )
    installation_id = installation_id or _read(
        os.getenv("GITHUB_APP_INSTALLATION_ID"),
        os.getenv("GITHUB_APP_INSTALLATION_ID_FILE"),
        "installation id",
    )
    private_key = private_key or _read(
        os.getenv("GITHUB_APP_PRIVATE_KEY"),
        os.getenv("GITHUB_APP_PRIVATE_KEY_FILE"),
        "private key",
    )

    now = int(time.time())
    try:
        assertion = jwt.encode(
            {
                "iat": now - CLOCK_SKEW_SECONDS,
                "exp": now + JWT_TTL_SECONDS,
                "iss": app_id,
            },
            private_key,
            algorithm="RS256",
        )
    except Exception as exc:
        # Almost always a malformed PEM - newlines collapsed by passing it
        # through an env var, or the wrong key entirely. Say so, without
        # echoing any of the key material.
        raise GitHubAuthError(
            f"could not sign the App JWT ({type(exc).__name__}). Check that the "
            "private key is a complete PKCS#1/PKCS#8 PEM with its newlines intact."
        ) from exc

    url = f"{GITHUB_API}/app/installations/{installation_id}/access_tokens"
    # Bound rather than passed inline, because the 404 path below reuses them
    # to ask which installations this App has.
    headers = {
        "Authorization": f"Bearer {assertion}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        response = requests.post(url, headers=headers, timeout=REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise GitHubAuthError(f"token request failed: {exc}") from exc

    if response.status_code != 201:
        # The body carries GitHub's reason and no credential, so it is safe to
        # surface. The status code says which half is wrong, and the two are
        # worth telling apart because they have different fixes:
        #
        #   401  the JWT was rejected - wrong app id, wrong key, or a clock far
        #        enough out that iat/exp did not validate.
        #   404  the JWT was ACCEPTED and this App has no installation with
        #        that id. The credential is fine; the installation id is not.
        #
        # GitHub's 404 body says only "Not Found", which reads like a wrong URL
        # or a permissions problem. It cost an afternoon once, so on a 404 we
        # ask the question the caller actually needs answered - which
        # installations does this App have? - and put the comparison in the
        # error. The App's own JWT is authorised for that listing.
        detail = f"token request returned {response.status_code}: {response.text[:300]}"
        if response.status_code == 404:
            detail += (
                f"\n  The JWT was accepted, so the app id ({app_id}) and the "
                f"private key are consistent."
                f"\n  Configured installation id: {installation_id}"
                f"\n  {_describe_installations(headers)}"
            )
        raise GitHubAuthError(detail)

    payload = response.json()
    token = payload.get("token")
    if not token:
        raise GitHubAuthError("token response contained no token")

    LOG.info(
        "minted installation token for app %s, expires %s",
        app_id,
        payload.get("expires_at", "unknown"),
    )
    return token


def _describe_installations(headers: dict[str, str]) -> str:
    """What installations does the App that signed this JWT actually have?

    Best effort by design: this runs only on the failure path, to turn a bare
    "Not Found" into a comparison. If the listing itself fails there is nothing
    useful to add and the original status code is still the error.
    """
    try:
        listed = requests.get(
            f"{GITHUB_API}/app/installations", headers=headers, timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as exc:
        return f"Could not list the App's installations: {exc}"

    if listed.status_code != 200:
        return f"Listing the App's installations returned {listed.status_code}."

    try:
        installations = listed.json()
    except ValueError:
        return "The App's installation listing was not JSON."

    if not installations:
        # A real state, and a different fix: the App exists and is installed
        # nowhere, so no id would work.
        return (
            "This App has NO installations. Install it on the account or "
            "repository first, then record the installation id it is given."
        )

    found = ", ".join(
        f"{item.get('id')} on {(item.get('account') or {}).get('login', '?')}"
        for item in installations
    )
    return f"Installations this App does have: {found}"


def resolve_token() -> str | None:
    """Return whatever credential is available, preferring the App.

    GITHUB_TOKEN is honoured so the worker can be run by hand against a test
    repository without an App. It is not the production path.
    """
    direct = os.getenv("GITHUB_TOKEN")
    if direct:
        LOG.warning("using GITHUB_TOKEN from the environment, not a GitHub App")
        return direct

    if not (os.getenv("GITHUB_APP_ID") or os.getenv("GITHUB_APP_ID_FILE")):
        # No credential at all. Valid for --dry-run, which never pushes.
        return None

    return installation_token()
