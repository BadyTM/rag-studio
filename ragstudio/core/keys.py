"""The Claude API key, kept in Windows Credential Manager through keyring.

The key never goes into the database, a log or an API response; the frontend
only learns whether one is stored. ANTHROPIC_API_KEY in the environment works
too, and without either the SDK still tries its own sources (an `ant auth
login` profile), so a missing key here is not necessarily an error.
"""

import os

SERVICE = "RagStudio"
ANTHROPIC = "anthropic_api_key"


class _Keyring:
    """The real store. Tests swap `store` for a dict-backed one."""

    def get(self, name: str) -> str | None:
        import keyring

        return keyring.get_password(SERVICE, name)

    def set(self, name: str, value: str) -> None:
        import keyring

        keyring.set_password(SERVICE, name, value)

    def delete(self, name: str) -> None:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(SERVICE, name)
        except PasswordDeleteError:
            pass


store = _Keyring()


def anthropic_key() -> str | None:
    """The key to use: the stored one, else the environment's, else None."""
    return store.get(ANTHROPIC) or os.environ.get("ANTHROPIC_API_KEY") or None


def status() -> dict:
    return {"anthropic": {"stored": bool(store.get(ANTHROPIC)), "env": bool(os.environ.get("ANTHROPIC_API_KEY"))}}


def set_anthropic_key(value: str) -> None:
    store.set(ANTHROPIC, value.strip())


def delete_anthropic_key() -> None:
    store.delete(ANTHROPIC)
