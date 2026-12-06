"""Scopes: named views of a Telegram account limited to a folder and/or chats.

Scopes are configured in the TOML file named by TELEGRAM_SCOPES_FILE:

    [scopes.peptides]
    code = "k7f3q9xw2m"
    description = "Peptide supplier chats and communities"
    account = "andrew"
    folder = "Пептиды"
    chats = ["-1001234567890", "-1009876543210:163"]

With scopes configured, every chat check and every account lookup goes through a
scope. Over HTTP, ``/<code>/mcp`` serves one scope and ``/mcp`` serves all of
them, where a tool's ``account`` argument names the scope. A scope allows the
chats added to its folder by hand plus its ``chats`` entries (same syntax as
TELEGRAM_ALLOWED_CHAT_IDS, forum topics included); nothing else is reachable.
"""

import os
import re
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional

from telegram_mcp.account_labels import canonical_account_label

# A marked ID no chat has: an allowlist of only this entry hides every chat.
DENY_ALL = "0"

_NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_CODE_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")
_KEYS = {"code", "description", "account", "folder", "chats"}


class ScopeConfigError(ValueError):
    """TELEGRAM_SCOPES_FILE is missing, unreadable or invalid."""


@dataclass
class Scope:
    name: str
    code: str
    description: str
    account: str
    folder: Optional[str] = None
    chats: tuple[str, ...] = ()
    # Marked IDs of the chats added to the folder; None until the folder is read.
    folder_chat_ids: Optional[tuple[int, ...]] = None

    def allowed_chat_ids(self) -> str:
        """The scope's chats in TELEGRAM_ALLOWED_CHAT_IDS syntax; DENY_ALL when there are none."""
        entries = list(self.chats) + [str(chat_id) for chat_id in self.folder_chat_ids or ()]
        return ",".join(entries) or DENY_ALL


def _scope_from_table(name: str, table) -> Scope:
    """Validate one ``[scopes.<name>]`` table."""
    if not isinstance(table, dict):
        raise ScopeConfigError(f"Scope '{name}' must be a table.")
    if not _NAME_RE.fullmatch(name):
        raise ScopeConfigError(f"Scope name '{name}' must be lowercase letters, digits and '-'.")
    unknown = set(table) - _KEYS
    if unknown:
        raise ScopeConfigError(f"Scope '{name}' has unknown keys: {', '.join(sorted(unknown))}.")
    code = table.get("code")
    if not isinstance(code, str) or not _CODE_RE.fullmatch(code):
        raise ScopeConfigError(f"Scope '{name}' needs a code of 8-64 letters, digits, '_' or '-'.")
    account = table.get("account")
    if not isinstance(account, str) or not account.strip():
        raise ScopeConfigError(f"Scope '{name}' needs an account label.")
    description = table.get("description", "")
    if not isinstance(description, str):
        raise ScopeConfigError(f"Scope '{name}' description must be a string.")
    folder = table.get("folder")
    if folder is not None and (not isinstance(folder, str) or not folder.strip()):
        raise ScopeConfigError(f"Scope '{name}' folder must be a non-empty string.")
    chats = table.get("chats", [])
    if not isinstance(chats, list) or not all(isinstance(c, (str, int)) for c in chats):
        raise ScopeConfigError(f"Scope '{name}' chats must be a list of chat IDs or usernames.")
    if folder is None and not chats:
        raise ScopeConfigError(f"Scope '{name}' needs a folder, chats, or both.")
    return Scope(
        name=name,
        code=code,
        description=description.strip(),
        account=canonical_account_label(account),
        folder=folder.strip() if folder else None,
        chats=tuple(str(c).strip() for c in chats),
    )


def load_scopes(path: str) -> dict[str, Scope]:
    """Read and validate a scopes file into name -> Scope."""
    try:
        import tomllib  # Python 3.11+; imported here so the server still runs on 3.10
    except ModuleNotFoundError as exc:
        raise ScopeConfigError("TELEGRAM_SCOPES_FILE needs Python 3.11 or newer.") from exc
    try:
        with open(path, "rb") as file:
            data = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ScopeConfigError(f"Cannot read TELEGRAM_SCOPES_FILE {path}: {exc}") from exc
    tables = data.get("scopes")
    if not isinstance(tables, dict) or not tables or set(data) - {"scopes"}:
        raise ScopeConfigError("TELEGRAM_SCOPES_FILE must contain only [scopes.<name>] tables.")
    scopes = {name: _scope_from_table(name, table) for name, table in tables.items()}
    codes = [scope.code for scope in scopes.values()]
    if len(set(codes)) != len(codes):
        raise ScopeConfigError("Scope codes must be unique.")
    return scopes


def _load_scopes_from_env() -> dict[str, Scope]:
    """Scopes from TELEGRAM_SCOPES_FILE; empty (scopes off) when it is unset."""
    path = (os.getenv("TELEGRAM_SCOPES_FILE") or "").strip()
    return load_scopes(path) if path else {}


SCOPES: dict[str, Scope] = _load_scopes_from_env()

# The scope a request is limited to by its /<code>/mcp path; None on /mcp.
_REQUEST_SCOPE: ContextVar[Optional[Scope]] = ContextVar("request_scope", default=None)
# The scope a tool call runs in, set by with_account from its `account` argument.
_CURRENT_SCOPE: ContextVar[Optional[Scope]] = ContextVar("current_scope", default=None)


def scopes_enabled() -> bool:
    """True when TELEGRAM_SCOPES_FILE configures at least one scope."""
    return bool(SCOPES)


def scope_by_code(code: str) -> Optional[Scope]:
    """The scope served at /<code>/mcp, or None."""
    return next((scope for scope in SCOPES.values() if scope.code == code), None)


def available_scopes() -> list[Scope]:
    """Scopes this request may use: its pinned scope, or every scope on /mcp."""
    pinned = _REQUEST_SCOPE.get()
    return [pinned] if pinned is not None else list(SCOPES.values())


def active_scope() -> Optional[Scope]:
    """The scope chat checks apply right now; None hides every chat."""
    current = _CURRENT_SCOPE.get()
    if current is not None:
        return current
    available = available_scopes()
    return available[0] if len(available) == 1 else None


def find_scope(name: Optional[str]) -> Optional[Scope]:
    """The scope a tool's ``account`` argument names (omitted: the active scope), or None."""
    if name is None:
        return active_scope()
    wanted = str(name).strip().lower()
    return next((scope for scope in available_scopes() if scope.name == wanted), None)


def scope_error(name: Optional[str]) -> str:
    """Why ``find_scope(name)`` found nothing; never echoes the caller's value."""
    names = ", ".join(scope.name for scope in available_scopes())
    if name is None:
        return f"Scope is required. Available scopes: {names}"
    return f"Unknown scope. Available scopes: {names}"


def resolve_scope(name: Optional[str]) -> Scope:
    """The scope a tool's ``account`` argument names; raises ValueError otherwise."""
    scope = find_scope(name)
    if scope is None:
        raise ValueError(scope_error(name))
    return scope
