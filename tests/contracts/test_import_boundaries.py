"""Declarative static import contracts; dynamic imports are deliberately unscanned."""

import ast
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_ROOT = _REPO_ROOT / "src" / "my_claude_code"
_PACKAGE_NAME = "my_claude_code"

ALLOWED_PACKAGE_DEPENDENCIES: dict[str, set[str]] = {
    "config": set(),
    "core": set(),
    "application": {"config", "core"},
    "messaging": {"core"},
    "providers": {"application", "config", "core"},
    "websearch": {"config", "core"},
    # 7.99.0: ``mcc-mcp``, MCC's media MCP server. A program of its own that
    # reads MCC's settings and talks to MCC over loopback, so it needs only
    # what a launcher needs; ``api`` reads its pure tool derivation to show
    # the MCC media server card what the tool list costs.
    "mcp_media": {"config", "core"},
    "api": {"application", "config", "core", "mcp_media", "websearch"},
    "cli": {"config", "core"},
    "runtime": {
        "api",
        "application",
        "cli",
        "config",
        "core",
        "messaging",
        "providers",
        # The composition root re-arms the web-search log store after an admin
        # apply, as it does the request log; ``api`` already depends on it.
        "websearch",
    },
}

IMPORT_EXCEPTIONS: dict[tuple[str, str], str] = {
    (
        "my_claude_code.application.proxy_check",
        "my_claude_code.providers.socks_deadline",
    ): (
        "Owner: the proxy checker. "
        "Reason: the checker's whole claim is that it measures the same "
        "transport the request path uses, and since 7.36.1 that transport "
        "includes a bounded SOCKS5 handshake. A mirror of the bound in the "
        "application package would be a second answer to the question the "
        "check exists to answer, and the two would drift; worse, without it a "
        "SOCKS5 candidate that accepts and stalls holds the background "
        "re-prober for ever, because that caller passes no per-address "
        "budget. The module is a pure httpx/httpcore shim with no MCC "
        "dependency of its own, so nothing else travels across the boundary "
        "with it."
    ),
    (
        "my_claude_code.cli.commands",
        "my_claude_code.runtime.bootstrap",
    ): (
        "Owner: installed server command. "
        "Reason: the command delegates construction to the process composition root."
    ),
    (
        "my_claude_code.cli.commands",
        "my_claude_code.runtime.console_logging",
    ): (
        "Owner: installed server command's uvicorn.Config call. "
        "Reason: `cli/` is frozen, so console timestamps and the quiet-poll "
        "access filter (7.69.6 items 2-3) are built in this non-frozen "
        "module and handed to uvicorn as one `log_config=` argument -- the "
        "minimal hook the command itself needs."
    ),
    (
        "my_claude_code.cli.commands",
        "my_claude_code.providers.chatgpt_oauth",
    ): (
        "Owner: installed ChatGPT OAuth login command. "
        "Reason: the command delegates to the provider's OAuth login utility."
    ),
    (
        "my_claude_code.cli.commands",
        "my_claude_code.providers.anthropic_oauth",
    ): (
        "Owner: installed Anthropic subscription OAuth login command. "
        "Reason: the command delegates to the provider's OAuth login utility."
    ),
    (
        "my_claude_code.api.model_admin",
        "my_claude_code.providers.runtime.models_dev",
    ): (
        "Owner: admin Models page capability inspector. "
        "Reason: the page's whole purpose is to name the tier each capability "
        "value came from, and the tiers are the models.dev lookups themselves; "
        "reading them through an abstraction would erase the distinction it "
        "exists to show. Read-only, admin surface only."
    ),
    (
        "my_claude_code.api.model_admin",
        "my_claude_code.providers.openai_chat",
    ): (
        "Owner: admin Models page capability inspector. "
        "Reason: which of a multi-surface gateway's endpoints a model is "
        "served on is decided by the provider profile that declares those "
        "surfaces, so the page reads the same resolver the request path uses. "
        "A mirror in the api package would be a second answer to the same "
        "question, and the whole point of the row is that it reports the real "
        "one. Through the package facade, read-only, admin surface only."
    ),
    (
        "my_claude_code.api.model_admin",
        "my_claude_code.providers.commandcode",
    ): (
        "Owner: admin Models page prompt-cache lifetime row (7.105.0). "
        "Reason: which of Command Code's models go out in Anthropic's Messages "
        "protocol -- and so can carry a cache lifetime at all -- is decided by "
        "the provider's own delegation rule, and the page reads that very "
        "function, as it reads the surface resolver above. A mirror in the api "
        "package would be a second answer that could drift from the one the "
        "request path acts on. Read-only, admin surface only."
    ),
    (
        "my_claude_code.api.request_pricing",
        "my_claude_code.providers.runtime.models_dev",
    ): (
        "Owner: per-request cost estimation. "
        "Reason: the ladder's rungs ARE the models.dev tier lookups, exactly "
        "as the Models page's capability inspector above. Reading them through "
        "an abstraction would erase the provenance the stored cost_source "
        "column exists to record. Read-only."
    ),
    (
        "my_claude_code.api.request_pricing",
        "my_claude_code.providers.runtime.litellm_prices",
    ): (
        "Owner: per-request cost estimation, LiteLLM rung. "
        "Reason: the second price source is a cached catalogue beside "
        "models_dev and is consulted the same way, from the same module, for "
        "the same reason. Read-only."
    ),
    (
        "my_claude_code.api.request_pricing",
        "my_claude_code.providers.runtime.openrouter_catalogue",
    ): (
        "Owner: per-request cost estimation, 1-hour cache write rate (7.111.0). "
        "Reason: OpenRouter's live list is one of the sources that state a "
        "1-hour prompt-cache write price; it is the cached catalogue the "
        "7.84.0 rung already reads, matched by that rung's own matcher, and "
        "consulted from the same module as the other two price sources. Read "
        "only for a request that reported 1-hour writes. Read-only."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.anthropic_oauth.credentials",
    ): (
        "Owner: admin dashboard Anthropic subscription OAuth API. "
        "Reason: admin routes expose Claude Code import and credential-source "
        "endpoints backed by the provider utility."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.anthropic_oauth.auth",
    ): (
        "Owner: admin dashboard Anthropic OAuth card (7.69.1). "
        "Reason: Re-read from Claude Code on a shared row must take exactly "
        "the path a request takes -- re-read, adopt, and only when expired the "
        "locked refresh -- so it drives the provider's own auth object rather "
        "than a second implementation of the ownership rules."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.anthropic_oauth.shared",
    ): (
        "Owner: admin dashboard Anthropic OAuth card (7.69.1). "
        "Reason: the fallback row's decision slot name and the read-only "
        "platform seam belong to the module that makes those decisions."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.oauth_ownership",
    ): (
        "Owner: admin dashboard OAuth cards (7.69.1). "
        "Reason: each row shows its mode, read-only reason and last decision, "
        "which the ownership module records; a mirror here would drift."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.oauth_account_store",
    ): (
        "Owner: admin dashboard multi-account OAuth card. "
        "Reason: the card records which file an imported account came from, "
        "and the origin constants belong to the store that persists them."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.oauth_names",
    ): (
        "Owner: admin dashboard multi-account OAuth card. "
        "Reason: an account row shows the operator's name for that account, "
        "resolved through the same naming store every other credential uses."
    ),
    (
        "my_claude_code.api.credential_display",
        "my_claude_code.providers.runtime.factory",
    ): (
        "Owner: the one credential-name resolver. "
        "Reason: an OAuth pool's members are accounts in a store file rather "
        "than keys in an env var, and the factory is what enumerates them -- "
        "the same list the pool itself is built from, so a name and a slot "
        "can never disagree about which accounts exist."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.anthropic_oauth.constants",
    ): (
        "Owner: admin dashboard Anthropic subscription card. "
        "Reason: the card flags a credential missing user:inference, and the "
        "name of that scope belongs to the provider that reads it."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.anthropic_oauth.rate_limit_headers",
    ): (
        "Owner: admin dashboard Anthropic subscription card. "
        "Reason: the card reports the usage windows Anthropic sent on a real "
        "response, and the provider is what observed them."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.anthropic_oauth.oauth_login",
    ): (
        "Owner: admin dashboard Anthropic subscription OAuth login API. "
        "Reason: admin routes expose PKCE login endpoints backed by the "
        "provider utility."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.anthropic_oauth.loopback",
    ): (
        "Owner: admin dashboard Anthropic subscription OAuth login API. "
        "Reason: the dashboard sign-in completes through a loopback callback "
        "server, the same transport Claude Code itself uses, and the server "
        "belongs to the provider that owns the credential it produces."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.chatgpt_oauth.oauth_login",
    ): (
        "Owner: admin dashboard ChatGPT OAuth login API. "
        "Reason: admin routes expose OAuth device-flow endpoints backed by the provider utility."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.chatgpt_oauth.credentials",
    ): (
        "Owner: admin dashboard ChatGPT OAuth import API. "
        "Reason: admin routes expose the Codex CLI token import endpoint backed by the provider utility."
    ),
    (
        "my_claude_code.api.route_status",
        "my_claude_code.providers.chatgpt_oauth.credentials",
    ): (
        "Owner: Model Config per-rail credential hint. "
        "Reason: whether a ChatGPT sign-in can serve is answered by the same "
        "account listing the executor resolves from; a mirror would be a "
        "second answer that drifts. Read-only (migrate=False), no network."
    ),
    (
        "my_claude_code.api.route_status",
        "my_claude_code.providers.anthropic_oauth.credentials",
    ): (
        "Owner: Model Config per-rail credential hint. "
        "Reason: a Claude subscription credential is usable exactly when the "
        "provider's own credential_viability says so; reading that function "
        "keeps the hint and the executor one answer. Read-only, no network."
    ),
    (
        "my_claude_code.api.route_status",
        "my_claude_code.providers.antigravity_oauth.credentials",
    ): (
        "Owner: Model Config per-rail credential hint (8.22.0). "
        "Reason: whether an Antigravity sign-in can serve is answered by the "
        "same account listing the executor resolves from; a mirror would be a "
        "second answer that drifts. Read-only (migrate=False), no network."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.runtime.config",
    ): (
        "Owner: the Claude and ChatGPT cards' Refresh buttons (7.79.2, C-4). "
        "Reason: a token refresh leaves through the provider's proxy chain like "
        "its requests do, and the exit is the one masked_exit_for picks for the "
        "Providers card's probes from the same single read real requests are "
        "built from. A mirror in the api package would be a second answer to "
        "where this provider may be reached from, the one question masking "
        "cannot afford two answers to. Read-only; it sends nothing itself."
    ),
    (
        "my_claude_code.api.admin_proxy_routes",
        "my_claude_code.providers.runtime.config",
    ): (
        "Owner: the Proxying card's 'Where does Direct come out?' (7.89.0, "
        "PR-S2). Reason: that readout dials the provider's own host from this "
        "computer's address, so it may only run where the provider's traffic "
        "may leave from it right now -- and direct_exit_refusal answers that "
        "with the very resolve_proxy_chain / masked_exit_for read the probes "
        "and real requests use. A mirror in the api package would be a second "
        "answer to the one question masking cannot afford two answers to. "
        "Read-only; it sends nothing itself."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.chatgpt_oauth.codex_catalogue",
    ): (
        "Owner: admin dashboard ChatGPT subscription card. "
        "Reason: the card names the vendor catalogue the model list was built "
        "from -- which Codex version, how many models, which of them OpenAI "
        "has already retired -- and the provider is what reads it."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.chatgpt_oauth.response_headers",
    ): (
        "Owner: admin dashboard ChatGPT subscription card. "
        "Reason: the card reports the usage windows OpenAI sent on a real "
        "response, and the provider is what observed them. Same shape and "
        "same justification as the anthropic_oauth entry above."
    ),
    (
        "my_claude_code.api.admin_routes",
        "my_claude_code.providers.chatgpt_oauth.browser_login",
    ): (
        "Owner: admin dashboard ChatGPT OAuth browser login API. "
        "Reason: admin routes expose browser-based OAuth login endpoints backed by the provider utility."
    ),
    # 7.34.0 removed the built-in-provider half of this pair: OpenCode Zen is
    # now a split over two credentials that publishes the operator pool's rows
    # through the same ``key_health`` method, so ``admin_routes`` duck-types
    # the reporter instead of naming one wrapper class. The custom-provider
    # listing below still holds a real ``isinstance``.
    # 7.112.0: the web search chain (``WEB_SEARCH_CHAIN``). The user asked for
    # the model path's own rules on search keys, by reuse and not by a copy
    # (specs/INVESTIGATION-WEBSEARCH-ROUTING.md, decision Q10).
    (
        "my_claude_code.api.web_tools.search_books",
        "my_claude_code.providers.credential_rotation",
    ): (
        "Owner: the web search chain's key books. "
        "Reason: the search door must decide with the model path's own objects; "
        "a mirror in api would be a second copy of the rules. "
        "CredentialRotationState is instantiated for search keys, never edited."
    ),
    (
        "my_claude_code.api.web_tools.search_books",
        "my_claude_code.providers.rate_limit",
    ): (
        "Owner: the web search chain's key books. "
        "Reason: the search door must decide with the model path's own objects; "
        "a mirror in api would be a second copy of the rules. One "
        "ProviderRateLimiter per search key runs PROVIDER_RETRY_ATTEMPTS."
    ),
    (
        "my_claude_code.api.web_tools.search_books",
        "my_claude_code.providers.failure_policy",
    ): (
        "Owner: the web search chain's key books. "
        "Reason: the search door must decide with the model path's own objects; "
        "a mirror in api would be a second copy of the rules. The credits "
        "phrase list is read through quota_failure, never restated."
    ),
    (
        "my_claude_code.api.web_tools.search_chain",
        "my_claude_code.providers.failure_policy",
    ): (
        "Owner: the web search chain door. "
        "Reason: the search door must decide with the model path's own objects; "
        "a mirror in api would be a second copy of the rules. The legacy "
        "scraper's raw httpx failures are classified by the model path's own "
        "classify_provider_failure."
    ),
    # 7.112.1: with no search chain set, search keys are charged by the same
    # judgement (specs/INVESTIGATION-WEBSEARCH-ROUTING.md, decision Q8).
    (
        "my_claude_code.api.web_tools.search_key_charge",
        "my_claude_code.providers.credential_rotation",
    ): (
        "Owner: the web search route used with no chain. "
        "Reason: a failed search charges its key exactly when the model "
        "provider pool would; credential_failure_class is that pool's own "
        "reader, read here, never restated."
    ),
    (
        "my_claude_code.api.web_tools.search_key_charge",
        "my_claude_code.providers.recovery",
    ): (
        "Owner: the web search route used with no chain. "
        "Reason: the model provider pool leaves a key uncharged for a "
        "country refusal (7.96.0); region_refusal_on_cause_chain is that "
        "pool's own reader, read here, never restated."
    ),
    # 7.113.0: the Web Search page shows the chain's books in the pool
    # snapshot's shape (specs/INVESTIGATION-WEBSEARCH-ROUTING.md §3.5).
    (
        "my_claude_code.api.web_tools.search_key_health",
        "my_claude_code.providers.credential_rotation",
    ): (
        "Owner: the Web Search page's key health projection. "
        "Reason: a key the model pool benched for an exhausted balance is "
        "named by that pool's own QUOTA_BENCH_REASON, read here, never "
        "restated; the books' CredentialRotationState is read, never edited."
    ),
    (
        "my_claude_code.api.admin_custom_routes",
        "my_claude_code.providers.runtime.discovery",
    ): (
        "Owner: admin dashboard keyless catalog directory browser (PR-D6). "
        "Reason: GET /admin/api/catalog-directory reads cached offline "
        "models.dev and LiteLLM directory summaries through the single "
        "discovery helper rather than duplicating cache readers in api/. "
        "Read-only, zero outbound network, loopback admin only."
    ),
    (
        "my_claude_code.api.admin_custom_routes",
        "my_claude_code.providers.runtime.rotating",
    ): (
        "Owner: admin dashboard custom provider key health API. "
        "Reason: a custom pool has no credential_env, so its health is addressed "
        "by provider id on its own route -- the same read, through the same "
        "cached rotating provider, as the static pool's."
    ),
    (
        "my_claude_code.api.admin_usage_routes",
        "my_claude_code.providers.runtime.models_dev",
    ): (
        "Owner: the Usage page's coverage rule (8.7.0, USAGE-LAYOUTS). "
        "Reason: a CUSTOM provider is a host somebody typed, so the only offline "
        "way to say whether MCC could ever read it is models.dev's own `api` "
        "host index -- the identity rung RESEARCH-BILLING-ENDPOINT-DISCOVERY's "
        "Q7 promotes to 'the host picks the row, the row supplies the route'. "
        "The alternative is a second copy of that index in api/, which would "
        "drift from the one every other models.dev lookup reads. Read-only, "
        "offline, admin surface only, and it can never produce a figure: a "
        "recognised host yields WORDS and the `possible_endpoint` state."
    ),
    (
        "my_claude_code.api.admin_usage_routes",
        "my_claude_code.providers.runtime.usage_reads",
    ): (
        "Owner: the Usage page's on-demand read (8.5.0, USAGE PR 3). "
        "Reason: the read's transport is a sibling of the two probe families "
        "already in providers/runtime (reasoning_probe, capability_probes), so "
        "it sits with them rather than in application/ or core/ -- core/ may "
        "not import httpx at all, and application/ does not own a credential. "
        "Read-only GET, its own client, and no import of the rotation, "
        "rate-limit-cooldown or route-health machinery."
    ),
    (
        "my_claude_code.websearch.registry",
        "my_claude_code.providers.chatgpt_oauth.credentials",
    ): (
        "Owner: opt-in ChatGPT OAuth standalone web search registry check. "
        "Reason: readiness for the chatgpt_oauth search provider must read the "
        "same managed OAuth account store that owns ChatGPT credentials; a "
        "mirror in websearch/ would drift. Read-only (migrate=False), no network."
    ),
    (
        "my_claude_code.websearch.adapters.chatgpt_oauth",
        "my_claude_code.providers.chatgpt_oauth.credentials",
    ): (
        "Owner: opt-in ChatGPT OAuth standalone web search adapter. "
        "Reason: reuses the single owner of ChatGPT/Codex OAuth credential "
        "loading, shared-Codex adoption, and locked 401 token refresh instead of "
        "duplicating OAuth file/lock/refresh logic inside websearch/."
    ),
    (
        "my_claude_code.websearch.adapters.chatgpt_oauth",
        "my_claude_code.providers.chatgpt_oauth.response_headers",
    ): (
        "Owner: opt-in ChatGPT OAuth standalone web search adapter. "
        "Reason: forwards upstream x-codex-* quota/rate-limit headers into the "
        "provider's single CodexResponseObserver so the ChatGPT card reflects "
        "search quota usage too."
    ),
}

FACADE_ONLY_BOUNDARIES = {
    "my_claude_code.core.gemini_api",
    "my_claude_code.core.openai_chat_completions",
    "my_claude_code.core.openai_responses",
    "my_claude_code.core.identity",
    "my_claude_code.messaging.trees",
    "my_claude_code.providers.openai_chat",
    "my_claude_code.providers.recovery",
}

OPTIONAL_IMPORT_OWNERS = {
    "librosa": "my_claude_code.messaging.transcription",
    "torch": "my_claude_code.messaging.transcription",
    "transformers": "my_claude_code.messaging.transcription",
    "riva": "my_claude_code.providers.nvidia_nim.voice",
}


@dataclass(frozen=True, slots=True)
class ImportRecord:
    importer: str
    imported: str
    path: str
    line: int
    inside_function: bool

    def describe(self) -> str:
        return f"{self.path}:{self.line}: {self.importer} -> {self.imported}"


class _ImportVisitor(ast.NodeVisitor):
    def __init__(
        self,
        *,
        importer: str,
        importer_is_package: bool,
        modules: set[str],
        path: str,
    ) -> None:
        self._importer = importer
        self._importer_is_package = importer_is_package
        self._modules = modules
        self._path = path
        self._function_depth = 0
        self.records: list[ImportRecord] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(alias.name, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = _resolve_import_from_base(
            importer=self._importer,
            importer_is_package=self._importer_is_package,
            level=node.level,
            module=node.module,
        )
        if base is None:
            return
        for alias in node.names:
            candidate = f"{base}.{alias.name}"
            imported = candidate if candidate in self._modules else base
            self._record(imported, node.lineno)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1

    def _record(self, imported: str, line: int) -> None:
        self.records.append(
            ImportRecord(
                importer=self._importer,
                imported=imported,
                path=self._path,
                line=line,
                inside_function=self._function_depth > 0,
            )
        )


def test_package_dependencies_follow_declarative_policy() -> None:
    modules = _module_paths(_PACKAGE_ROOT)
    records = _scan_imports(_PACKAGE_ROOT)
    actual_packages = _ownership_roots(set(modules), _PACKAGE_NAME)

    assert set(ALLOWED_PACKAGE_DEPENDENCIES) == actual_packages
    assert all(
        (_PACKAGE_ROOT / package / "__init__.py").is_file()
        for package in actual_packages
    )
    assert all(
        dependency in actual_packages and dependency != package
        for package, dependencies in ALLOWED_PACKAGE_DEPENDENCIES.items()
        for dependency in dependencies
    )

    observed_dependencies: set[tuple[str, str]] = set()
    observed_exceptions: set[tuple[str, str]] = set()
    offenders: list[str] = []
    for record in records:
        source_package = _top_level_package(record.importer)
        target_package = _top_level_package(record.imported)
        if source_package is None or target_package is None:
            continue
        if source_package == target_package:
            continue
        exact_edge = (record.importer, record.imported)
        if exact_edge in IMPORT_EXCEPTIONS:
            observed_exceptions.add(exact_edge)
            continue
        if target_package in ALLOWED_PACKAGE_DEPENDENCIES[source_package]:
            observed_dependencies.add((source_package, target_package))
            continue
        offenders.append(record.describe())

    declared_dependencies = {
        (package, dependency)
        for package, dependencies in ALLOWED_PACKAGE_DEPENDENCIES.items()
        for dependency in dependencies
    }
    assert sorted(offenders) == []
    assert declared_dependencies - observed_dependencies == set()
    assert set(IMPORT_EXCEPTIONS) - observed_exceptions == set()
    assert all(
        "Owner:" in reason and "Reason:" in reason
        for reason in IMPORT_EXCEPTIONS.values()
    )
    for source, target in IMPORT_EXCEPTIONS:
        source_package = _top_level_package(source)
        target_package = _top_level_package(target)
        assert source_package is not None
        assert target_package is not None
        assert target_package not in ALLOWED_PACKAGE_DEPENDENCIES[source_package]
    expected_package_modules = {
        _PACKAGE_NAME,
        *(f"{_PACKAGE_NAME}.{package}" for package in actual_packages),
    }
    assert set(modules) >= expected_package_modules


def test_first_party_imports_use_the_installable_namespace() -> None:
    offenders = _legacy_first_party_import_offenders(
        _scan_imports(_PACKAGE_ROOT),
        set(ALLOWED_PACKAGE_DEPENDENCIES),
    )

    assert offenders == []


def test_openai_chat_collaborators_have_explicit_ownership_boundaries() -> None:
    provider_root = _PACKAGE_ROOT / "providers" / "openai_chat"

    assert _provider_backchannel_offenders(provider_root) == []


def test_provider_backchannel_detector_reports_untyped_private_access(
    tmp_path: Path,
) -> None:
    provider_root = tmp_path / "openai_chat"
    _write_module(
        provider_root / "sample" / "runner.py",
        "from typing import Any\n"
        "\n"
        "class Runner:\n"
        "    def __init__(self, provider: object | Any) -> None:\n"
        "        self._provider = provider\n"
        "\n"
        "    def run(self) -> object:\n"
        "        return self._provider._send()\n",
    )

    assert _provider_backchannel_offenders(provider_root) == [
        "sample/runner.py:4: untyped provider collaborator",
        "sample/runner.py:8: private provider member _send outside provider.py",
    ]


def test_legacy_first_party_import_detector_rejects_bare_owner_names() -> None:
    record = ImportRecord(
        importer="my_claude_code.api.routes",
        imported="core.anthropic",
        path="my_claude_code/api/routes.py",
        line=7,
        inside_function=False,
    )

    assert _legacy_first_party_import_offenders([record], {"api", "core"}) == [
        "my_claude_code/api/routes.py:7: my_claude_code.api.routes -> core.anthropic"
    ]


def test_ownership_root_discovery_includes_modules_and_namespace_directories(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "sample"
    _write_module(package_root / "__init__.py")
    _write_module(package_root / "declared" / "__init__.py")
    _write_module(package_root / "namespace" / "module.py")
    _write_module(package_root / "root_module.py")

    roots = _ownership_roots(set(_module_paths(package_root)), "sample")

    assert roots == {"declared", "namespace", "root_module"}


def test_descendants_do_not_import_ancestor_package_facades() -> None:
    modules = _module_paths(_PACKAGE_ROOT)
    packages = {
        module for module, path in modules.items() if path.name == "__init__.py"
    }
    offenders = _ancestor_facade_offenders(_scan_imports(_PACKAGE_ROOT), packages)

    assert offenders == []


def test_static_first_party_import_graph_is_acyclic() -> None:
    modules = set(_module_paths(_PACKAGE_ROOT))
    graph = {module: set() for module in modules}
    for record in _scan_imports(_PACKAGE_ROOT):
        if record.imported in modules:
            graph[record.importer].add(record.imported)

    assert _cyclic_components(graph) == []


def test_cycle_detector_reports_exact_strongly_connected_components() -> None:
    graph = {
        "package.a": {"package.b"},
        "package.b": {"package.a"},
        "package.c": set(),
        "package.self": {"package.self"},
    }

    assert _cyclic_components(graph) == [
        ("package.a", "package.b"),
        ("package.self",),
    ]


def test_external_consumers_use_owned_package_facades() -> None:
    offenders: list[str] = []
    for record in _scan_imports(_PACKAGE_ROOT):
        for facade in FACADE_ONLY_BOUNDARIES:
            if record.importer == facade or record.importer.startswith(f"{facade}."):
                continue
            if record.imported.startswith(f"{facade}."):
                offenders.append(record.describe())

    assert sorted(offenders) == []


def test_import_scanner_resolves_absolute_relative_and_lazy_imports(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "sample"
    _write_module(package_root / "__init__.py")
    _write_module(package_root / "alpha" / "__init__.py", "PUBLIC = object()\n")
    _write_module(package_root / "alpha" / "sibling.py")
    _write_module(package_root / "beta" / "__init__.py")
    _write_module(package_root / "beta" / "absolute.py")
    _write_module(package_root / "beta" / "relative.py")
    _write_module(package_root / "beta" / "lazy.py")
    _write_module(
        package_root / "alpha" / "consumer.py",
        "\n".join(
            (
                "import sample.beta.absolute",
                "from ..beta import relative",
                "from . import sibling",
                "from . import PUBLIC",
                "def load():",
                "    import sample.beta.lazy",
                "",
            )
        ),
    )

    records = _scan_imports(package_root)
    resolved = {
        (record.imported, record.inside_function)
        for record in records
        if record.importer == "sample.alpha.consumer"
    }

    assert resolved == {
        ("sample.alpha", False),
        ("sample.alpha.sibling", False),
        ("sample.beta.absolute", False),
        ("sample.beta.relative", False),
        ("sample.beta.lazy", True),
    }


def test_import_scanner_distinguishes_facade_symbols_from_sibling_modules(
    tmp_path: Path,
) -> None:
    package_root = tmp_path / "sample"
    _write_module(package_root / "__init__.py")
    _write_module(package_root / "owner" / "__init__.py", "PUBLIC = object()\n")
    _write_module(package_root / "owner" / "sibling.py")
    _write_module(
        package_root / "owner" / "consumer.py",
        "from . import PUBLIC, sibling\n",
    )
    modules = _module_paths(package_root)
    packages = {
        module for module, path in modules.items() if path.name == "__init__.py"
    }

    offenders = _ancestor_facade_offenders(_scan_imports(package_root), packages)

    assert offenders == [
        "sample/owner/consumer.py:1: sample.owner.consumer -> sample.owner"
    ]


def test_anthropic_request_boundaries_use_the_protocol_model() -> None:
    """Known Messages fields must not cross core/provider boundaries by duck typing."""
    roots = [
        _PACKAGE_ROOT / "core" / "anthropic",
        _PACKAGE_ROOT / "providers",
    ]
    request_names = {"request", "request_data"}
    protocol_fields = {
        "extra_body",
        "max_tokens",
        "messages",
        "model",
        "stop_sequences",
        "system",
        "temperature",
        "thinking",
        "tool_choice",
        "tools",
        "top_k",
        "top_p",
    }
    offenders: list[str] = []

    for root in roots:
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            relative = path.relative_to(_REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    arguments = [
                        *node.args.posonlyargs,
                        *node.args.args,
                        *node.args.kwonlyargs,
                    ]
                    for argument in arguments:
                        if argument.arg.lstrip("_") not in request_names:
                            continue
                        annotation_names = (
                            {
                                child.id
                                for child in ast.walk(argument.annotation)
                                if isinstance(child, ast.Name)
                            }
                            if argument.annotation is not None
                            else set()
                        )
                        if argument.annotation is None or annotation_names & {
                            "Any",
                            "Mapping",
                        }:
                            offenders.append(
                                f"{relative}:{argument.lineno}: "
                                f"{node.name}({argument.arg}) is not concrete"
                            )
                if not isinstance(node, ast.Call) or not (
                    isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id.lstrip("_") in request_names
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value in protocol_fields
                ):
                    continue
                offenders.append(
                    f"{relative}:{node.lineno}: "
                    f"getattr({node.args[0].id}, {node.args[1].value!r})"
                )

    assert sorted(offenders) == []


def test_core_does_not_import_provider_transport_sdks() -> None:
    forbidden_roots = {"aiohttp", "httpx", "openai"}
    offenders = [
        record.describe()
        for record in _scan_imports(_PACKAGE_ROOT)
        if (
            record.importer == "my_claude_code.core"
            or record.importer.startswith("my_claude_code.core.")
        )
        and record.imported.split(".", 1)[0] in forbidden_roots
    ]

    assert sorted(offenders) == []


#: The one module allowed to import the MCP SDK (7.99.0). The server process
#: never loads it -- the dashboard's MCC media server card reads ``tools``,
#: which is pure -- so neither the server's start-up nor its memory pays for
#: an SDK only ``mcc-mcp`` speaks.
MCP_SDK_OWNER = "my_claude_code.mcp_media.server"


def test_the_mcp_sdk_has_one_owner() -> None:
    sdk_roots = {"mcp", "mcp_types"}
    importers = sorted(
        {
            record.importer
            for record in _scan_imports(_PACKAGE_ROOT)
            if record.imported.split(".", 1)[0] in sdk_roots
        }
    )
    assert importers == [MCP_SDK_OWNER]


def test_the_server_never_imports_the_mcp_server_module() -> None:
    """Nothing the server imports reaches ``mcc-mcp``'s SDK-backed module."""

    offenders = sorted(
        record.describe()
        for record in _scan_imports(_PACKAGE_ROOT)
        if record.imported == MCP_SDK_OWNER and record.importer != MCP_SDK_OWNER
    )
    assert offenders == []


def test_providers_do_not_own_wire_error_type_literals() -> None:
    wire_types = {
        "api_error",
        "authentication_error",
        "billing_error",
        "invalid_request_error",
        "not_found_error",
        "overloaded_error",
        "permission_error",
        "rate_limit_error",
        "request_too_large",
        "timeout_error",
    }
    offenders: list[str] = []
    for path in (_PACKAGE_ROOT / "providers").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        offenders.extend(
            f"{path.relative_to(_REPO_ROOT).as_posix()}:{node.lineno}: {node.value}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value in wire_types
        )

    assert sorted(offenders) == []


def test_optional_dependencies_have_one_lazy_owner() -> None:
    seen: set[str] = set()
    offenders: list[str] = []
    for record in _scan_imports(_PACKAGE_ROOT):
        dependency = record.imported.split(".", 1)[0]
        owner = OPTIONAL_IMPORT_OWNERS.get(dependency)
        if owner is None:
            continue
        seen.add(dependency)
        if record.importer != owner or not record.inside_function:
            offenders.append(record.describe())

    assert seen == set(OPTIONAL_IMPORT_OWNERS)
    assert sorted(offenders) == []


@pytest.mark.local_serial
def test_runtime_imports_without_optional_voice_dependencies() -> None:
    blocked = sorted(OPTIONAL_IMPORT_OWNERS)
    script = "\n".join(
        (
            "import importlib.abc",
            "import sys",
            f"BLOCKED = {blocked!r}",
            "class Blocker(importlib.abc.MetaPathFinder):",
            "    def find_spec(self, fullname, path=None, target=None):",
            "        if fullname.split('.', 1)[0] in BLOCKED:",
            "            raise ModuleNotFoundError(fullname)",
            "        return None",
            "sys.meta_path.insert(0, Blocker())",
            "import my_claude_code.runtime.bootstrap",
            "import my_claude_code.api.app",
        )
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_supported_messaging_facade_is_explicit() -> None:
    import my_claude_code.messaging as facade
    from my_claude_code.messaging.managed_protocols import (
        ManagedClaudeSessionManagerProtocol,
        ManagedClaudeSessionProtocol,
    )
    from my_claude_code.messaging.models import IncomingMessage, MessageScope
    from my_claude_code.messaging.platforms.ports import OutboundMessenger

    expected = {
        "IncomingMessage": IncomingMessage,
        "ManagedClaudeSessionManagerProtocol": ManagedClaudeSessionManagerProtocol,
        "ManagedClaudeSessionProtocol": ManagedClaudeSessionProtocol,
        "MessageScope": MessageScope,
        "OutboundMessenger": OutboundMessenger,
    }

    assert set(facade.__all__) == set(expected)
    assert all(getattr(facade, name) is value for name, value in expected.items())


def test_message_tree_mutability_stays_behind_its_facade() -> None:
    import my_claude_code.messaging.trees as facade

    for internal_owner in {
        "MessageNode",
        "MessageTree",
        "TreeQueueProcessor",
        "TreeRepository",
    }:
        assert internal_owner not in facade.__all__
        assert not hasattr(facade, internal_owner)


def _module_paths(package_root: Path) -> dict[str, Path]:
    return {
        _module_name(package_root, path): path for path in package_root.rglob("*.py")
    }


def _module_name(package_root: Path, path: Path) -> str:
    relative = path.relative_to(package_root)
    module_parts = (
        relative.parent.parts
        if path.name == "__init__.py"
        else relative.with_suffix("").parts
    )
    return ".".join((package_root.name, *module_parts))


def _scan_imports(package_root: Path) -> list[ImportRecord]:
    module_paths = _module_paths(package_root)
    modules = set(module_paths)
    records: list[ImportRecord] = []
    for importer, path in sorted(module_paths.items()):
        visitor = _ImportVisitor(
            importer=importer,
            importer_is_package=path.name == "__init__.py",
            modules=modules,
            path=path.relative_to(package_root.parent).as_posix(),
        )
        visitor.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        records.extend(visitor.records)
    return records


def _resolve_import_from_base(
    *,
    importer: str,
    importer_is_package: bool,
    level: int,
    module: str | None,
) -> str | None:
    if level == 0:
        return module
    package_parts = importer.split(".")
    if not importer_is_package:
        package_parts.pop()
    parents_to_remove = level - 1
    if parents_to_remove > len(package_parts):
        return None
    if parents_to_remove:
        del package_parts[-parents_to_remove:]
    if module is not None:
        package_parts.extend(module.split("."))
    return ".".join(package_parts) or None


def _top_level_package(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != _PACKAGE_NAME:
        return None
    return parts[1]


def _ownership_roots(modules: set[str], package_name: str) -> set[str]:
    roots: set[str] = set()
    for module in modules:
        parts = module.split(".")
        if len(parts) >= 2 and parts[0] == package_name:
            roots.add(parts[1])
    return roots


def _legacy_first_party_import_offenders(
    records: list[ImportRecord],
    owner_names: set[str],
) -> list[str]:
    offenders = [
        record.describe()
        for record in records
        if record.imported.split(".", 1)[0] in owner_names
    ]
    return sorted(offenders)


def _provider_backchannel_offenders(provider_root: Path) -> list[str]:
    offenders: list[str] = []
    for path in sorted(provider_root.rglob("*.py")):
        relative_path = path.relative_to(provider_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                arguments = (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
                offenders.extend(
                    f"{relative_path}:{argument.lineno}: untyped provider collaborator"
                    for argument in arguments
                    if argument.arg == "provider"
                    and _annotation_is_any(argument.annotation)
                )
            if (
                path.name != "provider.py"
                and isinstance(node, ast.Attribute)
                and node.attr.startswith("_")
                and _is_provider_reference(node.value)
            ):
                offenders.append(
                    f"{relative_path}:{node.lineno}: private provider member "
                    f"{node.attr} outside provider.py"
                )
    return sorted(offenders)


def _annotation_is_any(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    return any(
        (isinstance(node, ast.Name) and node.id == "Any")
        or (isinstance(node, ast.Attribute) and node.attr == "Any")
        for node in ast.walk(annotation)
    )


def _is_provider_reference(expression: ast.expr) -> bool:
    return (isinstance(expression, ast.Name) and expression.id == "provider") or (
        isinstance(expression, ast.Attribute)
        and isinstance(expression.value, ast.Name)
        and expression.value.id == "self"
        and expression.attr == "_provider"
    )


def _ancestor_facade_offenders(
    records: list[ImportRecord],
    packages: set[str],
) -> list[str]:
    offenders = [
        record.describe()
        for record in records
        if record.imported in packages
        and record.importer.startswith(f"{record.imported}.")
    ]
    return sorted(offenders)


def _cyclic_components(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    index = 0
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[tuple[str, ...]] = []

    def visit(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for successor in sorted(graph[node]):
            if successor not in indices:
                visit(successor)
                lowlinks[node] = min(lowlinks[node], lowlinks[successor])
            elif successor in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[successor])

        if lowlinks[node] != indices[node]:
            return
        component: list[str] = []
        while True:
            member = stack.pop()
            on_stack.remove(member)
            component.append(member)
            if member == node:
                break
        if len(component) > 1 or node in graph[node]:
            components.append(tuple(sorted(component)))

    for node in sorted(graph):
        if node not in indices:
            visit(node)
    return sorted(components)


def _write_module(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_config_mirrors_the_failure_kinds_it_cannot_import():
    """`config` is a leaf package, so it repeats the kind names by hand.

    A hand-maintained list that mirrors another file drifts -- a kind added to
    FailureKind would be rejected by settings validation as "unknown", and a
    kind removed would stay quietly accepted. Pinned in both directions,
    because only one of those two failures is loud.
    """
    from my_claude_code.config.constants import FAILURE_KIND_NAMES
    from my_claude_code.core.failures import FailureKind

    assert {kind.value for kind in FailureKind} == FAILURE_KIND_NAMES


def test_config_mirrors_the_rotation_policies_it_cannot_import():
    """The proxy chain store rotates on the credential engine's own four names.

    ``config`` may not import ``providers`` either, so the names are repeated
    in ``config.constants`` and pinned here in both directions. The failure
    this guards against is not a crash: it is two rotation controls on the
    same dashboard, one for credentials and one for proxies, quietly meaning
    different things by the same word.

    Also pinned: the trigger vocabulary the chain store offers is exactly the
    failure kinds ``config`` knows about, in the enum's own declaration order,
    so the Proxying page can never show ten chips or twelve.
    """
    from my_claude_code.config.constants import (
        FAILURE_KIND_NAMES,
        ROTATION_POLICY_ALIASES,
        ROTATION_POLICY_ORDER,
    )
    from my_claude_code.config.proxy_chains import TRIGGER_KIND_ORDER
    from my_claude_code.core.failures import FailureKind
    from my_claude_code.providers.runtime.config import CREDENTIAL_ROTATION_POLICIES

    assert (
        set(ROTATION_POLICY_ORDER) | set(ROTATION_POLICY_ALIASES)
        == CREDENTIAL_ROTATION_POLICIES
    )
    assert set(ROTATION_POLICY_ALIASES.values()) <= set(ROTATION_POLICY_ORDER)
    assert set(TRIGGER_KIND_ORDER) == FAILURE_KIND_NAMES
    assert tuple(kind.value for kind in FailureKind) == TRIGGER_KIND_ORDER


def test_config_mirrors_the_cooldown_modes_it_cannot_import():
    """``RATE_LIMIT_COOLDOWN_MODE`` is validated in ``config`` and applied in
    ``core``, and ``config`` may not import ``core``.

    Same leaf-package rule, same both-directions pin, and the same asymmetry:
    a mode added to the policy but missing here would be rejected by settings
    validation as unknown -- loud -- while a mode removed from the policy but
    left here would be quietly accepted and then mean nothing at all. The
    default has to be one of them, in both files.
    """
    from my_claude_code.config.constants import (
        RATE_LIMIT_COOLDOWN_MODE_DEFAULT,
        RATE_LIMIT_COOLDOWN_MODE_NAMES,
    )
    from my_claude_code.core.rate_limit import (
        DEFAULT_RATE_LIMIT_COOLDOWN_MODE,
        RATE_LIMIT_COOLDOWN_MODES,
    )

    assert RATE_LIMIT_COOLDOWN_MODE_NAMES == RATE_LIMIT_COOLDOWN_MODES
    assert RATE_LIMIT_COOLDOWN_MODE_DEFAULT == DEFAULT_RATE_LIMIT_COOLDOWN_MODE
    assert RATE_LIMIT_COOLDOWN_MODE_DEFAULT in RATE_LIMIT_COOLDOWN_MODES


def test_config_mirrors_the_fetch_concurrency_modes_it_cannot_import():
    """``PROXY_FETCH_CONCURRENCY_MODE`` is validated in ``config`` and applied
    in ``application``, and ``config`` may not import ``application``.

    Same leaf-package rule, same both-directions pin, same asymmetry: a mode
    added to the sweep but missing here would be rejected by settings
    validation as unknown -- loud -- while a mode removed from the sweep but
    left here would be quietly accepted and then mean nothing at all.
    """
    from my_claude_code.application.proxy_fetch import (
        DEFAULT_FETCH_CONCURRENCY_MODE,
        FETCH_CONCURRENCY_MODES,
    )
    from my_claude_code.config.constants import (
        PROXY_FETCH_CONCURRENCY_MODE_DEFAULT,
        PROXY_FETCH_CONCURRENCY_MODE_NAMES,
    )

    assert PROXY_FETCH_CONCURRENCY_MODE_NAMES == FETCH_CONCURRENCY_MODES
    assert PROXY_FETCH_CONCURRENCY_MODE_DEFAULT == DEFAULT_FETCH_CONCURRENCY_MODE
    assert PROXY_FETCH_CONCURRENCY_MODE_DEFAULT in FETCH_CONCURRENCY_MODES


def test_config_mirrors_the_check_depths_it_cannot_import():
    """``PROXY_FETCH_CHECK_DEPTH`` is validated in ``config`` and applied in
    ``application.proxy_check``.

    Both directions, and one extra assertion that is the whole safety argument
    of the setting: the *sweep's* default is ``tls``, while ``check_proxy``'s
    own parameter default stays ``request`` -- so every caller that does not
    ask (Test, Add, "Add all working", the background re-prober) is byte for
    byte what it was. A change that made those two the same value would silence
    the sweep's request or send a thousand of them, depending which way it went.
    """
    import inspect

    from my_claude_code.application.proxy_check import (
        CHECK_DEPTH_REQUEST,
        CHECK_DEPTHS,
        DEFAULT_FETCH_CHECK_DEPTH,
        check_proxy,
    )
    from my_claude_code.config.constants import (
        PROXY_FETCH_CHECK_DEPTH_DEFAULT,
        PROXY_FETCH_CHECK_DEPTH_NAMES,
    )

    assert PROXY_FETCH_CHECK_DEPTH_NAMES == CHECK_DEPTHS
    assert PROXY_FETCH_CHECK_DEPTH_DEFAULT == DEFAULT_FETCH_CHECK_DEPTH
    assert PROXY_FETCH_CHECK_DEPTH_DEFAULT in CHECK_DEPTHS

    default = inspect.signature(check_proxy).parameters["depth"].default
    assert default == CHECK_DEPTH_REQUEST
    assert default != DEFAULT_FETCH_CHECK_DEPTH


def test_config_mirrors_the_non_registry_harnesses_it_cannot_import():
    """``config`` validates ``harness_surfaces`` and ``core`` classifies clients.

    Neither ``config`` nor ``core`` may import the other, so
    ``NON_REGISTRY_HARNESS_IDS`` and ``NON_REGISTRY_HARNESS_LABELS`` are
    mirrored in ``config.constants`` and pinned here in both directions.
    """
    from my_claude_code.config.constants import (
        NON_REGISTRY_HARNESS_IDS as CONFIG_IDS,
    )
    from my_claude_code.config.constants import (
        NON_REGISTRY_HARNESS_LABELS as CONFIG_LABELS,
    )
    from my_claude_code.config.constants import (
        SDK_HARNESS_IDS,
        SELECTABLE_SDK_HARNESS_IDS,
    )
    from my_claude_code.core.client_fingerprint import (
        NON_REGISTRY_HARNESS_IDS,
        NON_REGISTRY_HARNESS_LABELS,
        UNKNOWN_HARNESS,
    )

    assert CONFIG_IDS == NON_REGISTRY_HARNESS_IDS
    assert CONFIG_LABELS == NON_REGISTRY_HARNESS_LABELS
    assert set(SDK_HARNESS_IDS) == SELECTABLE_SDK_HARNESS_IDS
    assert SELECTABLE_SDK_HARNESS_IDS < NON_REGISTRY_HARNESS_IDS
    assert UNKNOWN_HARNESS not in SELECTABLE_SDK_HARNESS_IDS
    assert "script" not in SELECTABLE_SDK_HARNESS_IDS


def test_config_mirrors_the_tier_vocabulary_it_cannot_import():
    """Same leaf-package rule, same both-directions pin.

    ``config`` needs the tier names twice -- to validate the per-harness tier
    store, and to reserve the ``mcc`` provider id so a custom provider cannot
    shadow every alias -- and may not import ``core.tier_refs`` to get them.
    A name added on one side and not the other would either drop a tier from
    the store silently or leave the namespace unreserved.
    """
    from my_claude_code.config.constants import MODEL_TIER_NAMES, TIER_NAMESPACE
    from my_claude_code.core.tier_refs import (
        TIER_NAMESPACE as CORE_TIER_NAMESPACE,
    )
    from my_claude_code.core.tier_refs import (
        TIER_ORDER,
        ModelTier,
    )

    assert TIER_NAMESPACE == CORE_TIER_NAMESPACE
    assert set(MODEL_TIER_NAMES) == {tier.value for tier in ModelTier}
    assert tuple(tier.value for tier in TIER_ORDER) == MODEL_TIER_NAMES
