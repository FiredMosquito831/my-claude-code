"""Runtime capabilities consumed by the HTTP API adapter."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from my_claude_code.application.media.ports import MediaRuntimePort
from my_claude_code.application.model_metadata import ProviderModelRefreshResult
from my_claude_code.application.ports import RequestRuntimePort, TaskController
from my_claude_code.application.remote_ports import RemoteSessionPort
from my_claude_code.config.settings import Settings


class AdminRuntimePort(Protocol):
    """Runtime operations exposed by the local Admin API."""

    async def apply_admin_config(
        self, updates: Mapping[str, Any]
    ) -> dict[str, Any]: ...

    async def apply_admin_config_with(
        self, build: Callable[[Settings], Mapping[str, Any]]
    ) -> dict[str, Any]: ...

    def admin_status(self) -> dict[str, Any]: ...

    def loop_health_status(self) -> dict[str, Any]: ...

    def cached_model_ids(self) -> dict[str, frozenset[str]]: ...

    async def reload_providers(
        self,
        reason: str,
        *,
        refresh_provider_id: str | None = None,
        sweep: bool = True,
        rebuild_provider_ids: frozenset[str] | None = None,
    ) -> dict[str, Any]: ...

    async def test_provider(self, provider_id: str) -> dict[str, Any]: ...

    async def probe_custom_provider_dialect(
        self, provider_id: str
    ) -> dict[str, Any]: ...

    async def probe_custom_provider_media(
        self, provider_id: str, model: str = ""
    ) -> dict[str, Any]: ...

    async def probe_media_model_dialects(
        self,
        model_ref: str,
        operations: tuple[str, ...] = (),
        *,
        probe_voices: bool = False,
    ) -> dict[str, Any]: ...

    async def probe_provider_capabilities(
        self, provider_id: str, models: tuple[str, ...] = ()
    ) -> dict[str, Any]: ...

    def learned_facts_by_model(self) -> dict[str, list[dict[str, Any]]]: ...

    def recent_wire_surfaces(self) -> dict[str, Any]: ...

    def forget_learned_facts(
        self,
        provider_id: str,
        model_id: str = "",
        fact_kind: str = "",
        detail: str = "",
    ) -> int: ...

    def catalogue_refresh_status(self) -> dict[str, Any]: ...

    def discovery_status(self) -> dict[str, Any]: ...

    async def sync_connected_provider(
        self,
        provider_id: str,
        *,
        connected: bool | None = None,
        rebuild: bool = True,
        refresh: bool = True,
    ) -> ProviderModelRefreshResult: ...

    async def refresh_models(self) -> ProviderModelRefreshResult: ...

    async def marketplace_reads(
        self,
        provider_id: str,
        reads: tuple[str, ...],
        params: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict[str, Any]: ...

    async def request_restart(self) -> None: ...

    async def request_process_restart(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ApiServices:
    """Complete runtime boundary required to construct the API application."""

    requests: RequestRuntimePort
    admin: AdminRuntimePort
    tasks: TaskController
    # The media stacks (7.60.0). ``None`` answers every media endpoint 503,
    # which is what an app built without a runtime (a unit test) gets.
    media: MediaRuntimePort | None = None
    # Remote Control (/rc) runtime hub (8.53.0). ``None`` in unit apps without
    # a runtime answers 503 on /rc/* and /admin/api/rc/* cleanly.
    remote: RemoteSessionPort | None = None
