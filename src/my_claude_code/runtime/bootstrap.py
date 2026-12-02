"""Single production composition root for the FCC server."""

import os
from collections.abc import Callable
from pathlib import Path

from my_claude_code.api.app import create_app
from my_claude_code.api.ports import ApiServices
from my_claude_code.config.logging_config import (
    RAW_DIAGNOSTICS_LOG_FILENAME,
    configure_logging,
    configure_raw_diagnostics,
)
from my_claude_code.config.paths import server_log_path
from my_claude_code.config.settings import Settings
from my_claude_code.messaging.transcription import TranscriptionService
from my_claude_code.messaging.voice import Transcriber
from my_claude_code.providers.media.registry import MEDIA_REGISTRY
from my_claude_code.providers.nvidia_nim.voice import NvidiaNimTranscriber
from my_claude_code.providers.runtime.discovery import live_connected_provider_ids

from .api_wiring import wire_api_collaborators
from .application import ApplicationRuntime, RestartCallback
from .asgi import RuntimeASGIApp
from .harness_catalogues import HarnessCatalogueFanoutPublisher
from .listener_guard import ListeningSocket
from .provider_manager import ProviderRuntimeManager
from .remote.hub import RemoteRuntimeHub
from .windows_accept import install_keep_accepting


def build_asgi_app(
    settings: Settings,
    restart_callback: RestartCallback | None = None,
    process_restart_callback: RestartCallback | None = None,
    startup_failed_callback: Callable[[], None] | None = None,
    serving_predicate: Callable[[], bool] | None = None,
    listener_lost_callback: Callable[[], None] | None = None,
    listening_socket: ListeningSocket | None = None,
) -> RuntimeASGIApp:
    """Construct the complete server application and its resource owner."""
    wire_api_collaborators()
    log_path = Path(os.getenv("LOG_FILE", server_log_path()))
    configure_logging(
        log_path,
        level=settings.log_level,
        verbose_third_party=settings.log_raw_api_payloads,
        retain_files=settings.server_log_retain_files,
    )
    # After ``configure_logging``, which removes every sink and would take this
    # one with it. Beside the server log, so ``LOG_FILE`` moves both, and inert
    # -- no file, no sink -- unless one of the raw settings is on.
    configure_raw_diagnostics(
        log_path.with_name(RAW_DIAGNOSTICS_LOG_FILENAME),
        sse=settings.log_raw_sse_events,
        payloads=settings.log_raw_api_payloads,
        cli=settings.log_raw_cli_diagnostics,
        upstream=settings.log_raw_upstream_bytes,
        retain_files=settings.server_log_retain_files,
    )
    # After logging, so its one line lands in server.log; before uvicorn makes
    # its event loop, which is all the Windows accept fix needs. A no-op on
    # every other platform. See runtime/windows_accept.py.
    install_keep_accepting()
    provider_manager = ProviderRuntimeManager(
        settings,
        connected_provider_ids=live_connected_provider_ids,
        model_catalog_publisher=HarnessCatalogueFanoutPublisher(),
    )
    remote_hub = RemoteRuntimeHub(settings)
    runtime = ApplicationRuntime(
        provider_manager,
        transcriber=_create_transcriber(settings),
        restart_callback=restart_callback,
        process_restart_callback=process_restart_callback,
        remote_hub=remote_hub,
    )
    remote_hub.set_messaging_target_provider(runtime.rc_messaging_targets)
    services = ApiServices(
        requests=provider_manager,
        admin=runtime,
        tasks=runtime,
        media=MEDIA_REGISTRY,
        remote=remote_hub,
    )
    return RuntimeASGIApp(
        create_app(services),
        runtime,
        startup_failed_callback=startup_failed_callback,
        serving_predicate=serving_predicate,
        listener_lost_callback=listener_lost_callback,
        listening_socket=listening_socket,
    )


def _create_transcriber(settings: Settings) -> Transcriber | None:
    if not settings.voice_note_enabled:
        return None
    if settings.whisper_device == "nvidia_nim":
        return NvidiaNimTranscriber(
            model=settings.whisper_model,
            api_key=settings.nvidia_nim_api_key,
        )
    return TranscriptionService(
        model=settings.whisper_model,
        device=settings.whisper_device,
        huggingface_api_key=settings.huggingface_api_key,
    )
