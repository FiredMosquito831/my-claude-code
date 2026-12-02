"""Composition-root wiring of provider collaborators into the pure API layer."""

import threading

_WIRING_LOCK = threading.Lock()
_WIRED = False


def wire_api_collaborators(*, force: bool = True) -> None:
    """Bind provider-owned implementations into API boundary ports/setters."""
    global _WIRED
    with _WIRING_LOCK:
        if _WIRED and not force:
            return

        from my_claude_code.api import (
            admin_proxy_routes,
            admin_routes,
            admin_usage_routes,
            credential_display,
            model_admin,
            request_pricing,
            route_status,
        )
        from my_claude_code.api.web_tools import (
            search_books,
            search_chain,
            search_key_charge,
            search_key_health,
        )
        from my_claude_code.providers.anthropic_oauth.auth import AnthropicOAuthAuth
        from my_claude_code.providers.anthropic_oauth.constants import (
            INFERENCE_SCOPE as ANTHROPIC_INFERENCE_SCOPE,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            AnthropicOAuthRefreshError,
            AnthropicOAuthUnavailableError,
            claude_code_oauth_account,
            claude_credentials_path,
            credential_viability,
            load_claude_code_tokens,
            load_tokens,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            add_or_update_account as add_anthropic_oauth_account,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            is_shared_credential as is_shared_anthropic_credential,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            load_accounts as load_anthropic_oauth_accounts,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            load_tokens_for as load_anthropic_tokens_for,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            managed_store_path as anthropic_oauth_store_path,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            quarantine_managed_store as quarantine_anthropic_oauth_store,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            refresh_tokens as refresh_anthropic_oauth_tokens,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            remove_account as remove_anthropic_oauth_account,
        )
        from my_claude_code.providers.anthropic_oauth.credentials import (
            write_back_enabled as anthropic_write_back_enabled,
        )
        from my_claude_code.providers.anthropic_oauth.loopback import (
            AnthropicOAuthLoopbackUnavailableError,
            loopback_login_status,
            start_loopback_login,
        )
        from my_claude_code.providers.anthropic_oauth.oauth_login import (
            AnthropicOAuthLoginError,
            build_authorize_url,
            generate_pkce_verifier,
            split_pasted_code,
        )
        from my_claude_code.providers.anthropic_oauth.oauth_login import (
            exchange_code as exchange_anthropic_oauth_code,
        )
        from my_claude_code.providers.anthropic_oauth.rate_limit_headers import (
            OBSERVER as ANTHROPIC_RATE_LIMIT_OBSERVER,
        )
        from my_claude_code.providers.anthropic_oauth.shared import (
            FALLBACK_SLOT as ANTHROPIC_FALLBACK_SLOT,
        )
        from my_claude_code.providers.anthropic_oauth.shared import (
            current_platform as anthropic_shared_platform,
        )
        from my_claude_code.providers.antigravity_oauth.credentials import (
            load_accounts as load_antigravity_accounts,
        )
        from my_claude_code.providers.chatgpt_oauth.browser_login import (
            ChatGPTOAuthBrowserUnavailableError,
            browser_login_status,
            start_browser_login,
        )
        from my_claude_code.providers.chatgpt_oauth.codex_catalogue import (
            latest_live_codex_catalogue,
            load_codex_catalogue,
            load_codex_models_cache,
            retired_entries,
        )
        from my_claude_code.providers.chatgpt_oauth.credentials import (
            DEFINITIVE_REFRESH_STATUSES as CHATGPT_DEFINITIVE_REFRESH_STATUSES,
        )
        from my_claude_code.providers.chatgpt_oauth.credentials import (
            ChatGPTOAuthError,
            ChatGPTOAuthRefreshError,
            chatgpt_write_back_enabled,
            import_codex_cli_tokens,
            stored_chatgpt_plan_type,
        )
        from my_claude_code.providers.chatgpt_oauth.credentials import (
            force_refresh_managed_chatgpt_oauth_credentials as force_refresh_chatgpt_oauth_credentials,
        )
        from my_claude_code.providers.chatgpt_oauth.credentials import (
            load_chatgpt_accounts as load_chatgpt_oauth_accounts,
        )
        from my_claude_code.providers.chatgpt_oauth.credentials import (
            remove_chatgpt_account as remove_chatgpt_oauth_account,
        )
        from my_claude_code.providers.chatgpt_oauth.oauth_login import (
            CHATGPT_OAUTH_DEVICE_VERIFICATION_URL,
            _initiate_device_auth,
            exchange_device_auth_for_tokens,
        )
        from my_claude_code.providers.chatgpt_oauth.oauth_login import (
            ChatGPTOAuthLoginError as ChatGPTOAuthLoginFlowError,
        )
        from my_claude_code.providers.chatgpt_oauth.response_headers import (
            OBSERVER as CHATGPT_RESPONSE_OBSERVER,
        )
        from my_claude_code.providers.commandcode import (
            commandcode_uses_anthropic_messages,
        )
        from my_claude_code.providers.credential_rotation import (
            QUOTA_BENCH_REASON,
            CredentialRotationState,
            credential_failure_class,
        )
        from my_claude_code.providers.failure_policy import (
            classify_provider_failure,
            is_quota_error,
            quota_failure,
        )
        from my_claude_code.providers.oauth_account_store import ORIGIN_CLAUDE_CODE
        from my_claude_code.providers.oauth_names import (
            account_name as oauth_account_name,
        )
        from my_claude_code.providers.oauth_ownership import (
            MODE_NATIVE as OAUTH_MODE_NATIVE,
        )
        from my_claude_code.providers.oauth_ownership import (
            MODE_SHARED as OAUTH_MODE_SHARED,
        )
        from my_claude_code.providers.oauth_ownership import (
            last_decision as oauth_last_decision,
        )
        from my_claude_code.providers.oauth_ownership import (
            read_only_reason as oauth_read_only_reason,
        )
        from my_claude_code.providers.openai_chat import (
            CLIENT_FAMILY_ORDER,
            cached_declared_http_endpoints,
            cached_provider_http_endpoints,
            catalogue_discovered_surfaces,
            catalogue_surface,
            declared_surfaces_for,
            learned_effort_values,
            learned_surface_last_confirmed,
            preferred_surface_refusal_time,
            surface_profile_for,
        )
        from my_claude_code.providers.rate_limit import ProviderRateLimiter
        from my_claude_code.providers.recovery import region_refusal_on_cause_chain
        from my_claude_code.providers.runtime.config import (
            direct_exit_refusal,
            masked_exit_for,
        )
        from my_claude_code.providers.runtime.factory import oauth_account_ids
        from my_claude_code.providers.runtime.litellm_prices import (
            litellm_media_card,
            litellm_rate_card,
        )
        from my_claude_code.providers.runtime.models_dev import (
            cross_provider_match,
            declared_modalities_lookup,
            declared_modalities_tiered,
            model_audio_prices_tiered,
            model_context_length_tiered,
            model_display_facts_lookup,
            model_output_limit_tiered,
            model_output_modalities_tiered,
            model_prices_tiered,
            model_reasoning_capability_tiered,
            model_tool_call_tiered,
            model_vision_tiered,
            models_dev_api_hosts,
            models_dev_cache_path,
            models_dev_describes_provider,
            models_dev_knowledge,
            models_dev_type_lookup,
            read_models_dev_cache,
        )
        from my_claude_code.providers.runtime.openrouter_catalogue import (
            listed_write_1h_per_million,
            openrouter_live_write_1h_price,
        )
        from my_claude_code.providers.runtime.usage_reads import (
            eligible_oauth_accounts,
            is_default_credential_resolver,
            live_observer_snapshots,
            perform_account_reads,
            perform_read,
        )

        admin_proxy_routes.set_proxy_exit_collaborators(
            direct_refusal=direct_exit_refusal,
            masked_exit=masked_exit_for,
        )
        admin_usage_routes.set_usage_read_collaborators(
            eligible_accounts=eligible_oauth_accounts,
            default_resolver_check=is_default_credential_resolver,
            observer_snapshots=live_observer_snapshots,
            single_read=perform_read,
            account_reads=perform_account_reads,
            api_hosts=models_dev_api_hosts,
        )
        credential_display.set_oauth_account_ids_lookup(oauth_account_ids)
        model_admin.set_model_admin_collaborators(
            commandcode_messages=commandcode_uses_anthropic_messages,
            client_family_order=CLIENT_FAMILY_ORDER,
            declared_http_endpoints=cached_declared_http_endpoints,
            provider_http_endpoints=cached_provider_http_endpoints,
            discovered_surfaces=catalogue_discovered_surfaces,
            surface_resolver=catalogue_surface,
            declared_surfaces=declared_surfaces_for,
            effort_values=learned_effort_values,
            surface_last_confirmed=learned_surface_last_confirmed,
            surface_refusal_time=preferred_surface_refusal_time,
            surface_profile=surface_profile_for,
            cross_match=cross_provider_match,
            modalities_lookup=declared_modalities_lookup,
            modalities_tiered=declared_modalities_tiered,
            context_length_tiered=model_context_length_tiered,
            display_facts_lookup=model_display_facts_lookup,
            output_limit_tiered=model_output_limit_tiered,
            output_modalities_tiered=model_output_modalities_tiered,
            prices_tiered=model_prices_tiered,
            reasoning_capability_tiered=model_reasoning_capability_tiered,
            tool_call_tiered=model_tool_call_tiered,
            vision_tiered=model_vision_tiered,
            cache_path=models_dev_cache_path,
            describes_provider=models_dev_describes_provider,
            knowledge=models_dev_knowledge,
            type_lookup=models_dev_type_lookup,
        )
        request_pricing.set_pricing_catalog_readers(
            litellm_card=litellm_rate_card,
            litellm_media=litellm_media_card,
            models_dev_prices=model_prices_tiered,
            models_dev_audio_prices=model_audio_prices_tiered,
            models_dev_cache_reader=read_models_dev_cache,
            openrouter_listed_write_1h=listed_write_1h_per_million,
            openrouter_live_write_1h=openrouter_live_write_1h_price,
        )
        route_status.set_oauth_credential_readers(
            chatgpt_accounts=load_chatgpt_oauth_accounts,
            anthropic_accounts=load_anthropic_oauth_accounts,
            claude_code_tokens=load_claude_code_tokens,
            anthropic_viability=credential_viability,
            antigravity_accounts=load_antigravity_accounts,
        )
        search_books.set_search_books_collaborators(
            rotation_state_cls=CredentialRotationState,
            rate_limiter_cls=ProviderRateLimiter,
            quota_error_check=is_quota_error,
            quota_failure_builder=quota_failure,
        )
        search_chain.set_search_chain_collaborators(
            failure_classifier=classify_provider_failure,
        )
        search_key_charge.set_search_key_charge_collaborators(
            failure_classifier=credential_failure_class,
            region_refusal_checker=region_refusal_on_cause_chain,
        )
        search_key_health.set_search_key_health_collaborators(
            quota_bench_reason=QUOTA_BENCH_REASON,
        )
        admin_routes.set_admin_oauth_collaborators(
            anthropic_auth_cls=AnthropicOAuthAuth,
            anthropic_inference_scope=ANTHROPIC_INFERENCE_SCOPE,
            anthropic_refresh_error=AnthropicOAuthRefreshError,
            anthropic_unavailable_error=AnthropicOAuthUnavailableError,
            anthropic_claude_code_account=claude_code_oauth_account,
            anthropic_claude_credentials_path=claude_credentials_path,
            anthropic_load_claude_code_tokens=load_claude_code_tokens,
            anthropic_load_tokens=load_tokens,
            anthropic_add_account=add_anthropic_oauth_account,
            anthropic_is_shared=is_shared_anthropic_credential,
            anthropic_load_accounts=load_anthropic_oauth_accounts,
            anthropic_load_tokens_for=load_anthropic_tokens_for,
            anthropic_store_path=anthropic_oauth_store_path,
            anthropic_quarantine_store=quarantine_anthropic_oauth_store,
            anthropic_refresh_tokens=refresh_anthropic_oauth_tokens,
            anthropic_remove_account=remove_anthropic_oauth_account,
            anthropic_write_back=anthropic_write_back_enabled,
            anthropic_loopback_error=AnthropicOAuthLoopbackUnavailableError,
            anthropic_loopback_status=loopback_login_status,
            anthropic_start_loopback=start_loopback_login,
            anthropic_login_error=AnthropicOAuthLoginError,
            anthropic_authorize_url=build_authorize_url,
            anthropic_pkce_verifier=generate_pkce_verifier,
            anthropic_split_code=split_pasted_code,
            anthropic_exchange_code=exchange_anthropic_oauth_code,
            anthropic_rate_limit_observer=ANTHROPIC_RATE_LIMIT_OBSERVER,
            anthropic_fallback_slot=ANTHROPIC_FALLBACK_SLOT,
            anthropic_platform=anthropic_shared_platform,
            chatgpt_browser_error=ChatGPTOAuthBrowserUnavailableError,
            chatgpt_browser_status=browser_login_status,
            chatgpt_start_browser=start_browser_login,
            chatgpt_latest_live_catalogue=latest_live_codex_catalogue,
            chatgpt_load_catalogue=load_codex_catalogue,
            chatgpt_load_models_cache=load_codex_models_cache,
            chatgpt_retired_entries=retired_entries,
            chatgpt_definitive_statuses=CHATGPT_DEFINITIVE_REFRESH_STATUSES,
            chatgpt_oauth_error=ChatGPTOAuthError,
            chatgpt_refresh_error=ChatGPTOAuthRefreshError,
            chatgpt_write_back=chatgpt_write_back_enabled,
            chatgpt_import_codex=import_codex_cli_tokens,
            chatgpt_plan_type=stored_chatgpt_plan_type,
            chatgpt_force_refresh=force_refresh_chatgpt_oauth_credentials,
            chatgpt_load_accounts=load_chatgpt_oauth_accounts,
            chatgpt_remove_account=remove_chatgpt_oauth_account,
            chatgpt_device_url=CHATGPT_OAUTH_DEVICE_VERIFICATION_URL,
            chatgpt_init_device=_initiate_device_auth,
            chatgpt_exchange_device=exchange_device_auth_for_tokens,
            chatgpt_login_error=ChatGPTOAuthLoginFlowError,
            chatgpt_response_observer=CHATGPT_RESPONSE_OBSERVER,
            origin_claude_code=ORIGIN_CLAUDE_CODE,
            account_name_fn=oauth_account_name,
            mode_native=OAUTH_MODE_NATIVE,
            mode_shared=OAUTH_MODE_SHARED,
            last_decision_fn=oauth_last_decision,
            read_only_reason_fn=oauth_read_only_reason,
            masked_exit_fn=masked_exit_for,
        )
        _WIRED = True


def ensure_api_collaborators_wired() -> None:
    """Wire API collaborators once if not yet wired."""
    if not _WIRED:
        wire_api_collaborators(force=False)
