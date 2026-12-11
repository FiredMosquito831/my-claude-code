"""Admin export endpoint: stream analytics in JSON / CSV / XLSX / TXT.

Loopback-guarded like the other admin routes. The endpoint streams the entire
matching row set (bypassing the 500-row page cap) as a ``StreamingResponse``
fed by a synchronous generator. Starlette iterates that generator in a worker
threadpool, so SQLite work stays off the event loop and a large export never
loads the whole table into memory.
"""

import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from my_claude_code.api import raw_diagnostics
from my_claude_code.api.admin_websearch_routes import get_websearch_log_store
from my_claude_code.application.search_jobs import is_search
from my_claude_code.config.settings import Settings
from my_claude_code.core import export as export_engine
from my_claude_code.core import request_log
from my_claude_code.core.request_log import (
    MatchedRows,
    RequestLogStore,
    store_from_settings_off_loop,
)
from my_claude_code.core.success_reasons import REQUEST_STATUS_FILTER_VALUES
from my_claude_code.websearch.analytics import WebSearchLogStore

from .admin_routes import answer_from_search, require_loopback_admin
from .credential_display import credential_name_index
from .dependencies import get_settings

router = APIRouter()

_WEBSEARCH_BODY_FIELDS = frozenset({"input", "output", "provider_config"})


def _parse_bound(value: str | None, name: str) -> float | None:
    """Accept an ISO timestamp or an epoch-seconds float for since/until."""
    if value is None or not value.strip():
        return None
    text = value.strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"invalid {name} timestamp: {value!r}",
        ) from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


async def _request_store(settings: Settings) -> RequestLogStore | None:
    """Resolve the store for an export route, off the event loop (L-06)."""
    return await store_from_settings_off_loop(settings)


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _disabled_response() -> StreamingResponse:
    return StreamingResponse(
        export_engine.render_json_object({"enabled": False}),
        media_type=export_engine.media_type("json"),
    )


def _render(
    fmt: export_engine.Format,
    rows: Iterator[dict[str, Any]],
    columns: list[str],
    headers: list[str],
    filename: str,
    exported_at: str,
    *,
    txt_widths: list[int] | None = None,
) -> Iterator[bytes]:
    if fmt == "json":
        return export_engine.render_json_array(rows)
    if fmt == "csv":
        return export_engine.render_csv(rows, columns, headers)
    if fmt == "xlsx":
        return export_engine.render_xlsx(rows, columns, headers)
    return export_engine.render_txt(
        rows,
        columns,
        headers,
        title=f"Export {filename}",
        summary=f"Exported {exported_at}",
        widths=txt_widths,
    )


def _stream(
    fmt: export_engine.Format,
    rows: Iterator[dict[str, Any]],
    columns: list[str],
    headers: list[str],
    filename: str,
    exported_at: str,
    *,
    txt_widths: list[int] | None = None,
) -> StreamingResponse:
    body = _render(
        fmt, rows, columns, headers, filename, exported_at, txt_widths=txt_widths
    )
    return StreamingResponse(
        body,
        media_type=export_engine.media_type(fmt),
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def stream_export(
    fmt: export_engine.Format,
    rows: Iterator[dict[str, Any]],
    columns: list[str],
    headers: list[str],
    filename: str,
    exported_at: str,
    *,
    txt_widths: list[int] | None = None,
) -> StreamingResponse:
    """The one streaming path every export takes, for the request detail too.

    7.121.0: the per-request raw-diagnostics export renders through exactly
    these renderers, so its four formats are the Analytics export's four.
    """

    return _stream(
        fmt, rows, columns, headers, filename, exported_at, txt_widths=txt_widths
    )


@router.get("/admin/api/export")
async def export_analytics(
    request: Request,
    format: str = Query(..., description="json | csv | xlsx | txt"),
    scope: str = Query(..., description="requests | websearch"),
    fields: str | None = Query(None, description="comma-separated field ids"),
    group_by: str | None = Query(
        None, description="comma-separated group dimensions, in output order"
    ),
    since: str | None = Query(None, description="ISO timestamp or epoch seconds"),
    until: str | None = Query(None, description="ISO timestamp or epoch seconds"),
    provider: str | None = Query(None),
    model: str | None = Query(None),
    status: str | None = Query(None),
    endpoint: str | None = Query(None),
    key: str | None = Query(None),
    q: str | None = Query(None),
    local: str | None = Query(
        None, description="all | hide | only -- locally answered requests"
    ),
    harness: str | None = Query(None, description="comma-separated harness names"),
    session: str | None = Query(None, description="conversation id or its prefix"),
    folder: str | None = Query(None, description="a full folder path, or part of one"),
    exit: str | None = Query(None, description="part of an exit's label"),
    door: str | None = Query(None, description="websearch door filter"),
    tool_kind: str | None = Query(None, description="websearch tool_kind filter"),
    route_id: str | None = Query(None, description="websearch route_id filter"),
    empty_only: bool = Query(False, description="websearch empty-results filter"),
    settings: Settings = Depends(get_settings),
    websearch_store: WebSearchLogStore = Depends(get_websearch_log_store),
):
    """Stream an analytics export in the requested format and scope.

    ``group_by`` empty (or absent) produces a flat detail export; otherwise the
    server groups with the requested dimensions in order.
    """
    require_loopback_admin(request)
    try:
        fmt = export_engine.validate_format(format)
        scp = export_engine.validate_scope(scope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    since_epoch = _parse_bound(since, "since")
    until_epoch = _parse_bound(until, "until")
    group_by_list = _split_csv(group_by)

    if scp == export_engine.ATTEMPT_SCOPE:
        return await _attempt_export(
            request,
            fmt,
            fields,
            group_by_list,
            since_epoch=since_epoch,
            until_epoch=until_epoch,
            provider=provider,
            model=model,
            status=status,
            endpoint=endpoint,
            key=key,
            q=q,
            local=local,
            harness=harness,
            session=session,
            folder=folder,
            exit=exit,
            settings=settings,
        )
    if scp == export_engine.REQUEST_SCOPE:
        return await _request_export(
            request,
            fmt,
            fields,
            group_by_list,
            since_epoch=since_epoch,
            until_epoch=until_epoch,
            provider=provider,
            model=model,
            status=status,
            endpoint=endpoint,
            key=key,
            q=q,
            local=local,
            harness=harness,
            session=session,
            folder=folder,
            exit=exit,
            settings=settings,
        )
    return _websearch_export(
        fmt,
        fields,
        group_by_list,
        since_epoch=since_epoch,
        until_epoch=until_epoch,
        provider=provider,
        status=status,
        door=door,
        tool_kind=tool_kind,
        route_id=route_id,
        empty_only=empty_only,
        q=q,
        store=websearch_store,
    )


async def _search_rows(
    request: Request, store: RequestLogStore, filters: dict[str, Any]
) -> MatchedRows | None:
    """The rows an export's search matched, from that search's one pass (7.91.1).

    ``None`` without a search, and the export reads exactly as it did. With
    one, the pass runs on the search pool -- the same pass the page that asked
    for the export already ran, so an export of the current search reads no
    body again -- and the export's own streaming reads only those rows.
    """

    if not is_search(filters.get("q")):
        return None
    return await answer_from_search(request, store, filters, lambda matched: matched)


async def _request_export(
    request: Request,
    fmt: export_engine.Format,
    fields: str | None,
    group_by_list: list[str],
    *,
    since_epoch: float | None,
    until_epoch: float | None,
    provider: str | None,
    model: str | None,
    status: str | None,
    endpoint: str | None,
    key: str | None,
    q: str | None,
    local: str | None,
    harness: str | None,
    session: str | None,
    folder: str | None,
    exit: str | None,
    settings: Settings,
) -> StreamingResponse:
    store = await _request_store(settings)
    if store is None:
        return _disabled_response()
    # Same vocabulary as the dashboard's own filter, from the same constant: a
    # sub-label the Requests page can select has to be one the export of that
    # page accepts, or the download would silently be a different population.
    if status is not None and status not in REQUEST_STATUS_FILTER_VALUES:
        raise HTTPException(status_code=422, detail="Invalid status filter")
    # The dashboard always sends ``local`` and sends ``harness`` whenever one
    # is picked, and until 6.54.0 FastAPI dropped both silently, so a download
    # disagreed with the table it was taken from. Validated the same way
    # ``status`` is: an unknown value is a typo, not "everything".
    if local is not None and local not in request_log.LOCAL_FILTER_VALUES:
        raise HTTPException(status_code=422, detail="Invalid local filter")
    selected = (
        _split_csv(fields)
        if fields is not None
        else list(export_engine.DEFAULT_REQUEST_FIELDS)
    )
    try:
        export_engine.validate_fields(export_engine.REQUEST_SCOPE, selected)
        dims = export_engine.validate_group_by(
            export_engine.REQUEST_SCOPE, group_by_list
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    raw_requested = export_engine.RAW_DIAGNOSTICS_FIELD in selected
    if raw_requested and dims:
        # A request's own log lines have no group total; a silently ignored
        # field would hand back a file without what was asked for.
        raise HTTPException(
            status_code=400,
            detail=(
                "Raw diagnostics are one request's own log lines and cannot be "
                "grouped: clear Group by, or untick Raw diagnostics."
            ),
        )

    exported_at = datetime.now(UTC).isoformat()
    filename = export_engine.export_filename(
        export_engine.REQUEST_SCOPE, fmt, exported_at
    )
    matched = await _search_rows(
        request,
        store,
        {
            "provider": provider,
            "model": model,
            "status": status,
            "endpoint": endpoint,
            "key": key,
            "since": since_epoch,
            "until": until_epoch,
            "q": q,
            "local": local,
            "harness": harness,
            "session": session,
            "folder": folder,
            "exit": exit,
        },
    )

    if dims:
        select, names = export_engine.request_aggregate_sql(selected, dims)
        derived = export_engine.request_aggregate_derived_columns(selected)
        output_columns = names + [column for column in derived if column not in names]
        iterator = store.iter_export_aggregates(
            select=select,
            names=names,
            group_by=dims,
            provider=provider,
            model=model,
            status=status,
            endpoint=endpoint,
            key=key,
            since=since_epoch,
            until=until_epoch,
            q=q,
            local=local,
            harness=harness,
            session=session,
            folder=folder,
            exit=exit,
            matched=matched,
        )

        def agg_rows() -> Iterator[dict[str, Any]]:
            for row in iterator:
                export_engine.compute_request_aggregate_derived(row, selected)
                yield {column: row.get(column) for column in output_columns}

        headers = output_columns
        return _stream(fmt, agg_rows(), headers, headers, filename, exported_at)

    sql_columns = export_engine.request_detail_columns(selected)
    derived_columns = export_engine.request_detail_derived_columns(selected)
    output_columns = sql_columns + derived_columns
    headers = export_engine.request_detail_headers(output_columns)
    need_bodies = export_engine.requires_request_bodies(selected)
    row_filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since_epoch,
        "until": until_epoch,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
        "matched": matched,
    }
    key_names = credential_name_index()

    if raw_requested:
        # The raw path opens its own passes over the same rows; the ordinary
        # iterator is not built at all, so no connection is opened for nothing.
        # ``row_filters`` is the same thirteen values, spelled once for the two
        # helpers; the ordinary call below spells them out because the origin
        # filter-arity guard counts keyword call sites
        # (tests/core/test_request_log_origin_filters.py), and this dict is
        # pinned to the whole filter set there.
        return await _stream_with_raw_diagnostics(
            store,
            fmt,
            selected,
            output_columns,
            headers,
            filename,
            exported_at,
            row_args={
                "columns": sql_columns,
                "need_bodies": need_bodies,
                "need_ladder": "ladder" in selected,
                "need_exits": "exit" in selected,
                **row_filters,
            },
            key_names=key_names,
            settings=settings,
        )

    # Spelled out rather than ``**row_filters``: the origin filter-arity guard
    # counts keyword call sites, so the one this function owns bypasses nothing.
    iterator = store.iter_export_rows(
        columns=sql_columns,
        need_bodies=need_bodies,
        # The ladder columns come from ``request_attempts``, which no export
        # SQL joins; the store fills them per page when they were asked for.
        need_ladder="ladder" in selected,
        # The Exit columns (7.88.0) come from ``request_attempts`` the same way.
        need_exits="exit" in selected,
        provider=provider,
        model=model,
        status=status,
        endpoint=endpoint,
        key=key,
        since=since_epoch,
        until=until_epoch,
        q=q,
        local=local,
        harness=harness,
        session=session,
        folder=folder,
        exit=exit,
        matched=matched,
    )

    def detail_rows() -> Iterator[dict[str, Any]]:
        for row in iterator:
            export_engine.compute_request_detail_derived(row, selected, key_names)
            yield {column: row.get(column) for column in output_columns}

    return _stream(fmt, detail_rows(), output_columns, headers, filename, exported_at)


def _matched_request_ids(
    store: RequestLogStore, row_args: dict[str, Any], limit: int
) -> list[str] | None:
    """The ids the export will hold, or ``None`` past ``limit``.

    Read through the same iterator and filters as the export itself, so the
    bound counts exactly the rows the file would carry.
    """

    only_ids: dict[str, Any] = dict(row_args)
    only_ids.update(
        columns=["id", "ts_epoch", "stream"],
        need_bodies=False,
        need_ladder=False,
        need_exits=False,
    )
    rows = store.iter_export_rows(**only_ids)
    ids: list[str] = []
    try:
        for row in rows:
            ids.append(str(row["id"]))
            if len(ids) > limit:
                return None
    finally:
        rows.close()
    return ids


async def _stream_with_raw_diagnostics(
    store: RequestLogStore,
    fmt: export_engine.Format,
    selected: list[str],
    output_columns: list[str],
    headers: list[str],
    filename: str,
    exported_at: str,
    *,
    row_args: dict[str, Any],
    key_names: dict[str, str] | None,
    settings: Settings,
) -> StreamingResponse:
    """The request export with the Raw diagnostics group (7.121.0).

    Everything that can refuse runs before the first byte: the 200-request
    scope bound, the one read of the log window into a temporary file, XLSX's
    cell limit and TXT's column sizing. A refusal is a 4xx/5xx with a sentence;
    a file is never written short. The rows themselves are the ordinary export
    rows plus one cell per raw kind, read from the request detail's own reader.
    """

    limit = export_engine.RAW_DIAGNOSTICS_MAX_REQUESTS
    ids = await asyncio.to_thread(_matched_request_ids, store, row_args, limit)
    if ids is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Raw diagnostics read every request's lines out of the log files, "
                f"so one export holds at most {limit} requests and this filter "
                f"matches more. Narrow the filter or the period, or export one "
                f"request from its detail."
            ),
        )
    flags = raw_diagnostics.raw_settings_from(settings)
    columns = dict(
        zip(
            raw_diagnostics.RAW_KINDS,
            export_engine.RAW_DIAGNOSTICS_COLUMNS,
            strict=True,
        )
    )
    try:
        bulk = await asyncio.to_thread(
            raw_diagnostics.prepare_bulk_raw,
            raw_diagnostics.current_sources(),
            ids,
            flags,
            columns,
        )
    except raw_diagnostics.RawScanRefused as refusal:
        raise HTTPException(
            status_code=refusal.status, detail=refusal.message
        ) from None

    def rows_with_raw() -> Iterator[dict[str, Any]]:
        iterator = store.iter_export_rows(**row_args)
        try:
            for row in iterator:
                export_engine.compute_request_detail_derived(row, selected, key_names)
                row.update(bulk.cells(row))
                yield {column: row.get(column) for column in output_columns}
        finally:
            iterator.close()

    widths: list[int] | None = None
    try:
        if fmt == "xlsx":
            longest, where = await asyncio.to_thread(_longest_raw_cell, rows_with_raw())
            raw_diagnostics.check_xlsx_cells(longest, where)
        elif fmt == "txt":
            widths = await asyncio.to_thread(
                export_engine.txt_column_widths,
                rows_with_raw(),
                output_columns,
                headers,
            )
    except raw_diagnostics.RawScanRefused as refusal:
        bulk.close()
        raise HTTPException(
            status_code=refusal.status, detail=refusal.message
        ) from None
    except BaseException:
        bulk.close()
        raise

    def streamed() -> Iterator[dict[str, Any]]:
        try:
            yield from rows_with_raw()
        finally:
            bulk.close()

    return _stream(
        fmt,
        streamed(),
        output_columns,
        headers,
        filename,
        exported_at,
        txt_widths=widths,
    )


def _longest_raw_cell(rows: Iterator[dict[str, Any]]) -> tuple[int, str]:
    longest = 0
    where = ""
    for row in rows:
        for column in export_engine.RAW_DIAGNOSTICS_COLUMNS:
            value = row.get(column)
            if isinstance(value, str) and len(value) > longest:
                longest = len(value)
                where = (
                    f"request {row.get('id')}'s "
                    f"{export_engine.request_detail_headers([column])[0]} cell"
                )
    return longest, where


async def _attempt_export(
    request: Request,
    fmt: export_engine.Format,
    fields: str | None,
    group_by_list: list[str],
    *,
    since_epoch: float | None,
    until_epoch: float | None,
    provider: str | None,
    model: str | None,
    status: str | None,
    endpoint: str | None,
    key: str | None,
    q: str | None,
    local: str | None,
    harness: str | None,
    session: str | None,
    folder: str | None,
    exit: str | None,
    settings: Settings,
) -> StreamingResponse:
    """Stream one row per route attempt, joined to its request's dimensions.

    Validated exactly like ``_request_export``: same status vocabulary, same
    ``local`` vocabulary, same 400 on an unknown field. The filters mean the
    same thing here because the store applies them to ``requests`` with the
    same predicate builder -- an attempt is exported exactly when the request
    it belongs to would have been.
    """
    store = await _request_store(settings)
    if store is None:
        return _disabled_response()
    # Same vocabulary as the dashboard's own filter, from the same constant: a
    # sub-label the Requests page can select has to be one the export of that
    # page accepts, or the download would silently be a different population.
    if status is not None and status not in REQUEST_STATUS_FILTER_VALUES:
        raise HTTPException(status_code=422, detail="Invalid status filter")
    if local is not None and local not in request_log.LOCAL_FILTER_VALUES:
        raise HTTPException(status_code=422, detail="Invalid local filter")
    selected = (
        _split_csv(fields)
        if fields is not None
        else list(export_engine.DEFAULT_ATTEMPT_FIELDS)
    )
    try:
        export_engine.validate_fields(export_engine.ATTEMPT_SCOPE, selected)
        export_engine.validate_group_by(export_engine.ATTEMPT_SCOPE, group_by_list)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    exported_at = datetime.now(UTC).isoformat()
    filename = export_engine.export_filename(
        export_engine.ATTEMPT_SCOPE, fmt, exported_at
    )
    output_columns = export_engine.attempt_output_columns(selected)
    headers = export_engine.attempt_detail_headers(output_columns)
    filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since_epoch,
        "until": until_epoch,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
    }
    matched = await _search_rows(request, store, filters)
    iterator = store.iter_export_attempt_rows(**filters, matched=matched)

    key_names = credential_name_index()

    def attempt_rows() -> Iterator[dict[str, Any]]:
        for row in iterator:
            export_engine.compute_attempt_detail_derived(row, selected, key_names)
            # Projected to the output columns last, which is also what drops
            # the private params blob the derived pass read.
            yield {column: row.get(column) for column in output_columns}

    return _stream(fmt, attempt_rows(), output_columns, headers, filename, exported_at)


@router.get("/admin/api/websearch/export")
async def export_websearch_analytics(
    request: Request,
    format: str = Query("json", description="json | csv | xlsx | txt"),
    fields: str | None = Query(None, description="comma-separated field ids"),
    group_by: str | None = Query(
        None, description="comma-separated group dimensions, in output order"
    ),
    since: str | None = Query(None, description="ISO timestamp or epoch seconds"),
    until: str | None = Query(None, description="ISO timestamp or epoch seconds"),
    provider: str | None = Query(None),
    status: str | None = Query(None),
    door: str | None = Query(None),
    tool_kind: str | None = Query(None),
    route_id: str | None = Query(None),
    empty_only: bool = Query(False),
    q: str | None = Query(None),
    websearch_store: WebSearchLogStore = Depends(get_websearch_log_store),
) -> StreamingResponse:
    """Stream a web-search analytics export honoring capture/redaction rules."""
    require_loopback_admin(request)
    try:
        fmt = export_engine.validate_format(format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return _websearch_export(
        fmt,
        fields,
        _split_csv(group_by),
        since_epoch=_parse_bound(since, "since"),
        until_epoch=_parse_bound(until, "until"),
        provider=provider,
        status=status,
        door=door,
        tool_kind=tool_kind,
        route_id=route_id,
        empty_only=empty_only,
        q=q,
        store=websearch_store,
    )


def _websearch_export(
    fmt: export_engine.Format,
    fields: str | None,
    group_by_list: list[str],
    *,
    since_epoch: float | None,
    until_epoch: float | None,
    provider: str | None,
    status: str | None,
    door: str | None = None,
    tool_kind: str | None = None,
    route_id: str | None = None,
    empty_only: bool = False,
    q: str | None,
    store: WebSearchLogStore,
) -> StreamingResponse:
    if store is None:
        return _disabled_response()
    selected = (
        _split_csv(fields)
        if fields is not None
        else list(export_engine.DEFAULT_WEBSEARCH_FIELDS)
    )
    try:
        export_engine.validate_fields(export_engine.WEBSEARCH_SCOPE, selected)
        dims = export_engine.validate_group_by(
            export_engine.WEBSEARCH_SCOPE, group_by_list
        )
        detail_only = export_engine.websearch_detail_only_fields(selected)
        if dims and detail_only:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"fields {detail_only!r} cannot be aggregated; drop them "
                    "or clear Group by"
                ),
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    exported_at = datetime.now(UTC).isoformat()
    filename = export_engine.export_filename(
        export_engine.WEBSEARCH_SCOPE, fmt, exported_at
    )

    if dims:
        select, names = export_engine.websearch_aggregate_sql(selected, dims)
        derived = export_engine.websearch_aggregate_derived_columns(selected)
        output_columns = names + [column for column in derived if column not in names]
        iterator = store.iter_export_aggregates(
            select=select,
            names=names,
            group_by=dims,
            provider=provider,
            status=status,
            door=door,
            tool_kind=tool_kind,
            route_id=route_id,
            empty_only=empty_only,
            q=q,
            since_epoch=since_epoch,
            until_epoch=until_epoch,
        )

        def agg_rows() -> Iterator[dict[str, Any]]:
            for row in iterator:
                export_engine.compute_websearch_aggregate_derived(row, selected)
                yield {column: row.get(column) for column in output_columns}

        return _stream(
            fmt, agg_rows(), output_columns, output_columns, filename, exported_at
        )

    columns = export_engine.websearch_detail_columns(selected)
    derived_columns = export_engine.websearch_detail_derived_columns(selected)
    output_columns = columns + derived_columns
    headers = export_engine.websearch_detail_headers(output_columns)
    include_content = (
        bool(_WEBSEARCH_BODY_FIELDS.intersection(selected)) and store.log_bodies_enabled
    )
    iterator = store.iter_export_rows(
        columns=columns,
        include_content=include_content,
        provider=provider,
        status=status,
        door=door,
        tool_kind=tool_kind,
        route_id=route_id,
        empty_only=empty_only,
        q=q,
        since_epoch=since_epoch,
        until_epoch=until_epoch,
    )

    key_names = credential_name_index()

    def detail_rows() -> Iterator[dict[str, Any]]:
        for row in iterator:
            export_engine.compute_websearch_detail_derived(row, key_names, selected)
            yield {column: row.get(column) for column in output_columns}

    return _stream(fmt, detail_rows(), output_columns, headers, filename, exported_at)
