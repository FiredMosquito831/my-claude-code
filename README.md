<div align="center">

<img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/logo-lockup.png" alt="My Claude Code — a local LLM proxy and model router for AI coding agents" width="420">

# My Claude Code

**A local multi-provider LLM proxy, model router and control plane for AI coding agents.** Claude Code, Codex, OpenCode, Gemini CLI, Crush, Cline, Goose, Aider, Kimi Code, Qwen Code, Command Code, OpenClaw, Hermes Agent, Droid, Pi, Kilo, Roo Code, Antigravity and the desktop apps (Claude Desktop, Codex desktop, LM Studio, Warp, VS Code's Copilot endpoint) all point at one address and share one control panel: routing tiers with fallback chains, reasoning controls, credential rotation and health, a vision adapter, a native web-search tool proxy, learned provider quirks, cost with provenance, and a full request log — in front of every provider below. Claude Code is one first-class client here, not the frame around everything else.

[![Latest release](https://img.shields.io/github/v/release/FiredMosquito831/my-claude-code?style=for-the-badge&label=release&color=2ea44f)](https://github.com/FiredMosquito831/my-claude-code/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/FiredMosquito831/my-claude-code/tests.yml?branch=main&style=for-the-badge&label=CI)](https://github.com/FiredMosquito831/my-claude-code/actions/workflows/tests.yml)
[![License: AGPL v3 or commercial](https://img.shields.io/badge/License-AGPL%20v3%20or%20commercial-blue.svg?style=for-the-badge)](LICENSE)
[![Windows, macOS, Linux](https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-4c566a.svg?style=for-the-badge)](#install)
[![PyPI](https://img.shields.io/pypi/v/my-claude-code?style=for-the-badge&logo=pypi&logoColor=white&label=PyPI)](https://pypi.org/project/my-claude-code/)
[![npm](https://img.shields.io/npm/v/@firedmosquito831/my-claude-code?style=for-the-badge&logo=npm&label=npm)](https://www.npmjs.com/package/@firedmosquito831/my-claude-code)

[![npm downloads, all time](https://img.shields.io/npm/d18m/@firedmosquito831/my-claude-code?style=for-the-badge&logo=npm&label=npm%20downloads&color=cb3837)](https://www.npmjs.com/package/@firedmosquito831/my-claude-code)
[![npm downloads, last week](https://img.shields.io/npm/dw/@firedmosquito831/my-claude-code?style=for-the-badge&logo=npm&label=npm%20weekly&color=cb3837)](https://www.npmjs.com/package/@firedmosquito831/my-claude-code)
[![PyPI downloads, all time](https://img.shields.io/pepy/dt/my-claude-code?style=for-the-badge&logo=pypi&logoColor=white&label=PyPI%20downloads&color=3775a9)](https://pepy.tech/projects/my-claude-code)

[Install](#install) · [What is MCC?](#what-is-my-claude-code) · [Capabilities](#capabilities) · [Usage Guide](docs/USAGE.md) · [All docs](docs/README.md)

<img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/pic.png" alt="Claude Code running through the My Claude Code local proxy, with the routing dashboard alongside" width="760">

<em>Claude Code running through the My Claude Code proxy. Every other agent below uses the same server.</em>

</div>

---

**Contents** — [Install](#install) · [What is MCC?](#what-is-my-claude-code) · [Capabilities](#capabilities) · [How it works](#how-it-works) · [Coding agents](#coding-agents) · [Model Providers](#model-providers) · [Dashboard](#dashboard) · [Configuration reference](#configuration-reference) · [Development](#development) · [Project links](#project-links) · [License](#license) · [Project history](#project-history)

---

## Install

**Pick one.** Every route ends at the same server, the same dashboard and the same configuration directory, and installs `mcc-server` plus the 18 `mcc-*` agent launchers on your `PATH`.

| Route | Command or download |
| --- | --- |
| **Windows desktop app** | [`MyClaudeCode-Setup-windows-x86_64.exe`](https://github.com/FiredMosquito831/my-claude-code/releases/latest/download/MyClaudeCode-Setup-windows-x86_64.exe) |
| **Linux desktop app** (Ubuntu 22.04+/Debian 12+) | [`MyClaudeCode-linux-x86_64.deb`](https://github.com/FiredMosquito831/my-claude-code/releases/latest/download/MyClaudeCode-linux-x86_64.deb) |
| **Linux desktop app** (Fedora/Arch/no root) | [`MyClaudeCode-linux-x86_64.tar.gz`](https://github.com/FiredMosquito831/my-claude-code/releases/latest/download/MyClaudeCode-linux-x86_64.tar.gz) |
| **macOS desktop app** (universal) | [`MyClaudeCode-macos-universal.dmg`](https://github.com/FiredMosquito831/my-claude-code/releases/latest/download/MyClaudeCode-macos-universal.dmg) |
| **Windows server** (Command Prompt) | `curl -fsSL -o "%TEMP%\install-mcc.cmd" https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/scripts/install.cmd && "%TEMP%\install-mcc.cmd"` |
| **Windows server** (PowerShell) | `& ([scriptblock]::Create((irm "https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/scripts/install.ps1")))` |
| **Linux / macOS / WSL server** | `curl -fsSL "https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/scripts/install.sh" \| sh` |
| **npm** (any platform, server + app) | `npm install -g @firedmosquito831/my-claude-code` |
| **npx** (run without installing) | `npx @firedmosquito831/my-claude-code` |
| **PyPI** (you already manage Python 3.14) | `uv tool install my-claude-code` — or `pip install my-claude-code` |

`npm install -g` and `npx … install` read the machine before they install anything: they always install the server through the same digest-verified script as the one-liners, and where there is a desktop session — Windows and macOS always, Linux with `DISPLAY` or `WAYLAND_DISPLAY` — they also install the **native desktop application** for that platform (the `setup.exe` silently and per-user, the `.dmg` into `~/Applications`, the `.deb` — whose one `sudo dpkg -i` line they print rather than run — or the tarball's per-user installer), each verified against `SHA256SUMS-desktop-shell.txt` from the same release before it is run. Over SSH, in CI, on a headless box or in WSL without a display they install the server alone and print the one line saying why; `--server-only`, `--desktop-only`, `--no-desktop`, `--yes-sudo` and `MCC_NPM_INSTALL=server|desktop|both|none` override the guess, and `npx … --version` still installs nothing.

**The PyPI route is the one that assumes something.** `uv tool install my-claude-code` and `pip install my-claude-code` fetch the same wheel as everything else, but they are the only routes that do not provision anything for you: MCC requires **Python 3.14**, and pip will refuse rather than half-install on anything older. Take this route if you already manage Python environments and would rather MCC lived in yours; take a one-liner otherwise, since those install uv and a managed 3.14 before they install the server.

Those download links always resolve to the newest release. Each desktop download's SHA-256 is in `SHA256SUMS-desktop-shell.txt` on the [latest release](https://github.com/FiredMosquito831/my-claude-code/releases/latest) page. The desktop app installs the server for you on first launch if it is not there yet; the server one-liners are the right choice on a headless box, a VPS, over SSH, or inside WSL, where there is no tray to draw into.

**Then close and reopen your terminal.** The installer adds `~/.local/bin` to your `PATH`, and a shell that was already open cannot see it — this is the single most common reason `mcc-server` looks "not found" straight after a successful install. Check with `mcc-server --version`.

### Your first five minutes

1. **Start it and open the dashboard.** `mcc-server`, then <http://127.0.0.1:8082/admin> (the desktop app does both for you).
2. **Add a provider key.** On the **Providers** page, find your provider, click **Configure**, paste the key, then **Validate** and **Apply**. **OpenCode Zen needs none for its free models:** since 7.78.0 a fresh install already routes Mythos, Fable, Opus and Sonnet to `opencode/muse-spark-1.3-contributor-free` (free, no key), and the OpenCode Zen card says *Free models ready*. `MODEL` and Haiku still point at NVIDIA NIM, so they need a key or a new model.
3. **Point the tiers at a model.** On the **Model Config** page set `MODEL` and, if you want per-tier routing, `MODEL_MYTHOS` / `MODEL_FABLE` / `MODEL_OPUS` / `MODEL_SONNET` / `MODEL_HAIKU`, each with a fallback chain.
4. **Launch an agent.** `mcc-claude`, `mcc-codex`, `mcc-opencode`, `mcc-gemini` … or press **Configure** on the **Coding agents** page for a desktop app such as Claude Desktop.

### What the installer does, and what it cannot do

It installs `uv` if missing (and replaces one older than the `>=0.11.0` floor in `pyproject.toml`); installs **Python 3.14.0 through `uv`**, so no system Python is needed and none is used; downloads the latest release wheel and **verifies the SHA-256 GitHub publishes for it**; installs MCC into an isolated tool environment; puts every `mcc-*` command on your `PATH`; creates the configuration home; and, with `--desktop` (`-Desktop`), the desktop app too. Add `--dry-run` to see it all without changing anything, or `--version 6.57.0` to pin a release.

**Since 7.1.0 every install restarts the server, by default.** The install command stops the one server bound to the `PORT` of the configuration directory it is installing for, by that server's exact process ids, installs, starts `mcc-server` again, and waits until `/health` answers — and then opens the **desktop app**, when one is installed on this machine and is not already running. Every other My Claude Code server on the machine is listed and left running, and a port held by something that is not ours is reported rather than touched. `--no-restart` (`-NoRestart`) never stops a running server; `--no-start` (`-NoStart`, or `MCC_INSTALL_NO_START=1`) stops and starts nothing; `--no-desktop` (`-NoDesktop`, or `MCC_INSTALL_NO_DESKTOP=1`) leaves the app alone. `--restart` / `-Restart` is still accepted and now does nothing. See [Updating](docs/USAGE.md#the-installer-restarts-the-server).

Since 6.82.0 the dashboard's **Update** button runs that same command, so there is one update path and not two. The new version is built beside the running one, run once to prove it works, and swapped in by two directory renames — the server is down for the stop, the rename and the start, not for the download and the dependency resolve — and if it never answers `/health` the previous version is put back and started. `install.cmd --version 6.63.0` now fetches the installer that shipped with 6.63.0 rather than today's, and `MCC_INSTALL_REF` points it at a branch. See [One update path](docs/USAGE.md#one-update-path).

It **cannot** install `curl` on Linux/macOS/WSL — it names the exact `apt-get`/`dnf`/`pacman`/`apk`/`brew` line for your machine and stops. Everything else it needs is already there: Windows 10/11 with the built-in PowerShell 5.1+ (the published `irm ... | iex` one-liner runs under the default execution policy; only a *saved* `.\install.ps1` needs `-ExecutionPolicy Bypass`, which is exactly what `scripts/install.cmd` passes for you — that is why the Command Prompt route leads the table and can never meet an execution-policy refusal. It needs `curl.exe`, which ships with Windows 10 1803+ and Windows 11, and it keeps the downloaded script in `%TEMP%` when a run fails), a POSIX shell elsewhere, and network access to GitHub releases and `astral.sh`. `HTTPS_PROXY`/`HTTP_PROXY`/`NO_PROXY` are honoured throughout. **No Node, no Python, no git required.** The desktop app's own prerequisites travel with its packages — the Windows installer bootstraps WebView2, the `.deb` declares `webkit2gtk` in its `Depends`, macOS needs nothing. It does **not** install Claude Code, Codex or any other agent: those are third-party tools you install yourself, and a launcher whose agent is missing prints that agent's own install command and exits.

### Update and uninstall

- **Update:** the dashboard shows your version, announces releases and installs them with checksum verification — or just re-run the install command, which always fetches the newest release.
- **Uninstall:** one line, and it verifies every MCC command is gone before it reports success — or `mcc uninstall` if you installed through npm. The desktop app is removed separately (Apps & Features, `sudo apt remove my-claude-code-desktop`, `./install-desktop.sh --uninstall`, or dragging the `.app` to the Trash).

```bash
curl -fsSL "https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/scripts/uninstall.sh" | sh
```

```powershell
& ([scriptblock]::Create((irm "https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/scripts/uninstall.ps1")))
```

### Four things that bite

- **Windows SmartScreen** flags the unsigned installer: **More info → Run anyway**. Machines with Smart App Control on cannot run it at all — use the PowerShell server one-liner instead.
- **macOS quarantines** the unsigned `.dmg`. After dragging the app across, run `xattr -d com.apple.quarantine "/Applications/My Claude Code.app"` once. Or take the server one-liner and let `mcc-desktop` fetch the same binary, which is never quarantined.
- **WSL has no tray.** `mcc-desktop` says so and refuses rather than pretending; install the server there and reach the dashboard in a Windows browser.
- **A pre-6.40.0 install lives in the legacy `~/.fcc` home.** The first start of 6.65.0 or later migrates it to `~/.mcc` for you — one atomic rename, nothing copied or merged — provided nothing is holding the directory open. Stop the server and quit the tray first; `mcc-migrate` runs the same move by hand, and it refuses while it can see a live server.

Longer versions of all of these, per platform: [Usage Guide → Install](docs/USAGE.md#2-install).

## What is My Claude Code?

**MCC is a local LLM gateway, proxy and model router for AI coding agents.** Instead of configuring providers, API keys, models, fallbacks, reasoning effort and spend tracking separately inside every coding tool you use, you point those tools at one address on your own machine and manage the routing layer once.

It runs entirely on your machine. It has no telemetry, phones home to nothing, and its only outbound traffic goes to the providers you configure. Your keys stay in one `.env` you own.

People use it as:

- a **Claude Code proxy and router**, sending Anthropic Messages traffic to cloud, subscription or local models;
- an **OpenCode, Crush, Cline, Goose, Aider or Kimi Code router**, sharing one set of models, credentials and fallback chains between them;
- a **Codex proxy**, over the OpenAI Responses API;
- a **Gemini CLI proxy**, over the Gemini API;
- a **local model gateway**, putting Ollama, LM Studio or llama.cpp behind the same address as everything else;
- a **multi-provider router** with fallback chains, credential rotation, health tracking, and per-request cost with provenance;
- a **web-search tool proxy**, fulfilling an agent's `web_search` tool at the router across 16 search providers;
- a **Remote Control interface** (`/rc`), letting you drive local coding agents from a phone or remote browser over Tailscale Serve, Tailnet Direct or Cloudflare Tunnel while `/admin` stays loopback-only ([Remote Control](docs/REMOTE-CONTROL.md));
- an **observability layer**, because every request through it is logged, priced and searchable afterwards.

MCC is an independent open-source project, not affiliated with Anthropic, OpenAI, Google or OpenCode. It is dual-licensed: AGPL-3.0-or-later, or a [commercial licence](COMMERCIAL-LICENSE.md). MCC itself is free; the models behind it may be free, paid, subscription-based or entirely local — that is your choice and your account.

## Capabilities

**Start here:** add one provider key on **Providers**, set your tiers on **Model Config**, then run `mcc-claude` (or whichever agent you use). A fresh install's Mythos, Fable, Opus and Sonnet tiers already work with no key at all, on OpenCode Zen's free model. Everything below is optional until you want it.

### Routing

| Capability | What it gives you | Where it lives | More |
| --- | --- | --- | --- |
| Model tiers | Fable, Opus, Sonnet and Haiku traffic each routed to a model you chose | **Model Config** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Fallback chains | An ordered list of stand-ins per tier, walked when a model errors, rate-limits or refuses; a model listed twice is tried twice, each listing judged when it is reached | **Model Config** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Per-agent tiers | A different tier map for Claude Code than for Codex or OpenCode | **Coding agents** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Pause a route | Take one provider/model pair out of rotation without deleting anything | **Model Config** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Vision adapter | Image requests diverted to a model that can see, with its own chain | **Model Config** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Describe mode | A blind tier keeps the request and gets each image *described* instead, cached per image | **Model Config** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Outbound image sizing | Pictures resized to a 1568 px long edge on the router's own copy, never your client's | automatic | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Tool-returned images | An image a *tool* returns reaches the model as a picture, not as base64 text | automatic | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |

### Reasoning and budgets

| Capability | What it gives you | Where it lives | More |
| --- | --- | --- | --- |
| Reasoning control | One effort setting translated into each provider's own reasoning dialect | **Model Config** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Adaptive reasoning on every door | `ADAPTIVE` asks the host to think as much as it decides it needs, and each door says that in the host's own words: Anthropic's `thinking: {"type":"adaptive"}` verbatim, an on/off field switched on where that is a different field from its effort one, the highest rung the host publishes where effort is all it has (a substitution, recorded as one), nothing at all where it parses no reasoning field; every request that does not ask for it is byte for byte unchanged | **Model Config** page | [Guide](docs/USAGE.md#reasoning-control) |
| Learned rejections | A reasoning field a model refused is remembered and not sent again | **Models** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| OpenCode Go reasoning | Go Chat preserves earlier thinking in its native field and sends `max` when the existing model checks allow it; an existing conversation's prefix cache can miss once after updating | **Model Config** page | [Guide](docs/USAGE.md#opencode-zen-and-opencode-go-what-mcc-sends-about-itself) |
| Prompt cache lifetime | Off by default (the client's own lifetimes go untouched); set minutes per tier and MCC sends the host's nearest lifetime at least that long — 5 min or 1 h on Anthropic and on Claude models through OpenRouter, `in_memory` or `24h` retention on Azure OpenAI; hosts that cache automatically (ChatGPT, Gemini, DeepSeek, Nous, NIM, Zen, …) get nothing | **Model Config** page | [Guide](docs/USAGE.md#prompt-cache-lifetime) |
| Prompt cache lifetime per provider or model | Override the lifetime on one provider's or one model's row (or force *From client* there); gateways that speak Anthropic's protocol — Command Code, OpenCode Zen's Messages door, custom Messages providers — get one only from such a row | **Models** page | [Guide](docs/USAGE.md#prompt-cache-lifetime) |
| Parallel tool calls on Responses | On by default: a Responses host (the ChatGPT subscription, and the shared transport OpenCode Zen and Go are served on) is asked for parallel tool calls, so the model can batch independent reads, greps and edits into one turn instead of serialising them; off sends one call per turn and restores every byte 8.14.3 sent; the Anthropic and Chat Completions doors have no such field and are unchanged | **Model Config** page | [Guide](docs/USAGE.md#responses-protocol) |
| Encrypted reasoning replay | Off by default: a Responses host's opaque `encrypted_content` is carried through your client's own transcript (`mcc:reasoning:v1:` in a thinking block's signature, or a standalone `redacted_thinking` block) and replayed as the reasoning item it came from, only to the exact provider, endpoint, account and model that minted it; no readable reasoning text is ever written back, and with it off every body is byte-identical to 8.15.1 | **Model Config** page | [Guide](docs/USAGE.md#encrypted-reasoning-replay) |
| Carrier provenance guard | Always on, no setting: a `mcc:reasoning:v1:` envelope is refused at every door that cannot have minted it — the Anthropic Messages family, the shared Responses transport, and the Chat Completions family (including the OpenRouter-dialect gateways) — and counted as `history_carrier_foreign`; readable reasoning is untouched and still crosses models and providers, and a body that carries no carrier is byte-identical to 8.16.0 | always on | [Guide](docs/USAGE.md#the-provenance-guard) |
| Carrier text recovery | Always on, no setting: where a Messages host declares it signs nothing (OpenCode Go's `/messages` door), a carrier-bearing `thinking` block keeps its readable summary and loses only the `signature` key, counted `history_carrier_stripped`; on a host that signs, the block is still dropped whole, because Anthropic refuses an unsigned `thinking` block — so the text is recovered exactly where the destination can accept it, and the strip is written into one request's outbound copy so a fallback never changes what a later turn to the original model sends | always on | [Guide](docs/USAGE.md#keeping-the-text-when-only-the-envelope-has-to-go) |
| Readable reasoning replay on Responses | On by default: an earlier turn's plain `thinking` text — or an assistant turn's top-level `reasoning_content` — is replayed to a Responses host as a summary-only `reasoning` input item, at the head of its own turn; a block whose encrypted carrier was refused still has its text replayed, because the envelope is host-bound and the text is not; the text never becomes output text and never a `think` tag, so the 7.58.1 echo class stays shut, and with it off every body is byte-identical to 8.16.3 | **Model Config** page | [Guide](docs/USAGE.md#readable-reasoning-replay-on-the-responses-door) |
| Structured reasoning details on Chat | Off by default: a Chat host that declares `structured_reasoning_details` — `open_router`, `nous_portal`, `kilo`, `cline`, `zenmux` — gets the wider preservation rules, so a detail carrying a `signature` keeps its opaque continuation as a `redacted_thinking` block instead of being flattened to text, a detail with no text is preserved instead of vanishing, and the readable text still reaches the client exactly once; every other Chat host is byte-identical either way, and off restores every byte 8.19.0 sent | **Model Config** page | [Guide](docs/USAGE.md#the-wider-reasoning-detail-rules-on-the-chat-door) |
| Carrier-surface drop count | Always on, no setting: the Chat and Gemini doors have no opaque field in either direction, so instead of inventing a carrier MCC counts every cell that drops one — a client's `reasoning_details` envelope, a `redacted_thinking` block the Chat door cannot hand over, a replayed `thought: true` part, a `thoughtSignature`, and a thought emitted with no signature — per door, per direction and per mode, under `carrier_surface_dropped` on the request row; counts only, absent when nothing dropped | always on | [Guide](docs/USAGE.md#the-carrier-surface-drop-is-now-counted) |
| Output token budgets | A ceiling per route, with a stated cost and an enforced range | **Limits & Resilience** page | [Guide](docs/USAGE.md#13-limits-and-resilience) |
| Minimum output allowance | A floor that stops a long prompt squeezing the reply to nothing | **Limits & Resilience** page | [Guide](docs/USAGE.md#13-limits-and-resilience) |
| Deadlines | A first-token deadline and a total deadline per route, so a silent model is a failure rather than a hang | **Limits & Resilience** page | [Guide](docs/USAGE.md#13-limits-and-resilience) |
| Deadline calculator | What each model on *your* chains actually gets, which is rarely the number in the box | **Limits & Resilience** page | [Guide](docs/USAGE.md#13-limits-and-resilience) |

### Providers and credentials

| Capability | What it gives you | Where it lives | More |
| --- | --- | --- | --- |
| every provider below | Cloud, subscription and local backends behind one address | **Providers** page | [below](#model-providers) |
| Custom providers | Any other OpenAI-compatible endpoint, added from the UI | **Providers** page | [Guide](docs/USAGE.md#8-providers-and-api-keys) |
| Multi-key rotation | Comma-separated keys per provider, four rotation policies, per-key health and usage | **Providers** page | [Guide](docs/USAGE.md#12-multi-key-rotation) |
| Credential health | Keys marked unhealthy only by the provider's own auth and rate-limit signals | **Limits & Resilience** page | [Guide](docs/USAGE.md#12-multi-key-rotation) |
| Chain benching | A model that 429s is benched for a while instead of being retried into the ground | **Limits & Resilience** page | [Guide](docs/USAGE.md#13-limits-and-resilience) |
| Capability probes | MCC checks what a model can actually do rather than trusting the catalogue | **Models** page | [Guide](docs/USAGE.md#8-providers-and-api-keys) |
| Learned facts | Every negative this install taught MCC, shown with its evidence, expiring on a clock, forgettable per row | **Models** page | [Guide](docs/USAGE.md#8-providers-and-api-keys) |
| Hourly catalogue refresh | Every usable provider's model list refetched in the background, with last/next times | **Models** page | [Guide](docs/USAGE.md#8-providers-and-api-keys) |
| The provider's own words | What each provider's model list says a model accepts and produces, its type and the endpoints that serve it, kept as published and shown with its source | **Models** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Every field with its source, your override and the default beside it | Each model is one table: every field's value, its source and rung, and on the rows you can override (context window, output limit, reasoning, the nine sampling parameters) your control with the default MCC would use always written under it; the *override(s) active* chip counts every key you set; same Save, same file | **Models** page | [Guide](docs/USAGE.md#one-table-per-model-value-source-override-default) |
| Everything known about one model | Each model's *Everything known* view shows what every source states about each field -- the provider's own list, OpenRouter's live list, models.dev's bucket, its OpenRouter copy and the cross-provider vote, LiteLLM's map (`MODEL_METADATA_LITELLM_ENABLED`, on by default, decoupled from billing), learned facts, your overrides and the vendor's own client -- beside the value MCC uses, and each source's own row verbatim; read on demand, shown only | **Models** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| When a model was published, when it retires, what it knows | Each model shows its publication day, retirement day, knowledge cutoff and description, provider's own list first (then OpenRouter's live list, models.dev, and LiteLLM's map when `MODEL_METADATA_LITELLM_ENABLED` is on), each badged with its source; shown only, never routed on | **Models** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| OpenRouter's live list for every provider | OpenRouter's own public model list fills what a model is (kind, image input, reasoning, tools) and, last, its numbers for every provider, matched by name; never overrides a provider or a models.dev bucket, never feeds routing; adds description, knowledge cutoff and listing date; `MODEL_METADATA_OPENROUTER_LIVE` turns it off | **Models** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| LiteLLM's model map for metadata | LiteLLM's `model_prices_and_context_window.json` extracts all `supports_*` flags, token limits, lifecycle dates/successors, reasoning fields, dialect hints, and extended unit/tier pricing sidecars after `models.dev` buckets and before OpenRouter reference/voting; `MODEL_METADATA_LITELLM_ENABLED` (on by default) is decoupled from billing (`COST_SOURCE_LITELLM_ENABLED`, also on by default) | **Models** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| First-class catalog discovery (opt-in) | `models.dev` and `litellm` serve as offline discovery sources (`discovery_mode`: `live_listing`, `models_dev`, `litellm`, `manual_only`, `hybrid`) plus opt-in `MODEL_DISCOVERY_CATALOG_SUPPLEMENT` (off by default, tagged *catalog-only (unverified on your key)*); hides `deprecated` from catalog discovery by default while keeping `beta`/`alpha` badges; custom providers can declare `models_dev_bucket`/`litellm_provider` or resolve unambiguous `base_url` hosts inside the existing metadata ladder | **Models** page | [Guide](docs/USAGE.md#catalogue-refresh-and-what-mcc-learned) |
| The provider's own numbers first | A model list's own context window, output limit, listed prices and reasoning or tool-call flags are used before models.dev, field by field; the Models page names the rung; request costs are priced exactly as before | **Models** page | [Guide](docs/USAGE.md#9-model-tiers-and-routing) |
| Model kinds, provider first | Each list offers only its own kind of model, read from the provider's own model list first, then models.dev, then the provider's type or endpoint names; the Models page names the rung that decided it | **Models** page | [Media routing](docs/MEDIA.md#which-lists-offer-a-model-7782) |
| Model visibility | Bulk show/hide/invert per provider, with one undoable report per action | **Models** page | [Guide](docs/USAGE.md#8-providers-and-api-keys) |
| Preferred wire surface (opt-in) | On providers with two or more wire surfaces, set a preferred door per coding agent (`harness_surfaces`), per provider, or per model (`preferred_surface`) while keeping the fallback ladder, view every discovered door, and keep your preference when a host refuses it | **Models** & **Coding agents** pages | [Guide](docs/USAGE.md#one-table-per-model-value-source-override-default) |
| Keep trying exits | A proxy chain whose provider limits per address moves a refused or dropped request to another exit on the same model, within your switch limit, and remembers the refused exits across saves; Forget exit memory per card | **Proxying** page | [Reference](docs/ROUTING-REFERENCE.md#keep-trying-exits-until-one-answers-7810) |
| Country refusals spare the key | A 403 refusing your country (`RegionError`) is about the address, not the key: it never locks a key out, on any route; the request still tries the next key, then the next model; the request detail and the Exit cell count *country refused* and *challenged* per attempt, older requests included | **Analytics** page | [Reference](docs/ROUTING-REFERENCE.md#a-country-refusal-is-not-charged-to-the-key-7960) |
| Faster proxy exits | `PROXY_KEEPALIVE_SECONDS` keeps an idle connection through each proxy exit open (60 recommended) so the next Chat Completions, Responses, Messages or non-streamed request skips the proxy and TLS handshakes; `PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES` makes the speed order prefer exits a real request succeeded through lately; both off (0) until you set them | **Limits & Resilience** page | [Reference](docs/ROUTING-REFERENCE.md#keep-alive-and-recency-7940) |
| Proxies on this computer | One press scans 127.0.0.1 for a proxy you already run (WARP proxy mode, ssh -D, Tor, gluetun, wireproxy) and offers each as a chain address; a login a listener asks for is stored owner-only and never shown again | **Proxying** page | [Reference](docs/ROUTING-REFERENCE.md#proxies-on-this-computer-7890) |
| Bring your own Tor | A tor you run on ports you choose: each SOCKS port becomes one named chain address (one identity), the card shows the matching torrc lines, **Check Tor** reads its status and **New Tor identity** sends one NEWNYM at most every 10 s; MCC never downloads or starts tor and never asks for a new identity by itself | **Proxying** page | [Reference](docs/ROUTING-REFERENCE.md#bring-your-own-tor-7900) |
| VPN accounts, gateways and proxy lists | A VPN's SOCKS5 hosts with its service login (NordVPN, PIA, IPVanish, TorGuard; Mullvad and IVPN inside their tunnels), a commercial gateway's N sessions (Bright Data datacenter/ISP, Oxylabs, IPRoyal, Decodo) or a provider's ip:port:user:pass list (Webshare) become named chain addresses; presets prefill each form from the vendor's documentation, logins and download links are stored owner-only and never shown, and a vendor list is fetched only on **Fetch now** or a schedule you switch on | **Proxying** page | [Reference](docs/ROUTING-REFERENCE.md#vpn-accounts-gateways-and-proxy-lists-7910) |
| WireGuard files MCC runs | A WireGuard file your VPN account exports (Proton VPN Free or Plus, Mullvad, IVPN, Surfshark, Windscribe, AirVPN, PIA's script, wgcf for WARP) becomes a named loopback SOCKS5 chain address: MCC runs the sha256-pinned wireproxy with it (downloaded only on **Download wireproxy**, or your own binary), with a random local login, no adapter, route change, service or administrator; Mullvad's and IVPN's in-tunnel proxies become one address each; **Start**/**Stop**/**Restart**, automatic restart with back-off off by default, and a gluetun guide for OpenVPN-only VPNs | **Proxying** page | [Reference](docs/ROUTING-REFERENCE.md#wireguard-runners-71080) |
| Where each exit comes out | `PROXY_CHECK_EXIT_IP_URL=provider` asks each provider's own host which address, country and WARP it saw, through the tunnel; entries sharing an exit are grouped, Keep one per exit pauses the duplicates, and Direct's own exit is shown where the chain would use it | **Proxying** page | [Reference](docs/ROUTING-REFERENCE.md#where-each-exit-comes-out-7890) |
| VPN, WARP and Tor, step by step | Which path fits what you have -- Proton VPN Free through the app, split tunnelling only MCC's program, a VPN account's or gateway's proxies, WARP's proxy mode, your own tor, or gluetun in Docker -- with the exact program to include and the gotchas | **Proxying** page | [Tutorial](docs/USAGE.md#tutorial-route-a-provider-through-a-vpn-warp-or-tor) |
| Per-model context window | Override the context window MCC extracted for one model; the provider's own figure stays shown beside it | **Models** page | [Guide](docs/USAGE.md#per-model-reasoning-and-output-preferences) |
| OAuth providers | Claude subscription (**not permitted by Anthropic**), ChatGPT, Google Antigravity (8.22.0 scaffold; **sign-in not available yet**), Kimi For Coding | **Providers** page | [OAuth providers](docs/OAUTH-PROVIDERS.md) |
| The InferHub page | A marketplace is not an ordinary provider: while InferHub has a key, its own page shows the account and balance read-only, the price profiles and which one each model is assigned, an offer explorer with the ceiling drawn as a dashed line, the last requests with their charged ask, and the market snapshot — with the profile's ceiling sent on every attempt so you are never charged above it | **InferHub** page | [Guide](docs/USAGE.md#the-inferhub-page) |

### Agents

| Capability | What it gives you | Where it lives | More |
| --- | --- | --- | --- |
| 18 CLI launchers | One `mcc-*` command per agent that points it here and starts it (`--rc` opts into live Remote Control dual-sync) | terminal | [below](#coding-agents) |
| Remote Control (`/rc`) | Drive local agents or an interactive PTY from a phone or remote browser over Tailscale or Cloudflare Tunnel, with 60-second QR pairing and `RC_ALLOWED_DIRS` containment; `/admin` stays loopback-only | **Remote Control** page | [Remote Control](docs/REMOTE-CONTROL.md) |
| Install an agent from the dashboard | An **Install** button on each card that is not installed (CLI and desktop): the vendor's own installer first, npm only where it is the only way, Node.js installed first only when it is missing; the plan — every download, command, permission prompt and PATH or profile change — is shown before anything runs; never `sudo`, never an upgrade of your Node.js | **Coding agents** page | [Guide](docs/USAGE.md#install-an-agent-from-the-dashboard) |
| Desktop app **Configure** | MCC writes its keys into the one file each app reads, carrying every other byte through | **Coding agents** page | [Guide](docs/USAGE.md#6-point-a-desktop-app-here) |
| Undo, two ways | Remove MCC's keys, or restore the exact values MCC replaced | **Coding agents** page | [Guide](docs/USAGE.md#6-point-a-desktop-app-here) |
| Backups and diffs | A `.mcc-backup` before the first edit, a diff preview before every write, a drift badge after a hand-edit | **Coding agents** page | [Guide](docs/USAGE.md#6-point-a-desktop-app-here) |
| Generated catalogues | Each agent's model list carries real context windows, output ceilings, vision, tools and effort vocabulary | **Coding agents** page | [Guide](docs/USAGE.md#7-tutorial-connect-another-cli) |
| Request attribution | Analytics names the coding agent behind every request | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Headless control | `mcc-apps list \| status \| configure [--preview] \| undo [--restore]` | terminal | [Guide](docs/USAGE.md#6-point-a-desktop-app-here) |
| Other clients | Any OpenAI-, Anthropic- or Gemini-shaped client, plus VS Code and JetBrains ACP; an API reference with one runnable example per endpoint | anywhere | [Clients](docs/CLIENTS.md#api-reference) |

### Observability and cost

| Capability | What it gives you | Where it lives | More |
| --- | --- | --- | --- |
| Usage | What each provider you configured says is left: the Claude and ChatGPT subscription windows with their reset times; the credits and rate-limit figures Nous Portal, DeepSeek, OpenRouter, Kimi and Command Code send on responses you already get (allow-listed names, verbatim, never computed); and a **Read now** button that asks seven providers (the two subscriptions, Command Code, OpenRouter's per-key route, DeepSeek, Kimi Moonshot, OpenCode Go) for their own figure — refreshed **on its own every 30 seconds** while the page is open, at an interval you set on Limits and resilience (`USAGE_AUTO_REFRESH_SECONDS`, 0 turns it off), the same once per provider, a hidden tab reading nothing, a `429` skipping only the provider that sent it, and a repeatedly failing provider backing off on its own; a read can never charge a key or bench a provider; one sentence for every other provider that publishes no usage figure MCC can read; a window and a cash balance are two blocks and never one total; **Command Code's subscription windows show the percentage and nothing else** (`99.8%`, no `$` beside it — a declared rule on that provider's row, every other provider's money unchanged, and no invented monthly percentage when the API states no grant); **five layouts** over that one payload — one screen (the default), ledger rows, meter board, dial cards and master detail — chosen by `USAGE_LAYOUT` on Limits and resilience or by the picker on the page, every one of them listing **every configured provider including custom ones** in exactly one of eight honest states, with a **Refresh every** picker (30 s default) beside a page-level **Refresh now** | **Usage** page | [Guide](docs/USAGE.md#10b-usage-what-is-left-830-extended-in-840-and-850) |
| Request log | Every completed request stored locally, searchable across prompt, reply, reasoning and tool calls | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Search index | Search the request log without unpacking stored requests: an index of each distinct piece of text, in its own file beside the log; new requests indexed as they are written, older ones when you press **Build search index**; the same results as before, always | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Exit column | Which proxy exit answered each request (+N when more were tried), a filter by exit name, and every dial in the request detail | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Prompt chunk store | Each prompt stored once per repeated part instead of whole: the log keeps a list of the search index's chunks for it, so turn N+1 of a conversation no longer stores turn N again; history converted by itself in the background (Pause/Continue beside the log's size), each prompt read back byte for byte before it is replaced | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Wire capture | The message and tool structure actually sent, bounded and inspectable | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Tool calls in the reply | Four facts per tool call the model returned — name, argument characters, whether they parsed, and a three-word class — plus the tallies, in the request detail's shape pane: a call whose arguments fail to parse or exceed `REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS` (131,072 by default, 0 turns it off) is finally visible, and a stream that died inside one names the tool. The arguments themselves are never stored, sliced or hashed, and nothing is ever truncated, refused or re-sent | **Analytics** page | [Guide](docs/USAGE.md#tutorial-read-the-request-detail) |
| Analytics | Range-aware rollups, p50/p95 latency, provider and model breakdowns, top errors, auto-refresh | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Custom time window | Any period you like, not just the five presets: last N hours/days/weeks, or your own calendar month, span of months, year or exact times — the same control in the Analytics toolbar and the export dialog, converted per boundary in your own timezone (October 2026 is 745 hours, not 744), and saved as a shape rather than a frozen date | **Analytics** page | [Guide](docs/USAGE.md#the-custom-time-window-890) |
| Wide-search cost | What a search over the window you picked will cost, measured, said under the search box before you run it — advice only: never narrowed, never refused, never truncated | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Cost with provenance | Each request priced once as it is logged, with the rung of the pricing ladder that answered stored beside it | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Honest totals | Reported and estimated shown side by side, never summed; an unpriceable request shows a dash, every total an "N of M priced" denominator | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| 1-hour cache writes priced as 1-hour writes | Anthropic's 5 min / 1 h split of each request's cache writes is recorded, and 1-hour writes are priced at a rate a source states (the provider's own list, LiteLLM when on, OpenRouter's live list) or shown as not priced with the reason; requests before 7.111.0 keep their 5-minute price | **Analytics** page | [Guide](docs/USAGE.md#what-a-request-cost) |
| Exports | JSON export of anything the filters currently select | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Attempt-level export | One row per model the chain tried, not per request, so the fallbacks that spent the time are in the file too | **Analytics** page | [Guide](docs/USAGE.md#11-analytics) |
| Raw diagnostics, per request | Five collapsed boxes at the bottom of a request's detail — API payloads (both sides of the exchange), SSE events, **provider raw output**, API error tracebacks, CLI diagnostics — with a Raw \| Normalized toggle; every recorded line is shown a page at a time, never cut, and an empty box says which door or which setting is why | **Analytics** page | [Guide](docs/USAGE.md#raw-diagnostics-the-raw-log-of-one-request-71210-five-boxes-since-880) |
| Provider raw output | The provider's own bytes exactly as the transport received them, one line per chunk behind `LOG_RAW_UPSTREAM_BYTES` (off by default): SSE comments, `id:`/`retry:`, `data: ` prefixes, `[DONE]` and in-band `event: error` frames all survive, with refusal bodies whole and media recorded as metadata only | **Analytics** page | [Guide](docs/USAGE.md#raw-diagnostics-the-raw-log-of-one-request-71210-five-boxes-since-880) |
| Raw diagnostics export | One request's raw and normalised material in any of the four export formats, through the same reader and renderers as Analytics, plus an opt-in Raw diagnostics field in the Analytics export itself (off by default; up to 200 requests) | **Analytics** page | [Guide](docs/USAGE.md#raw-diagnostics-the-raw-log-of-one-request-71210-five-boxes-since-880) |
| Web search analytics | Separate route and attempt analytics with full captured input/output | **Web Search** page | [Guide](docs/USAGE.md#10-web-search) |

### Platform

| Capability | What it gives you | Where it lives | More |
| --- | --- | --- | --- |
| Dashboard | Everything above, local-only, at `http://127.0.0.1:8082/admin` | browser | [below](#dashboard) |
| Appearance | The dashboard's own look is a feature: two designs (Today, and Hybrid's masthead + numbered rail + right-hand drawer), seven colour families each in light and dark, and three densities — chosen per browser on **Get Started → Appearance**, or machine-wide with `ADMIN_DESIGN` / `ADMIN_THEME` / `ADMIN_MODE` / `ADMIN_DENSITY` on Limits & Resilience; a browser choice always wins, and a shell that cannot start falls back to Today with a one-line note | **Get Started** → Appearance | [Guide](docs/USAGE.md#11a-appearance-design-theme-mode-and-density-810-hybrid-added-in-820) |
| Desktop app and tray | A real window and a tray icon, three server modes (`spawn`/`attach`/`off`), start at login | `mcc-desktop` | [Guide](docs/USAGE.md#3-first-run) |
| Updates | Running version, release announcements, one-click upgrade with checksum verification | dashboard sidebar | [Guide](docs/USAGE.md#14-updating) |
| Update progress | Stage timeline with timestamps, elapsed time and the installer's log tailed live in the desktop window; `updates/progress.json` + `updates/install-<stamp>.log` | desktop app during an update | [Guide](docs/USAGE.md#what-you-see-during-an-update) |
| Atomic update | The new version is built beside the one you are running, run once to prove it works, swapped in by a rename, and kept only after `/health` answers — otherwise the previous one is put back. `mcc-server` never stops answering. | every update | [Guide](docs/USAGE.md#how-an-update-is-applied-6720) |
| npm packaging | `npm install -g @firedmosquito831/my-claude-code` wraps the same digest-verified installer | terminal | [Guide](docs/USAGE.md#2-install) |
| Web search | Claude Code's `web_search` tool fulfilled at the proxy by 16 providers, 69 advanced options, full-page text, keyless fallback | **Web Search** page | [Guide](docs/USAGE.md#10-web-search) |
| Web fetch | Claude Code's `web_fetch` tool fulfilled at the proxy: the page's main content as markdown with links and tables (trafilatura, loaded on the first fetch of a process; menus and footers dropped), a 24,000-character cap whose marker names the extracted total, markdown asked for in `Accept`, one honest retry on a Cloudflare challenge, and pages served without a charset read instead of refused; `WEB_FETCH_EXTRACTOR=basic` restores every earlier release's bytes | **Model Config** page | [Guide](docs/WEB-SEARCH.md#web-fetch-71200) |
| Web search chain | An ordered list of search services (repeats, pause, drag) edited on the Search chain card; each service's keys follow the model rules, with their bench shown in plain words and a Reset; every key try in Analytics | **Web Search** page | [Guide](docs/WEB-SEARCH.md) |
| Context7 library docs | Context7's library documentation as a search service you place in the chain (never picked by Auto); not verified on a real key | **Web Search** page | [Guide](docs/WEB-SEARCH.md) |
| DeepSeek standalone search | DeepSeek's standalone Search API (`$0.75/1k`, never picked by Auto) with dedicated `DEEPSEEK_SEARCH_API_KEY` kept separate from inference `DEEPSEEK_API_KEY` | **Web Search** page | [Guide](docs/WEB-SEARCH.md) |
| Keyless DuckDuckGo hop | The last hop of Auto reads DuckDuckGo's html page first and its lite page only as a second try, with declared parser profiles, headers, proxy forwarding, and short-TTL dedup caching (`WEB_SEARCH_CACHE_TTL_SECONDS`, default 60s): snippets, ads skipped, your region/time/safe search (`DDGS_REGION`, `DDGS_TIMELIMIT`, `DDGS_SAFESEARCH` as `kp`), domain filters, and bot checks reported as a rate limit instead of "no results"; optional spacing between its requests (`WEBSEARCH_LEGACY_MIN_INTERVAL_SECONDS`, off by default) | **Web Search** page | [Guide](docs/WEB-SEARCH.md#the-keyless-duckduckgo-hop-71190) |
| REST, multi-door & HTTP MCP search | `POST /v1/websearch`, `POST /v1/webfetch`, drop-in dialect shims (`/v1/websearch/tavily`, `/v1/websearch/exa`, `/v1/websearch/brave`, `/res/v1/web/search`, `/v1/websearch/deepseek`, `/v1/websearch/searxng`, `GET /search?format=json`), built-in search & fetch across `POST /v1/responses`, mixed-tool `POST /v1/messages`, `/v1beta`, and `POST /v1/chat/completions` (`WEB_SEARCH_RESPONSES_ENABLED`, `WEB_SEARCH_ANTHROPIC_MULTI_TOOL_ENABLED`, `WEB_SEARCH_GEMINI_ENABLED`, `WEB_SEARCH_CHAT_ENABLED`, `WEB_SEARCH_DOOR_MODE`, `WEB_SEARCH_TOOL_LOOP_MAX_STEPS`), and Streamable HTTP MCP at `POST /v1/mcp/websearch` (`WEB_SEARCH_MCP_HTTP_ENABLED`) with `/v1/messages` parity and schema-on-error feedback | **Web Search** page | [Guide](docs/WEB-SEARCH.md#multi-door-and-http-mcp) |
| Media routing | `POST /v1/images/generations`, `/v1/images/edits`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations` and `/v1/videos` (and Gemini's `generateContent` image/audio output and `:predictLongRunning`) routed over Image, Speech, Transcription and Video rails with the chat engine's retry, key, 429 and proxy rules and health records of its own; a `provider/model` must be on its rail; streamed image and speech requests answered as one event when no provider streams; optional upload limit (`MEDIA_UPLOAD_MAX_MB`); each row labelled by its own API and shown in the requests table ("1 image generated"); Mistral's image generation goes out as the `image_generation` built-in tool on Chat Completions with the picture fetched by a second call, so only the prompt is forwarded and the row reads unpriced; generated media optionally stored; media cost from provider figures, models.dev or LiteLLM, else unpriced | **Model Config** page | [Media](docs/MEDIA.md) |
| Request fields per model | Each media model publishes the fields its request takes as a JSON Schema per operation, each with who said so: your statement, a refusal its host gave (Agnes' "mode is required"; with Forget), the provider's declared endpoint, its model list; the rest "forwarded, not known". Shown only, nothing sent changes; clients read `GET /v1/media/models` | **Models** page | [Media](docs/MEDIA.md#request-fields-per-model-7980) |
| Media tools for coding agents (MCP) | `mcc-mcp`, MCC's media server: an agent gets one tool per filled media rail (image, edit, speech, transcription, translation, video, OCR, music, sound effects) plus a free status tool, added per agent with an Add MCP server button and taken out with Remove; the agent buttons write only MCC's own launch lines and config layers, never your files; the token stays in MCC's settings; each agent's own prompt asks before a paid tool; off for every agent by default (`MCP_MEDIA_APPS`, with path guards via `MCC_MCP_ALLOWED_INPUT_DIRS` and `MCC_MCP_ALLOWED_OUTPUT_DIRS`); optional pure-FastAPI Streamable HTTP endpoint at `POST /v1/mcp/media` (`MEDIA_MCP_HTTP_ENABLED=false`, `MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=false`) | **Coding agents** page | [Media](docs/MEDIA.md#coding-agents-the-media-server-mcp-7990) |
| Media tools in your own app files (MCP) | the same server in Codex's `config.toml`, OpenCode's `opencode.json` and Command Code's `mcp.json` (Claude Desktop's `claude_desktop_config.json` as a fallback), from each app's Desktop apps card: the change shown first, written only on Write it, a one-time backup, Remove or Undo back to the same bytes, an entry MCC did not add left alone | **Coding agents** page, Desktop apps | [Media](docs/MEDIA.md#in-your-own-app-files-71000) |
| Token optimizer | What never reached a provider: tokens saved, rule fire counts, prompt-cache effectiveness, plus the opt-in RTK binary via `mcc-rtk` | **Token Optimizer** page | [Guide](docs/USAGE.md#the-rtk-token-optimizer) |
| Messaging | Claude Code sessions over Discord or Telegram, with voice-note transcription | **Messaging** page | [Messaging](docs/MESSAGING.md) |
| Security | Token auth on the proxy; with `HOST` open to other machines and `ANTHROPIC_AUTH_TOKEN` empty, `mcc-server` refuses to start | `.env` | [Guide](docs/USAGE.md#15-security-and-networking) |
| Config home | One `.env` and one directory for everything, written on the first start with a token generated for this machine, relocatable with `MCC_CONFIG_DIR`; a legacy `~/.fcc` moves itself once | `~/.mcc` | [Guide](docs/USAGE.md#3-first-run) |

## How it works

<div align="center">
  <img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/how-it-works.svg" alt="Request flow: a coding agent speaks one of four protocols to My Claude Code, which resolves the tier, picks a credential, walks the fallback chain and translates the reply back" width="820">
</div>

Your agent talks to MCC in whichever protocol it already speaks — `POST /v1/messages` for Claude Code, Pi, OpenCode, Crush, Kimi Code, Qwen Code, Droid and Kilo; `POST /v1/responses` for Codex; `POST /v1/chat/completions` for Cline, Goose, Aider and every OpenAI-shaped SDK; `POST /v1beta/models/{model}:generateContent` for Gemini CLI and Antigravity. All four doors reach the same router, which resolves the requested tier to a real model, applies your reasoning and output-budget settings, adapts images, picks a healthy credential, and walks the fallback chain when a provider fails. The reply is translated back into the protocol the agent asked in, and the whole exchange is priced and logged once on its way out. [Architecture](ARCHITECTURE.md) has the full picture.

## Coding agents

Every agent MCC can launch is declared in one registry, and the **Coding agents** page shows each one's installed state, its commands and flags with a copy button, its protocol and its generated catalogue. Applications MCC does not launch get a **Configure** button on the same page instead, which edits the one file each of them reads.

An agent that is not installed gets an **Install** button on its card (since 7.102.0), with the vendor's own line beside it to copy instead. The installer installs MCC and its prerequisites, nothing else; agents are installed only by the dashboard button you press, after the plan it shows — see [Install an agent from the dashboard](docs/USAGE.md#install-an-agent-from-the-dashboard).

| Agent | How to connect | Protocol |
| --- | --- | --- |
| Claude Code | `mcc-claude` (`mcc-claude --discover-models` for the native `/model` picker; `mcc-claude-old`) | Anthropic Messages |
| Codex CLI | `mcc-codex` | OpenAI Responses |
| OpenCode / OpenCode 2 | `mcc-opencode` / `mcc-opencode2` | Anthropic Messages |
| Gemini CLI | `mcc-gemini` | Google Gemini |
| Crush | `mcc-crush` | Anthropic Messages |
| Cline | `mcc-cline` | OpenAI Chat Completions |
| Goose | `mcc-goose` | OpenAI Chat Completions |
| Aider | `mcc-aider` | OpenAI Chat Completions |
| Kimi Code | `mcc-kimi` | Anthropic Messages |
| Qwen Code | `mcc-qwen` | Anthropic Messages |
| Command Code | `mcc-commandcode` | Anthropic Messages |
| OpenClaw | `mcc-openclaw` | OpenAI Chat Completions |
| Hermes Agent | `mcc-hermes` | OpenAI Chat Completions |
| Droid | `mcc-droid` | Anthropic Messages |
| Pi | `mcc-pi` | Anthropic Messages |
| Kilo CLI | `mcc-kilo` | Anthropic Messages |
| Claude Desktop | **Configure** button | Anthropic Messages |
| Codex desktop, Goose desktop, OpenCode desktop, Crush, Kimi desktop, Qwen desktop | **Configure** button | each app's own |
| VS Code (Copilot custom endpoint), Roo Code, Antigravity (`agy`), Command Code, LM Studio, Warp | **Configure** button | each app's own |

Per-agent walkthroughs live in the [Usage Guide](docs/USAGE.md#7-tutorial-connect-another-cli); anything MCC cannot launch or configure is covered in [Clients](docs/CLIENTS.md).

## Model Providers

every provider below, all managed the same way: enter the listed setting on the **Providers** page, open **Model Config**, search the `MODEL` dropdown and select a model. MCC builds each slug as `<provider-id>/<exact-provider-model-id>`, and free-text entry stays available when a provider cannot list its models. Click **Validate**, then **Apply**. Any other OpenAI-compatible endpoint can be added as a custom provider from the same page. Local backends (LM Studio, llama.cpp, Ollama) need a base URL rather than a key; setup for each is in the [Usage Guide](docs/USAGE.md#8-providers-and-api-keys).

<details>
<summary><strong>Every provider, its setting and an example model</strong></summary>

| Provider | Admin UI setting | Example `MODEL` |
| --- | --- | --- |
| [Anthropic (Claude API)](https://platform.claude.com/settings/keys) | `ANTHROPIC_API_KEY` | `anthropic/claude-sonnet-4-6` |
| [Anthropic Claude subscription](https://claude.com/pricing) (OAuth, **Caution** — **not permitted by Anthropic**, see [docs](docs/ANTHROPIC-SUBSCRIPTION.md)) | *discovered / `mcc-anthropic-oauth-login`* | `anthropic_oauth/claude-sonnet-4-6` |
| [NVIDIA NIM](https://build.nvidia.com/settings/api-keys) | `NVIDIA_NIM_API_KEY` | `nvidia_nim/nvidia/nemotron-3-super-120b-a12b` |
| [OpenAI / ChatGPT](https://github.com/openai/codex) | `CHATGPT_OAUTH_ACCESS_TOKEN` | `openai/gpt-5.5` |
| [OpenRouter](https://openrouter.ai/keys) | `OPENROUTER_API_KEY` | `open_router/openrouter/free` |
| [Google AI Studio (Gemini)](https://aistudio.google.com/apikey) | `GEMINI_API_KEY` | `gemini/models/gemini-3.1-flash-lite` |
| [Google Vertex AI](https://console.cloud.google.com/vertex-ai) | `VERTEX_PROJECT_ID` + `VERTEX_LOCATION` | `vertex/google/gemini-3.1-flash` |
| [Azure OpenAI](https://portal.azure.com/) | `AZURE_OPENAI_API_KEY` | `azure_openai/my-gpt-5-deployment` |
| [DeepSeek](https://platform.deepseek.com/api_keys) | `DEEPSEEK_API_KEY` | `deepseek/deepseek-chat` |
| [Mistral Studio (API)](https://console.mistral.ai/) | `MISTRAL_API_KEY` | `mistral/devstral-small-latest` |
| [Mistral Vibe (subscription)](https://chat.mistral.ai/code/extensions) | `MISTRAL_VIBE_KEY` | `mistral_vibe/zai-glm-5-3` |
| [Mistral Codestral](https://console.mistral.ai/) | `CODESTRAL_API_KEY` | `mistral_codestral/codestral-latest` |
| [OpenCode Zen](https://opencode.ai/auth) | `OPENCODE_API_KEY` — optional: free models need no key | `opencode/muse-spark-1.3-contributor-free` |
| [OpenCode Go](https://opencode.ai/auth) | `OPENCODE_API_KEY` | `opencode_go/minimax-m2.7` |
| [Vercel AI Gateway](https://vercel.com/docs/ai-gateway/models-and-providers) | `AI_GATEWAY_API_KEY` | `vercel/openai/gpt-5.5` |
| [Hugging Face Inference Providers](https://huggingface.co/settings/tokens) | `HUGGINGFACE_API_KEY` | `huggingface/Qwen/Qwen3-Coder-480B-A35B-Instruct:fastest` |
| [Cohere](https://dashboard.cohere.com/api-keys) | `COHERE_API_KEY` | `cohere/command-a-plus-05-2026` |
| [GitHub Models](https://github.com/marketplace?type=models) | `GITHUB_MODELS_TOKEN` | `github_models/openai/gpt-4.1` |
| [Wafer](https://wafer.ai/) | `WAFER_API_KEY` | `wafer/DeepSeek-V4-Pro` |
| [Kimi](https://platform.moonshot.ai/console/api-keys) | `KIMI_API_KEY` | `kimi/kimi-k2.5` |
| [Kimi Coding](https://kimi.com/coding) | `KIMI_CODING_API_KEY` | `kimi_coding/kimi-k2.5` |
| [ChatGPT OAuth](https://github.com/openai/codex) (experimental) | `CHATGPT_OAUTH_ACCESS_TOKEN` + `CHATGPT_OAUTH_BASE_URL` | `chatgpt_oauth/gpt-5` |
| [Google Antigravity](https://antigravity.google/) (OAuth, scaffold — **sign-in not available yet**; see [docs](docs/OAUTH-PROVIDERS.md)) | `ANTIGRAVITY_OAUTH_ACCESS_TOKEN` + `ANTIGRAVITY_CLIENT_IDENTITY` | `antigravity_oauth/gemini-3.8-flash` |
| [MiniMax](https://platform.minimax.io/user-center/basic-information/interface-key) | `MINIMAX_API_KEY` | `minimax/MiniMax-M3` |
| [Cerebras Inference](https://cloud.cerebras.ai/) | `CEREBRAS_API_KEY` | `cerebras/gpt-oss-120b` |
| [Groq](https://console.groq.com/keys) | `GROQ_API_KEY` | `groq/llama-3.3-70b-versatile` |
| [SambaNova](https://cloud.sambanova.ai/apis) | `SAMBANOVA_API_KEY` | `sambanova/Meta-Llama-3.3-70B-Instruct` |
| [Fireworks AI](https://fireworks.ai/account/api-keys) | `FIREWORKS_API_KEY` | `fireworks/accounts/fireworks/models/llama-v3p3-70b-instruct` |
| [Novita AI](https://novita.ai/settings) | `NOVITA_API_KEY` | `novita/deepseek/deepseek-v3.2` |
| [Nous Portal](https://portal.nousresearch.com/) | `NOUS_API_KEY` | `nous_portal/deepseek/deepseek-v4-flash-0731` |
| [Kilo AI Gateway](https://app.kilo.ai/) | `KILO_API_KEY` | `kilo/kilo-auto/balanced` |
| [Command Code](https://commandcode.ai/provider) | `COMMANDCODE_API_KEY` | `commandcode/deepseek/deepseek-v4-flash` |
| [Cline](https://app.cline.bot/) | `CLINE_API_KEY` | `cline/anthropic/claude-sonnet-4-6` |
| [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) | `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` | `cloudflare/@cf/moonshotai/kimi-k2.6` |
| [Z.ai](https://z.ai/manage-apikey/apikey-list) | `ZAI_API_KEY` | `zai/glm-5.2` |
| [QwenCloud Token Plan](https://home.qwencloud.com/api-keys) | `QWENCLOUD_API_KEY` | `qwencloud/qwen3.7-plus` |
| [QwenCloud Coding Plan](https://home.qwencloud.com/api-keys) | `QWENCLOUD_CODING_API_KEY` | `qwencloud_coding/qwen3.7-plus` |
| [Agnes AI](https://agnes-ai.com/) | `AGNES_API_KEY` | `agnes/agnes-2.0-flash` |
| [ZenMux](https://zenmux.ai/platform/pay-as-you-go) | `ZENMUX_API_KEY` | `zenmux/deepseek/deepseek-v4-flash-free` |
| [W&B Inference](https://wandb.ai/settings) | `WANDB_API_KEY` | `wandb/openai/gpt-oss-20b` |
| [Amazon Bedrock](https://console.aws.amazon.com/bedrock/) | `AWS_BEARER_TOKEN_BEDROCK` | `bedrock/openai.gpt-oss-120b` |
| [TokenRouter](https://www.tokenrouter.com/) | `TOKENROUTER_API_KEY` | `tokenrouter/moonshotai/kimi-k3-free` |
| [NaraRoute](https://router.bynara.id/) | `NARAROUTE_API_KEY` | `nararoute/kimi-k3-free` |
| [HyperCharm](https://hyper.charm.land) | `HYPERCHARM_API_KEY` | `hypercharm/kimi-k3` |
| [B.AI](https://chat.b.ai/key) | `BAI_API_KEY` | `bai/glm-5.3-flash` |
| [InferHub](https://inferhub.dev/dashboard) — price marketplace; set a [Marketplace profile](docs/USAGE.md#inferhub-marketplace-profiles) on its own [InferHub page](docs/USAGE.md#the-inferhub-page) or it picks a seller regardless of price | `INFERHUB_API_KEY` | `inferhub/cc/claude-opus-4-6` |
| [xAI (Grok)](https://console.x.ai/team/default/api-keys) | `XAI_API_KEY` | `xai/grok-4.5` |
| [Together AI](https://api.together.ai/settings/api-keys) | `TOGETHER_API_KEY` | `together/zai-org/GLM-5.2` |
| [DeepInfra](https://deepinfra.com/dash/api_keys) | `DEEPINFRA_API_KEY` | `deepinfra/deepseek-ai/DeepSeek-V4-Flash` |
| [SiliconFlow](https://cloud.siliconflow.com/account/ak) | `SILICONFLOW_API_KEY` | `siliconflow/Qwen/Qwen3-32B` |
| [Nebius Token Factory](https://tokenfactory.nebius.com/project/api-keys) | `NEBIUS_API_KEY` | `nebius/Qwen/Qwen3-30B-A3B` |
| [Chutes](https://chutes.ai/docs/getting-started/authentication) | `CHUTES_API_KEY` | `chutes/Qwen/Qwen3-32B-TEE` |
| [Featherless AI](https://featherless.ai/account/api-keys) | `FEATHERLESS_API_KEY` | `featherless/Qwen/Qwen3-32B` |
| [Alibaba Coding Plan — International](https://bailian.console.alibabacloud.com/) | `ALIBABA_CODING_API_KEY` | `alibaba_coding/qwen3-coder-plus` |
| [Alibaba Coding Plan — China](https://bailian.console.aliyun.com/) | `ALIBABA_CODING_CN_API_KEY` | `alibaba_coding_cn/qwen3-coder-plus` |
| [Alibaba Token Plan — International](https://bailian.console.alibabacloud.com/) | `ALIBABA_API_KEY` | `alibaba/qwen3-coder-plus` |
| [Alibaba Token Plan — China](https://bailian.console.aliyun.com/) | `ALIBABA_CN_API_KEY` | `alibaba_cn/qwen3-coder-plus` |
| [Ollama Cloud](https://ollama.com/settings/keys) | `OLLAMA_API_KEY` | `ollama_cloud/qwen3-coder:480b` |
| [LM Studio](https://lmstudio.ai/) | `LM_STUDIO_BASE_URL` | `lmstudio/<model-id>` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `LLAMACPP_BASE_URL` | `llamacpp/<model-id>` |
| [Ollama](https://ollama.com/) | `OLLAMA_BASE_URL` | `ollama/<model-tag>` |

Notes worth knowing: Mistral ships **two credentials on one host**, and they are two cards because they are two pools — `MISTRAL_API_KEY` (Mistral Studio, the general developer API allowance, optional `MISTRAL_BASE_URL`) and `MISTRAL_VIBE_KEY` (a Vibe plan key from Vibe Code → Extensions → Advanced, drawing on the subscription's coding budget, optional `MISTRAL_VIBE_BASE_URL`). Both default to `https://api.mistral.ai/v1` and accept Mistral's official EU (`https://api.eu.mistral.ai/v1`) or US (`https://api.us.mistral.ai/v1`) regional hosts (upstream bills regional endpoints at **1.1x**; MCC cost estimates use global Studio rates), and both support Mistral's `/v1/chat/completions` (default) and `/v1/responses` surfaces. The Vibe card also offers an opt-in client identity (`MISTRAL_VIBE_CLIENT_IDENTITY`, off by default): `vibe` sends what the Vibe CLI itself sends — its user-agent, a conversation-stable `x-affinity`, and a `metadata` block with `call_source: "vibe_code"` — and `mcc` sends the same shape naming my-claude-code instead; whether Mistral routes on any of it is its own unpublished rule and MCC assumes nothing ([USAGE](docs/USAGE.md#using-mistral-models)). MCC never substitutes one key for the other; a Vibe refusal means that key's entitlement does not cover the request, not that the key is wrong. Mistral Codestral uses a separate key again, on its own host; OpenCode Zen and OpenCode Go share `OPENCODE_API_KEY` but use different prefixes, the rotation policy lives on the OpenCode Zen card, and both read identity headers off every request — without them the Zen free tier answers `400 MissingSessionID`, so 6.69.0 sends them and identifies as the OpenCode client by default (`OPENCODE_CLIENT_IDENTITY=mcc` opts out — see [USAGE](docs/USAGE.md#opencode-zen-and-opencode-go-what-mcc-sends-about-itself)), and since 6.74.0 MCC resolves **which endpoint each Zen model is served on** — two of its seven free models live on the Responses API and answered a bare HTTP 500 on Chat Completions before ([USAGE](docs/USAGE.md#opencode-zen-serves-different-models-on-different-endpoints)); Azure OpenAI needs `AZURE_OPENAI_BASE_URL` in its v1 form and the model you name is your *deployment* name; Cloudflare needs both its token and its account ID; Agnes AI sends `reasoning_effort` with the words its host answers to (`none`, `low`, `medium`, `high`, `max`) rather than the `enable_thinking` flag its page documents -- the same bytes a custom provider on the same URL sends -- and `AGNES_BASE_URL` points it at another host; Ollama Cloud connects to `ollama.com` while local Ollama keeps the `ollama/` prefix. Command Code's Provider API requires a stable per-conversation session id in the `CommandCode-Session-Id` header on its Chat Completions, Responses and Messages doors from 2026-12-23 00:00 UTC, so MCC sends its restart-stable 40-character conversation digest (prefixed `mcc` + `-aff-`; or a valid `CommandCode-Session-Id` the client sent) on every Command Code request by default — `COMMANDCODE_SESSION_IDENTITY=false` on the Command Code card opts out ([USAGE](docs/USAGE.md#using-command-code-models)). Every built-in and custom provider card also carries the same opt-in **Cache affinity & session** panel, two stacked sections — **1 · Cache affinity** (preset-driven mode, header name and body field) and **2 · Session identity** (session header, with **Preserve incoming session id** at its bottom) — opening at **Off (default)** / **None (default)** with the safe default preset **Both — x-affinity + prompt_cache_key (recommended)** one pick away; each section's preset fills the mode and names it defines (or only the session header), the editable fields appear only under `Custom…` or for a saved policy that matches no preset, and a live **After Save, MCC will send …** summary sits above Save. Off by default (outbound bytes unchanged), it can send the restart-stable conversation digest as a configurable affinity header (`x-affinity`), a configurable JSON body field (`prompt_cache_key`) or an optional session-identity header, with names validated on both sides and the choice of surface respected — never a body field on an Anthropic Messages request, and never over a protected provider's own dedicated setting ([USAGE](docs/USAGE.md#cache-affinity-policy)). Choosing a preset or editing the draft saves and sends nothing — Save is the only write — and a saved policy is matched back to its preset when the panel opens. Presets are labelled Documented, Observed on the wire or Unverified (the four cache rows: the recommended `x-affinity` + `prompt_cache_key` pair, Mistral's pair, OpenAI's `prompt_cache_key`, `x-affinity`; the eight session rows: Command Code's `CommandCode-Session-Id` and its seven documented fallback session headers, the fallback names documented for Command Code only). Protected providers (`chatgpt_oauth`/`openai`, `anthropic_oauth`, `antigravity_oauth`, `opencode`, `opencode_go`, `mistral_vibe`, `mistral`, `anthropic`) show a read-only summary of their own dedicated mechanism and take no preset write, and Command Code's `CommandCode-Session-Id` stays owned by `COMMANDCODE_SESSION_IDENTITY` (its session section is locked, with no session presets). A per-provider **Preserve incoming session id** toggle (off by default, disabled while the draft is idle, read-only on protected cards, never applied to them) sends the client's own validated inbound session id -- first matching inbound session header, else `metadata.user_id`'s `_session_<id>` tail or `metadata.session_id`, else the existing digest fallback -- in the configured fields instead of the digest; the forwarded value is redacted (`<redacted>`) from wire records and error text, and forwarding `x-claude-code-session-id` makes MCC present the client's own session identity ([USAGE](docs/USAGE.md#cache-affinity-policy)). Prefer tool-capable models for coding agents, and give local models enough context for the agent's system prompt and tool definitions.

</details>

## Dashboard

The Admin UI at `http://127.0.0.1:8082/admin` is local-only and is where everything is configured. It opens on a **Get Started** checklist and gets out of the way once dismissed.

<div align="center">
  <img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/admin-version.png" alt="The My Claude Code dashboard: the Providers page with the version and update panel" width="820">
</div>

| Page | What it is for |
| --- | --- |
| **Get Started** | The first-run checklist: provider, tiers, an agent, optionally web search and analytics. |
| **Providers** | One searchable card per provider — keys and key pools you can reorder and name, per-key health and usage, rotation policy, live **Refresh models**. |
| **Configure Claude Code** | Pointing Claude Code at this proxy, per session or permanently. |
| **Coding agents** | Every launcher's installed state and flags, the **Install** button for an agent that is not installed, and the **Configure**/**Undo** buttons for the apps MCC does not launch. |
| **Remote Control** | Opt-in `/rc` mobile PWA control plane: Tailscale Serve, Tailnet Direct and Cloudflare Tunnel controls, 60-second pairing QR, device revocation, and active sessions. |
| **Model Config** | `MODEL`, the tier map, fallback chains, the vision adapter and reasoning control. |
| **Models** | Every model every configured provider publishes, with bulk visibility, capability probes and learned facts. |
| **Web Search** | Route policy, the search chain, provider cards, key health with Reset, advanced options and search analytics. |
| **Limits & Resilience** | Output budgets, deadlines and their calculator, chain benching, retries, credential health, diagnostics. |
| **Analytics** | The request log and everything computed from it, plus the `REQUEST_LOG_ENABLED` storage settings. |
| **Token Optimizer** | What never reached a provider, and the opt-in trimming and RTK controls. |
| **Messaging** | Discord/Telegram bot and voice settings. |
| **Guide** / **Docs** | The task-oriented guide, and these documents rendered in the app. |

Four of those pages, on a real install:

<div align="center">
  <img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/readme-analytics-overview.png" alt="Rows of stat cards counting stored requests, success rate, fallback share and token totals, above an all-time strip and a per-model table" width="820">
  <p><em><b>Analytics</b> — 361,468 stored requests, 99.2% success, 91.1% served by a fallback. The all-time strip below the cards is never pruned, so it keeps counting after the stored rows roll over.</em></p>
</div>

<div align="center">
  <img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/readme-analytics-cost.png" alt="A requests-over-time chart and a tokens-by-model chart above a Cost panel with reported and estimated totals kept as separate figures" width="820">
  <p><em><b>Analytics → Cost</b> — reported and estimated are two numbers, never one, and every total carries the "303,572 of 361,484 priced" denominator that stops a partial figure reading as a complete one.</em></p>
</div>

<div align="center">
  <img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/readme-model-config.png" alt="Six tier rails side by side, each with a primary model and up to ten numbered fallback rows with drag handles and Pause buttons" width="820">
  <p><em><b>Model Config</b> — one rail per tier with its real fallback chain. A struck-through row with an amber Paused badge keeps its place and is never tried.</em></p>
</div>

<div align="center">
  <img src="https://raw.githubusercontent.com/FiredMosquito831/my-claude-code/main/assets/readme-models.png" alt="A model tree with filter chips and one provider expanded, each model row carrying chips naming where its entry came from" width="820">
  <p><em><b>Models</b> — 1,180 models across 13 providers. Each row names its source, and hiding one changes what is listed, never what is routed.</em></p>
</div>

## Configuration reference

Every setting lives in [.env.example](.env.example) with inline comments and cost notes, and the [Usage Guide](docs/USAGE.md) explains each one in context. The dashboard writes the same file, so the two never disagree. The ten most people ever need:

| Key | What it does |
| --- | --- |
| `ANTHROPIC_AUTH_TOKEN` | The token clients present to this proxy, generated for this machine on the first start. Required once `HOST` is not loopback. |
| `HOST` / `PORT` | Where the server listens. Defaults are loopback and `8082`. |
| `MODEL` | The model used when nothing more specific matches. |
| `MODEL_MYTHOS` | The model Mythos-tier traffic routes to (alias `mcc/cyber`). A fresh install (7.78.0+) starts it on `opencode/muse-spark-1.3-contributor-free`, as it does the next three. |
| `MODEL_FABLE` | The model Fable-tier traffic routes to. |
| `MODEL_OPUS` | The model Opus-tier traffic routes to. |
| `MODEL_SONNET` | The model Sonnet-tier traffic routes to. |
| `MODEL_HAIKU` | The model Haiku-tier traffic routes to. Blank follows `MODEL`, on a fresh install too. |
| `MCC_CONFIG_DIR` | Pins the configuration directory. Environment-only — it cannot be set from the dashboard. |
| `REQUEST_LOG_ENABLED` | Turns the persistent request log, and therefore Analytics, on or off. |
| `REQUEST_LOG_MAX_ROWS` | The retention cap on that log: oldest rows are pruned periodically, so the database does not grow without bound. Once you hit it the log is a rolling window, and **All time** on Analytics means "all time still stored" — counts and token totals stop rising rather than the dashboard being broken. Set it to `0` to keep every request instead: nothing is pruned and the log grows without bound. |
| `SERVER_LOG_RETAIN_FILES` | Caps how many server log files are kept. An early install reached 17 GB without it. |

The web search system's research notes are under [research/](research/), and the internals are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Development

- Local CI sequence: `./scripts/ci.sh` (macOS/Linux) or `.\scripts\ci.ps1` (Windows) — Ruff format/check, `ty` type checking, and `pytest`.
- Individual commands: `uv run ruff format`, `uv run ruff check --fix`, `uv run ty check`, `uv run pytest -v --tb=short`.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.

## Project links

- [Media Routing, Inspector v2 & MCP (`8.96.22` → `8.109.0`)](docs/MEDIA.md#media-inspector-v2-and-the-89622--81090-media-discovery-and-mcp-arc) — security guards, `models.dev`/`litellm` discovery & Catalog Directory Browser, unit-exact media pricing & `MediaFieldValue` envelopes, `media_overrides.json` policy/`force_params`/14 capability overrides, 11 Wave 2–4 drivers, `MediaRail.AUDIO_GEN` (Music / SFX), Streamable HTTP `/v1/mcp/media` (`plan_media_request`, `x-mcc-diagnostics: 1`), and Models-page Media Inspector v2 with zero-network override preview.
- [Report bugs or request features](https://github.com/FiredMosquito831/my-claude-code/issues) · [Report a vulnerability privately](https://github.com/FiredMosquito831/my-claude-code/security/advisories/new) ([policy](SECURITY.md))
- [All documentation](docs/README.md) · [Usage Guide](docs/USAGE.md) · [Architecture](ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md)
- Packages: [PyPI](https://pypi.org/project/my-claude-code/) · [npm](https://www.npmjs.com/package/@firedmosquito831/my-claude-code) · [releases](https://github.com/FiredMosquito831/my-claude-code/releases/latest)

## License

Dual-licensed. Use it under the [GNU Affero General Public License v3 or
later](LICENSE) — free for everyone, personal and commercial alike, including
routing your own or your employer's work through the proxy. The AGPL asks for
source in return: if you convey the software, or run a modified version as a
network service other people interact with, section 13 obliges you to offer
those users your version's complete corresponding source under the same
license. The Required Notice at the top of `LICENSE` must be preserved; that is
an additional term under AGPL section 7(b).

If that trade does not suit you — hosting it as a service, routing
commercially, or reusing its code or routing logic inside a product you ship
closed-source — a commercial license is available by negotiation. See
[COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

## Project history

This repository began as a fork of
[Alishahryar1/free-claude-code](https://github.com/Alishahryar1/free-claude-code)
and became a standalone project on 2026-09-05. Every commit, branch and tag
carried across unchanged — the Git history here is byte-for-byte the history it
always had, and every release from v4.x onward is present with its original
notes and assets.

GitHub pull requests are database records rather than Git objects, so they could
not travel with the code. They are preserved as documents instead:
[`history/pull-requests/`](history/pull-requests/index.md) holds all 284 of them
with their descriptions, conversations, reviews and commit lists, plus the raw
API payloads. Each one names the commit it merged as, and that commit is in this
repository's history.

Two consequences worth knowing. Pull request numbers written into old commit
subjects, such as `(#265)`, refer to those archived records rather than to
anything in this repository. And release publication dates all read 2026-09-05,
because the API cannot backdate them; the tag and commit dates are the real ones.

The model-routing infrastructure inherited from the upstream project by Ali
Khokhar ([Alishahryar1/free-claude-code](https://github.com/Alishahryar1/free-claude-code))
stays under its original MIT license; substantial portions of it remain in this
project.

See [LICENSE](LICENSE) for the full terms, including the MIT notice.
