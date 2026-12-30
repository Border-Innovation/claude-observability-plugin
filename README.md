# Langfuse Observability Plugin for Claude Code

Claude Code plugin that sends [Claude Code](https://claude.com/claude-code)
session telemetry to [Langfuse](https://langfuse.com). It traces user prompts,
agent turns, model generations with their token usage and cost, thinking blocks,
tool calls, skills, subagents, and pasted or returned images.

Langfuse also documents this integration on the
[Claude Code integration page](https://langfuse.com/integrations/developer-tools/claude-code).

## Quick Start

Add the marketplace and install the plugin:

```bash
claude plugin marketplace add langfuse/Claude-Observability-Plugin
claude plugin install langfuse-observability@langfuse-observability
```

Restart Claude Code after installing, so that it loads the hook.

Tracing covers the `claude` CLI and the desktop app in **Code** mode. Claude
Desktop **Chat** mode runs no Claude Code hooks and is not traced.

## Prerequisites

The plugin needs [uv](https://docs.astral.sh/uv/) on `PATH`. The hook runs as a
uv script and installs the Langfuse SDK from its own inline script metadata.
Machines without uv fall back to Python 3.10+ as `python3` with
`langfuse>=4.7,<5` installed.

Without a usable runtime the hook writes the reason to its log and exits. It
never blocks or slows Claude Code.

## Langfuse Credentials

Configure the plugin from inside a Claude Code session. This is a Claude Code
slash command, not a shell command:

```text
/plugin configure langfuse-observability@langfuse-observability
```

You can also pass the values during install:

```bash
claude plugin install langfuse-observability@langfuse-observability \
  --config LANGFUSE_PUBLIC_KEY=pk-lf-... \
  --config LANGFUSE_SECRET_KEY=sk-lf-... \
  --config LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Only `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are required. Without
`LANGFUSE_BASE_URL` the plugin uses `https://cloud.langfuse.com` (EU region).
Get the keys from the API Keys page in your Langfuse project settings. The
secret key is held in your OS keychain, not in a file.

`/plugin configure` also lists the optional settings, such as the user ID,
debug logging, and image capture, with their defaults.

## Updating

Automatic updates are off for marketplaces outside Anthropic's, so you run the
update yourself.

```bash
claude plugin marketplace update langfuse-observability
claude plugin update langfuse-observability@langfuse-observability
```

Restart Claude Code afterwards. `claude plugin list` shows the installed
version.

A session that was already running keeps the hook version it started with,
including a resumed one: the update reaches it only after a restart. Since
1.2.2 every firing writes `langfuse_agents.<key>.json` beside the state file
(`~/.claude/state` by default), so a state directory with no such file has not
run 1.2.2 or later yet.

## Prompt headers

A launcher can start an agent's prompt with one line that says what the work
is for:

```text
[tc migration=m1 batch=b2 fqn=pkg.a:svc phase=codegen]
```

The hook reads it from the agent's full prompt, not from the span input,
which is truncated to `CC_LANGFUSE_MAX_CHARS`. It counts on the first non-blank
line, or on any line that begins with it in the first 4000 characters. A
workflow agent's computed task is read before the relayed user request above
it.

- Each pair becomes `tc_<key>` in the agent span's metadata. Empty values
  (`pr=`) are dropped.
- `tc_source` says where they came from: `own`, `inherited` (from the agent
  or main-thread turn that launched it, at any depth, workflow agents
  included), or `none`. An own header replaces the inherited one whole.
- A main-thread turn whose prompt has a header carries it on its root span.
  The root also gets `tc_session_agents` when it ends: the session's agents
  so far by source, with `unattributed` for those with no header to own or
  inherit.
- `migration` and `work` also become trace tags (`tc:migration=m1`).

Set `CC_LANGFUSE_TC_HEADERS=false` to turn this off.

## Masking sensitive values

The hook can replace listed values, email addresses and national identifiers
in the text it uploads: inputs, outputs, metadata, error messages and span
names. Images are not masked (see below). Masking runs in memory, twice: on each text before it is truncated
(so a value cut at the truncation boundary never leaves in part), and on every
final span attribute at export, through the SDK's `mask_otel_spans`.

- `CC_LANGFUSE_MASK_FILE` names a JSON file of values to mask:
  `{"version": 1, "entries": [{"value": "...", "token": "«secret»"}]}`.
  Each value is replaced by its token, raw and JSON-escaped. Values shorter
  than 4 characters are ignored. Keep the file outside any repository and
  readable by you only: it holds the values themselves.
- `CC_LANGFUSE_MASK_EMAILS=true` replaces every email address with `«email»`.
- `CC_LANGFUSE_MASK_COUNTRIES=PT` (comma list) masks national tax ids and
  phone numbers of those countries, and every IBAN, by shape: `«tax-id»`,
  `«phone»`, `«iban»`. A 9-digit run, whole or grouped three by three, counts
  only beside a field that names it (`"nif": …`, `<msisdn>…`, `contacto: …`)
  by one of its camelCase/snake_case components, never a substring
  (`activationId` is not a tax-id field), and only if it passes the country's
  checks; an international phone (`+351 …`, compact or grouped) and a valid
  IBAN (compact or printed in groups of four) need no field. Any horizontal
  Unicode space (no-break, thin, ideographic) separates.
  A country with no rules here stops uploads. Only `PT` has rules today.
  `tests/fixtures/personal-data-vectors.json` holds the reference answers
  this port must reproduce.
- An error's status message is masked too, where it is built: the SDK also
  sends it as the OpenTelemetry span status description, which no export
  hook can change.
- **Images are never masked.** A pasted or returned image is uploaded as it
  is, so set `CC_LANGFUSE_CAPTURE_IMAGES=false` wherever masking matters; the
  trace then keeps a text marker (`[image <type>]`) in its place.
- A span that was changed carries `masking.applied: true`.
- **Masking that is configured but cannot run uploads nothing.** If the file
  is missing, unreadable or malformed, the hook logs why and leaves the
  session's state untouched, so those turns are sent once the file is fixed.
  A backfill refuses with exit code 3.
- Span names are masked when the span is started, because no export hook can
  change them: a subagent's span name carries the description the model gave it.

## Backfilling a past session

The hook can re-upload a finished session from its transcript, for example
to repair traces a version with a known gap exported incompletely. Run it
only after the session has ended.

```bash
uv run --script hooks/langfuse_hook.py \
  --backfill ~/.claude/projects/<project>/<session-id>.jsonl --dry-run
```

`--dry-run` builds every observation, sends nothing, and prints the counts
and token totals that would be exported. Without it, the same Langfuse keys as
the hook are read from the environment.

- The re-uploaded turns go to traces of their own (`--namespace`, default
  `backfill-v1`). Langfuse v4 does not merge two uploads of one observation
  id, so a namespace that already holds traces of the session is refused;
  supersede an earlier backfill with a new namespace.
- After the upload, the backfill reads the session back from Langfuse until
  every observation it sent is visible (up to 10 minutes). If any is
  missing it exits with code 4 and deletes nothing: a rejected upload is
  only logged by the exporter, never raised. `--verify-minutes` changes the
  window.
- After exit 4: if Langfuse is only slow to ingest, run again with
  `--verify-only` and the same `--namespace`. It uploads nothing (the ids
  are deterministic), re-reads, and with `--replace-session-traces`
  deletes the old traces once everything is visible. If the upload really
  failed, start over with a new `--namespace` and
  `--replace-session-traces`; that also removes the partial upload.
- `--replace-session-traces` then deletes the session's traces this hook
  named `Claude Code Turn` that are not the backfill's own. Traces under
  another name are never touched. With `--dry-run` it lists them instead.
- The session id must be the transcript's own (file name and rows), and a
  session with any file under its directory (agents, workflows) modified in
  the last 30 minutes is refused unless `--force` is passed.

## Troubleshooting

The hook explains nearly every failure in
`~/.claude/state/langfuse_hook.log`. Send one message, then read the newest
lines. Turn on `CC_LANGFUSE_DEBUG` for verbose logging.

A log with no new lines means that the hook never started. Either the plugin is
disabled, or no usable runtime was found. Run `claude plugin list` from the
directory you work in, and put uv on the `PATH` of the app that starts Claude
Code.

## Contributing

See the [contributing guide](./CONTRIBUTING.md).

## License

[MIT](./LICENSE)
