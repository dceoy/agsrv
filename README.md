# agsrv

HTTP API for remote Claude, Codex and Muse execution using their Python SDKs,
plus an opt-in Antigravity (`agy`) backend over the Agent Client Protocol.

[![CI](https://github.com/dceoy/agsrv/actions/workflows/ci.yml/badge.svg)](https://github.com/dceoy/agsrv/actions/workflows/ci.yml)

Each query is one ephemeral Claude, Codex or Muse run. There are no resumable agent
sessions or conversation state. The synchronous API cancels on disconnect; the
durable job API stores outcomes in SQLite so short-lived clients can submit,
disconnect, and retrieve the result later.

## Endpoints

| Method | Path               | Auth | Description                                |
| ------ | ------------------ | ---- | ------------------------------------------ |
| GET    | `/health`          | no   | Readiness probe: `{"status": "ok"}`        |
| GET    | `/v1/info`         | yes  | Server defaults and limits                 |
| GET    | `/v1/agents`       | yes  | Agent capabilities and health              |
| GET    | `/v1/agents/claude/rate-limits` | yes | Claude subscription quota |
| GET    | `/v1/agents/codex/rate-limits` | yes | Codex account limits              |
| GET    | `/v1/agents/muse/rate-limits` | yes | Muse subscription usage |
| GET    | `/v1/agents/agy/rate-limits` | yes | Antigravity account quota        |
| POST   | `/v1/query`        | yes  | Run one agent query, return the result |
| POST   | `/v1/jobs`        | yes  | Submit a durable asynchronous job (202)  |
| GET    | `/v1/jobs`        | yes  | List your jobs (`?status=`, `?limit=`)   |
| GET    | `/v1/jobs/{job_id}` | yes | Poll status and terminal result         |
| POST   | `/v1/jobs/{job_id}/cancel` | yes | Request cancellation             |
| GET    | `/v1/activity`     | yes  | In-flight operations and capacity      |

See [docs/api/rest-api.md](docs/api/rest-api.md) for the full reference.

## Quickstart

Server:

```sh
uv sync
export AGSRV_API_KEY="$(openssl rand -hex 32)"
export AGSRV_WORKSPACE_ROOT=/srv/workspaces
# Mandatory since 0.4.0: a staging directory owned by the user that runs the
# server (mode 0700, outside the workspace root, on the same mount), and a
# writable workspace root — without them the server refuses to start.
sudo install -d -m 755 -o "$USER" /srv/workspaces
sudo install -d -m 700 -o "$USER" /var/lib/agsrv/stage
export AGSRV_TMP_STAGING_DIRS=/srv/workspaces=/var/lib/agsrv/stage
export ANTHROPIC_API_KEY=...   # or log in with `claude` as the server user
uv run agsrv server
```

Client (another machine, via TLS or a private network):

```sh
curl -sS https://agsrv.example.net/v1/query \
  -H "Authorization: Bearer $AGSRV_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"agent": "claude", "prompt": "List the files in this directory", "cwd": "myproject", "max_turns": 5}'

curl -sS https://agsrv.example.net/v1/jobs \
  -H "Authorization: Bearer $AGSRV_API_KEY" \
  -H "Idempotency-Key: muse-vm-task-001" \
  -H "Content-Type: application/json" \
  -d '{"agent": "claude", "prompt": "Summarize README.md", "cwd": "myproject"}'
# Poll GET /v1/jobs/<job_id> from a replacement VM using the same bearer key.
```

Or use the bundled Typer CLI (`agsrv client`), which reads
`AGSRV_BASE_URL` and `AGSRV_API_KEY` (or `--env-file`), generates a fresh
random `Idempotency-Key` for each job (echoed to stderr; pass
`--idempotency-key` to reuse one across retries of one submission), supports
`--out-file` for full JSON output, and polls durable jobs with `job-wait`:

```sh
export AGSRV_BASE_URL=https://agsrv.example.net
uv run agsrv client agents
uv run agsrv client job --agent claude --cwd myproject --prompt "Summarize README.md"
uv run agsrv client job-wait <job_id>
```

## Configuration

Start with three settings. `AGSRV_TMP_STAGING_DIRS` is mandatory since 0.4.0
and has no default: startup fails without a staging directory for the
workspace root's mount (see the deployment property below).
`AGSRV_API_KEY` decides whether the server serves: without it the server
starts, but execution endpoints return 503 unless
`AGSRV_ALLOW_UNAUTHENTICATED=true`. `AGSRV_WORKSPACE_ROOT` confines every
request `cwd` and must not contain the service user's home directory. Other settings can also abort startup when their values are
invalid (for example `AGSRV_CLAUDE_SANDBOX_ALLOWED_DOMAINS`).

| Variable                          | Default                          | Description                                              |
| --------------------------------- | -------------------------------- | -------------------------------------------------------- |
| `AGSRV_API_KEY`                  | unset                            | Bearer token clients must send                           |
| `AGSRV_ALLOW_UNAUTHENTICATED`    | `false`                          | Allow requests with no key configured (local dev only)   |
| `AGSRV_ALLOW_UNSANDBOXED`        | `false`                          | Allow Claude, Muse and agy requests to set `sandbox: false` |
| `AGSRV_WORKSPACE_ROOT`           | current directory                | All request `cwd` values must resolve inside this path   |
| `AGSRV_TMP_STAGING_DIRS`         | **required** (unset: server refuses to start) | `mount_root=staging_dir` pairs, comma-separated; see below |
| `AGSRV_CODEX_BIN`                | unset (SDK bundled binary)       | Optional Codex executable path                           |
| `AGSRV_CODEX_ENABLED`            | `true`                           | Enable Codex                                             |
| `AGSRV_CODEX_MAX_CONCURRENCY`    | `4`                              | Simultaneous Codex runs                                  |
| `AGSRV_MUSE_BIN`                 | unset (PATH search)              | Optional Muse executable path                            |
| `AGSRV_MUSE_ENABLED`             | `false`                          | Enable Muse (disabled by default, requires login)        |
| `AGSRV_MUSE_MAX_CONCURRENCY`     | `4`                              | Simultaneous Muse runs                                   |
| `AGSRV_MUSE_MODEL`               | unset                            | Default model for Muse runs                              |
| `AGSRV_AGY_ENABLED`              | `false`                          | Enable the agy ACP backend (opt-in, requires `agy` login) |
| `AGSRV_AGY_BIN`                  | `agy`                            | `agy` executable run as `agy acp`                        |
| `AGSRV_AGY_MODEL`                | unset                            | Default model; validated against the session's offered models |
| `AGSRV_AGY_MAX_CONCURRENCY`      | `4`                              | Simultaneous agy turns shared by queries and jobs        |
| `AGSRV_TMP_MIN_FREE_BYTES`      | `536870912`                      | Minimum free bytes on /tmp; 0 disables the check |
| `AGSRV_WORKSPACE_MIN_FREE_BYTES`| `1073741824`                     | Minimum free bytes on the workspace filesystem; 0 disables the check |
| `AGSRV_CLAUDE_MODEL`             | unset (SDK default)              | Claude: model used when a request omits `model`          |
| `AGSRV_CLAUDE_PERMISSION_MODE`   | `acceptEdits`                    | Claude: default permission mode                          |
| `AGSRV_CLAUDE_ALLOWED_TOOLS`     | `Read,Write,Edit,Bash,Glob,Grep` | Claude: default auto-approve list (not a restriction; see below) |
| `AGSRV_CLAUDE_MAX_CONCURRENCY`   | `4`                              | Simultaneous Claude runs; excess requests get HTTP 429   |
| `AGSRV_MAX_TIMEOUT_SECONDS`      | `3600`                           | Default and maximum run duration                         |
| `AGSRV_TURN_IDLE_SECONDS`        | `1800`                           | A turn with no backend output for this long fails `idle_timeout` and frees its workspace lease. Keep it above the longest single tool call (Claude's `Bash` tool allows up to 600 s of silence) |
| `AGSRV_WORKSPACE_LEASE_WAIT_SECONDS` | `5`                          | How long a synchronous `/v1/query` waits for a busy workspace before HTTP 409 `workspace_busy` |
| `AGSRV_JOBS_DB_PATH`             | `~/.local/state/agsrv/jobs.sqlite3` | Persistent SQLite database (single worker only) |
| `AGSRV_JOBS_MAX_PENDING`         | `32`                             | Maximum queued and running jobs (429 when full) |
| `AGSRV_JOBS_RETENTION_SECONDS`   | `86400`                          | Terminal record and idempotency-key retention (24 h) |
| `AGSRV_JOBS_MAX_PAYLOAD_BYTES`   | `262144`                         | Maximum canonical request size |
| `AGSRV_JOBS_MAX_RESULT_BYTES`    | `1048576`                        | Maximum persisted result size |
| `AGSRV_MAX_REQUEST_BYTES`        | `1048576`                        | Maximum raw request body (413), checked with credentials before the body is read |
| `AGSRV_CLAUDE_SANDBOX_ALLOWED_DOMAINS` | GitHub, PyPI, and npm hosts (see below) | Claude: comma-separated egress allow-list for sandboxed Bash; set-but-empty means no egress |

Each turn uses a private `.agsrv-tmp-<random>` directory in its working
directory. Claude receives it as `TMPDIR` in the SDK environment. For Codex, the
per-turn thread configuration carries
`shell_environment_policy.set.TMPDIR`; this is verified at the request-payload
level (a mocked `thread_start` test) and was also observed live on 2026-11-21:
in the reference deployment a Codex child printed a `TMPDIR` inside its
working directory during a smoke run. Treat the live behaviour as
environment-dependent — bubblewrap's socket-directory constraint can prevent
observing it on other hosts. Codex read-only sandboxes still enforce their
normal write restrictions. Before a turn, agsrv checks free space on `/tmp`, the
workspace root and the working directory (measured on the held descriptors, so
a working directory on a separate mount must pass its own check) and returns
HTTP 503 when either enabled threshold is unmet. Queued work is checked again,
after its last wait, immediately before creation. The Claude rate-limits route
spawns a Claude child process and gets the same admission, preflight and
`TMPDIR` handling, but takes no workspace lease (its `tools=[]` turn cannot
touch its fresh scratch directory); the Codex rate-limits route starts no
workspace turn.
Muse queries and jobs spawn a `muse serve` child per turn in the working
directory and get the same admission, preflight and per-turn directory, exported
as `TMPDIR` in the child's environment (verified at the spawn-options level only;
a live Muse host observing the value has not been verified). The Muse probe and
rate-limits route spawn a host with no working directory and start no workspace
turn, so they have no guard treatment.

### Temporary directory design and threat model

> **Breaking deployment requirement (0.4.0).** `AGSRV_TMP_STAGING_DIRS` has no
> default and is **mandatory**. If the workspace root's mount has no configured
> staging directory, **startup fails with a fatal error** naming the missing
> configuration; agsrv no longer starts and then answers every turn (including
> `/v1/query`, `/v1/jobs` and `/v1/agents/claude/rate-limits`) with HTTP 503.
> Existing deployments must provision a staging directory *before* upgrading.

**Required deployment property.** Turns need one pre-provisioned,
service-controlled *staging* directory per workspace mount, configured with
`AGSRV_TMP_STAGING_DIRS` (comma-separated `mount_root=staging_dir` pairs; the most
specific mount root containing the working directory wins). The workspace root's
own mount must have one. Each staging directory must be owned by the service,
mode `0700`, outside the workspace root, on the **same mount** as its mount root
(not merely the same filesystem: a bind mount of one filesystem shares `st_dev`
yet makes `renameat2` fail with `EXDEV`), and unreachable by workspace writers.
Startup opens and validates every staging directory and fails on an unsafe one:
not a service-owned `0700` directory, inside the workspace root, below `/tmp`,
`/var/tmp`, `/dev/shm` or the system temp directory (all child-writable), or not
on the mount of its mount root. The mount check is a rename round trip of a
probe directory from staging into the mount root and back, so the service must be
able to create entries in each configured mount root. Descriptors are held for the
life of the server. A working directory on a nested mount that is not covered by
its own staging directory fails closed per turn (HTTP 503). A local filesystem
with atomic rename and `RENAME_NOREPLACE` support is required; `EXDEV`,
unsupported flags or a missing `renameat2` fail closed. Example:
`AGSRV_WORKSPACE_ROOT=/srv/ws`
`AGSRV_TMP_STAGING_DIRS=/srv/ws=/var/lib/agsrv/stage`.

The workspace root must be contained in at least one `mount_root` key; keys
below the workspace root are also valid and cover the working directories
under them (the most specific containing key wins). Each key must be a
directory the service can write to on the same mount as its staging
directory; it need not be the mount point itself. Keying on the filesystem
root `/` fails when the service cannot create its probe entries there (for
example `Permission denied` on `.agsrv-probe-…`). The example pair above is
the working shape: the workspace root as key, the staging directory as
value.

Other writers may share the working directory and can list it, rename or remove
entries, substitute real directories or symlinks, and change ancestors. Random
names and the workspace lease do not establish ownership of an entry, so
ownership is decided by an open descriptor, never by a name. The protected object
is the top-level tree agsrv created for the turn (its contents are disposable);
a different entry substituted for it must survive, even if empty or owned by the
service user.

- **Admission.** The accepted working directory is opened once by walking from
  the workspace-root descriptor, one component at a time, with
  `O_DIRECTORY | O_NOFOLLOW`, and that descriptor is held by the request or job
  (including through the job queue and detached Codex execution). After the last
  wait the walk is repeated and compared with `os.path.samestat`; a missing
  component, symlink or different directory fails the turn (HTTP 503) before
  anything is published or launched. All later server mutations use the held
  descriptor, so a later symlink swap cannot redirect them.
- **Create privately, publish atomically.** The directory is created in staging
  (`mkdir` under a random name, then opened relative to the staging descriptor
  with `O_NOFOLLOW | O_DIRECTORY`; the held descriptor must be an empty
  directory, receives mode `0700` via `fchmod`, and supplies the identity used
  later; there is no name-based `chmod`) and then published into the working directory
  with `renameat2(RENAME_NOREPLACE)`, which never overwrites an existing entry,
  even an empty directory. `O_CREAT | O_EXCL | O_DIRECTORY` is not used (it fails
  with `EINVAL` on Linux 6.4 and later).
- **Reclaim before delete.** Cleanup renames the public entry from the held
  working-directory descriptor back into staging (no-replace), checks it against
  the held descriptor, and only on a match deletes the contents *through the
  held directory descriptor* (`shutil.rmtree(entry, dir_fd=child_fd)` for each
  entry; symlink-attack resistant, required at startup). The only name-based
  removal is the final `rmdir` of the then-empty directory under the staging
  parent. These checks assume staging is reachable only by the service account
  (see the limits below). On a mismatch
  nothing is traversed or deleted: the entry is renamed back if the public name
  is free; otherwise it stays in staging and its recovery name is logged.
- **Off the event loop, shielded.** Cleanup runs in one worker thread. If the
  owning task is cancelled (repeatedly, too) the same worker is awaited to the
  end, and only then is cancellation propagated and the workspace lease released.
  Each cleanup worker owns private duplicates of the descriptors it uses, and
  at shutdown pending cleanups and turn owners are drained before the shared
  descriptors are closed.
- **Rollback.** A failure after the private `mkdir` removes the staged directory
  by its private name; a failure after publication runs the full
  reclaim-and-verify sequence. The original error, result or cancellation is
  preserved; uncertain or partly removed entries are retained and logged.

Residual risks:

- Children receive a `TMPDIR` path *string* and resolve it (and their cwd) in
  their own namespace at the time of use. A writer can substitute the leaf or an
  ancestor, so a child can fail, write into a replacement, or follow a symlink if
  its sandbox permits. agsrv's own operations stay on the held descriptors and
  cannot be redirected, but give the child's path lookup no identity guarantee.
- A descriptor identifies its object even if an ancestor is moved; continuous
  containment against reparenting needs additional namespace or permission
  constraints.
- Turn contents are disposable: anyone able to put data *inside* the genuine turn
  tree puts it in cleanup scope. A writer that repeatedly moves entries, a
  surviving writer that keeps modifying contents, filesystem errors or process
  death can prevent reclamation. A crash can leave a public or staged entry;
  there is deliberately no name-based scavenger. Subdirectories made
  non-listable by a child may keep a partially removed entry in staging (logged).
- `0700` is also a deployment property: an unrestricted same-UID child that can
  reach staging (for example by reading `AGSRV_TMP_STAGING_DIRS` from the
  service's `/proc/<pid>/environ`) can enumerate and rename entries there. A writer
  that can reach the staging directory defeats the setup and cleanup guarantees:
  the published-tree identity, the target of the mode change and the deletion of
  content are no longer assured. The guarantees hold only while staging is
  reachable solely by the service account; processes under the same UID are
  outside them, and real isolation requires separate credentials or
  namespaces. A `umask` that clears the owner bits makes the new directory
  unopenable; the turn then fails (HTTP 503) and the staged entry is left
  for the operator. Mount
  administration, service compromise, malicious filesystems and the trusted
  anchors (workspace root, staging directory and their ancestors) are outside
  the model.
- A live Codex child observing `TMPDIR` was observed in the reference
  deployment, as noted above; on other hosts the bubblewrap constraint may
  still prevent observing it.

The default sandbox domains are `github.com`, `api.github.com`,
`codeload.github.com`, `uploads.github.com`, `raw.githubusercontent.com`,
`objects.githubusercontent.com`, `release-assets.githubusercontent.com`,
`pypi.org`, `files.pythonhosted.org`, and `registry.npmjs.org`.

Domain entries are trimmed and lowercased, and empty
comma-separated entries are dropped (`a.com,,b.com` is two entries; a set but
empty or blank list means no egress). Each entry must be an ASCII hostname with
at least two DNS labels, each 1-63 characters (letters, digits, inner hyphens),
and at most 253 characters in total. A single leading `*.` wildcard is allowed;
embedded wildcards, empty labels (`a..com`), trailing dots, and raw Unicode
names (use punycode, `xn--...`) abort startup. Entries are checked as ASCII
before lowercasing, so look-alike characters such as the Kelvin sign are rejected.

Codex requests use `"agent": "codex"` and may set `options.sandbox` to
`"read-only"` (default) or `"workspace-write"`, and `options.network_access`
to a boolean (default `false`). Set `options.service_tier` to `"fast"` (alias
`"priority"`), `"flex"`, `"ultrafast"`, or `"default"` (standard routing).
Omit the tier to use Codex's configured routing. Codex threads are ephemeral,
approvals are denied, and the sandbox mode and network access are applied as a
Codex permission profile.
Rate limits come from `account/rateLimits/read`. The Claude rate-limits route
runs the local `/usage` command and returns normalized windows and the raw text.
If the output cannot be parsed, it returns `available=false`.

Muse runs (disabled unless `AGSRV_MUSE_ENABLED=true` and the service user is
logged in to `muse`) use `muse serve --no-session-log --contributor-mode off`
and deny-all approvals. The host sandbox is on by default; when
`AGSRV_ALLOW_UNSANDBOXED=true`, a request may opt out per turn with an explicit
`"sandbox": false` (adds `--disable-sandbox`); otherwise it is rejected with 403.
Muse requires the same SDK/host version coupling as Codex
(`muse-code-sdk==1.4.24` matches `muse 1.4.24`); upgrade them together.
Sessions are memory-only (`--no-session-log`) and the backend fails closed when
durability is not ephemeral. `GET /v1/agents` reports `muse` health with a
cached probe and never leaks paths or credentials.

agy runs (disabled unless `AGSRV_AGY_ENABLED=true` and the service user is
logged in to `agy`) spawn one unmodified `agy acp` child per turn over stdio,
with `--log-file` in the turn's private directory (also its `TMPDIR`) and
`--sandbox` unless the request sends `"sandbox": false`. The child runs with
the service user's **real** HOME (from the password database) so the official
runtime uses its existing personal login; the Claude backend's cache/HOME
redirection is never applied, and API-key or Vertex credentials are removed
from the child environment. agsrv never handles agy tokens. Each child is
initialized before use: a protocol-version mismatch or a missing required
capability fails closed, while `agentInfo.version` drift (agy auto-updates) is
recorded in `backend.version_drift` and accepted. Every
`session/request_permission` is denied, `session/cancel` is sent on deadline,
disconnect or job cancellation, and the child's process group is stopped and
reaped after every turn. Completion is classified only from `stopReason` and
JSON-RPC error codes. `--sandbox` containment has not been independently
measured; keep the backend disabled until it has been for your deployment.

## Agent health and rate limits

`GET /v1/agents` reports each agent's `enabled` / `healthy` state from cached
availability probes (approximately 30 seconds), and queries return 503 when
the selected agent is disabled or unavailable. The Claude probe runs the local
`/usage` command and consumes no tokens or subscription allowance; the Muse
probe checks that a `muse serve` host starts with ephemeral durability and
sandboxing available. The endpoint never returns 429: while an agent's
utility slot is busy it serves that agent's last cached value.

Read-only utility operations — the rate-limits routes and the listing's
availability probes — never take a work slot (`AGSRV_*_MAX_CONCURRENCY`).
Each agent has one dedicated utility slot instead, so quota checks keep
working while work turns saturate the agent, and a hung utility operation
(still bounded by its timeout) can never hold a work slot. Every rate-limits
route caches its result for 60 seconds and coalesces concurrent polls into one
backend read; while the utility slot is busy (a listing probe, or a timed-out
read still being cleaned up) the route serves the last known result, even if
expired, and returns 429 only when it has none yet. Only these dedicated
routes are exempt: a `/v1/query` or `/v1/jobs` request whose prompt is
`/usage` is an ordinary work turn. Probes that run inside a work turn (before
its first use, or after the cache expires) use that turn's own work slot.

Each agent also has a rate-limits route (see the endpoints table): Claude's
returns the local `/usage` result, Codex's the typed
`account/rateLimits/read` response, Muse's an active `usage/refresh` request, and agy's the local `agy usage --json` result, all without a model turn. Muse's
request uses an experimental host API; if it fails or has no usable windows,
the route returns `available: false`. The agy route requires agy 1.5.22+
(the first release with the `usage` subcommand); older binaries likewise
return `available: false`. See
[docs/api/rest-api.md](docs/api/rest-api.md) for the exact response shapes and
the precise health definitions.

## Security model

- **The API key is a shell.** Holding the key is equivalent to running a shell
  as the service user (with the workspace as the starting directory). Protect
  it accordingly; the default Claude Bash sandbox is only one part of defence in depth.
- **API key required by default.** Without `AGSRV_API_KEY` (or with an empty
  one), execution endpoints return 503 unless
  `AGSRV_ALLOW_UNAUTHENTICATED=true` is set explicitly. With that setting the
  server logs a startup warning and accepts only `localhost`, `127.0.0.1`, or
  `[::1]` as the request host. Bind to loopback as well. Keys are compared in
  constant time.
- **`allowed_tools` is an auto-approve list, not a restriction.** It names the
  tools a run may use without a permission decision; it does not remove other
  tools, and under the default `acceptEdits` mode file edits are approved
  regardless. The server-side `AGSRV_CLAUDE_ALLOWED_TOOLS` is only a default — any
  key holder can send a different list per request.
- **The agent can read the server's secrets.** A Claude run inherits the service
  environment, including `ANTHROPIC_API_KEY` and the Claude login credentials.
  `AGSRV_API_KEY` is blanked in that environment, but this is not isolation: a
  same-user process can still read it from the server's `/proc` entry or env
  file. Prompt-injected workspace content can therefore
  exfiltrate these secrets; do not point the service at untrusted workspaces. The
  default-on sandbox only narrows the Bash path (see below). Muse hosts inherit
  the service environment except for `AGSRV_API_KEY`, `ANTHROPIC_API_KEY`,
  `CLAUDE_CODE_OAUTH_TOKEN`, `CLAUDE_CODE_MESSAGING_TOKEN`, `GH_TOKEN`, and
  `GITHUB_TOKEN`.
- **Sandbox opt-outs are disabled by default.** Claude, Muse and agy requests
  with `sandbox: false` (including jobs) are rejected with 403 unless
  `AGSRV_ALLOW_UNSANDBOXED=true` is set explicitly.
- **Default-on Bash sandbox.** Claude requests default to `sandbox: true` and
  run Bash and its child processes inside the CLI sandbox. Set `sandbox: false`
  only for a deliberate control operation that needs access to the host:
  writes are limited to the working directory, temp, and a dedicated cache
  directory; egress is limited to the allow-list; the systemd/D-Bus user bus is
  unreachable; common secret directories are unreadable; and the API keys are
  unset in the Bash environment. The sandbox is fail-closed
  (`failIfUnavailable`): if it cannot start, the run fails rather than running
  unsandboxed. A sandboxed request is also rejected with 403 when its
  effective permission mode (request value, else `AGSRV_CLAUDE_PERMISSION_MODE`) is
  `auto` or `bypassPermissions`, because those modes can approve hosts outside
  the allow-list; and when the resolved `cwd` is `~/.cache`, an ancestor of it
  (including the service home directory), or inside `~/.cache` outside
  `~/.cache/agsrv-sandbox`, because the CLI makes the whole working directory
  writable. Sandboxed runs use only the CLI bundled with the SDK (they fail
  closed if it is missing) and verify that the cache directory is a real
  directory owned by the service user, tightening it to mode 0700. Limits to be
  aware of: only Bash is covered, not
  Read/Edit/Write, Glob/Grep, WebFetch, or MCP. Because `Read` is auto-approved,
  secret files such as the service env file can still be read, and anything
  readable can be exfiltrated to allow-listed hosts (GitHub). The current `gh`
  access token stays readable so push and PR creation work (see below); use a
  minimal-scope login.
- **GitHub CLI credentials.** If the service user is logged in with `gh`, agents
  receive the current access token only, never the refresh token. Immediately
  before every query and job, and every 60 seconds while at least one is
  running, agsrv lets the host's `gh` refresh its login and writes the access
  token to a generated configuration in `<AGSRV_JOBS_DB_PATH>.gh/` (directory
  `0700`, file `0600`, replaced atomically). Agents get `GH_CONFIG_DIR` pointing
  there, and inherited `GH_TOKEN`/`GITHUB_TOKEN` values are removed. The file is
  deleted when the last run ends and at startup; an idle server does not check.
  - A login that cannot be confirmed fresh fails the run before it starts
    (HTTP 503 or job error `gh_credential_unavailable`), with no fallback. A
    failed check during a run keeps the staged file until its token expires and
    is retried.
  - Runs share the staged file, so it stays tied to one account until the last
    of them ends. If the active `gh` account changes, the file is removed and
    new runs fail with `gh_credential_unavailable` until then. The same applies
    to a login made while a run started without one is active.
  - Without a `github.com` login, runs start without a GitHub credential.
    `gh_credential` in `GET /v1/activity` reports the state.
  - The login must be stored by `gh auth login` for `github.com` (`gh` 2.40.0
    or later); `GH_TOKEN`,
    `GITHUB_TOKEN` and `GH_CONFIG_DIR` in the service environment are ignored.
  - Whether an agent can still read the host's own `gh` configuration
    (`~/.config/gh`, including symlink targets) depends on the backend:

    | Backend | Host `gh` configuration                                             |
    | ------- | ------------------------------------------------------------------- |
    | Claude  | Denied to sandboxed Bash and to the file tools. With `sandbox: false`, Bash can read it |
    | Codex   | Denied by the permission profile of the turn. MCP servers and hooks from the service user's Codex configuration run outside it |
    | Muse    | **Not isolated**: ephemeral hosts accept no custom permission profile |
    | agy     | **Not isolated**: `agy acp` has no option to deny reads              |

- **Workspace confinement.** Request `cwd` is resolved (symlinks included) and
  must stay inside `AGSRV_WORKSPACE_ROOT`. Note this confines the agent's
  starting directory, not what its tools (e.g. `Bash`) can reach; run the server
  as an unprivileged user or in a container for real isolation.
  It is not a meaningful boundary on its own: with `Bash` auto-approved, the
  default posture is already shell-equivalent.
  A request without `cwd` runs in a fresh per-turn scratch directory
  (`<root>/.agsrv-scratch/<id>`, removed afterwards if left empty), so it never
  leases the workspace root and cannot block other turns. A scratch directory
  that holds output is kept; pass its path (as shown in the job's `workspace`)
  as an explicit `cwd` to continue in it. Empty leftovers from crashed turns are
  removed at startup. If `.agsrv-scratch` is replaced by a symlink or file, it
  is unlinked (never followed) and recreated on the next request.
  **Breaking change (0.7.1):** omitting `cwd` used to run in the workspace root;
  it now runs in an empty scratch directory. Clients that relied on root files
  must send `cwd: "."` explicitly.
- **Client disconnects.** Claude `POST /v1/query` promptly cancels the run and frees
  its concurrency slot when the client disconnects. Durable `/v1/jobs` runs
  are owned by the server and continue after the client disconnects.
- **Bind and TLS.** Bind to loopback or a private interface and put TLS in front
  (reverse proxy, Tailscale, or an SSH tunnel). The API key travels in a header.
- **Claude statelessness.** Request bodies containing `resume`, `session_id`, or any
  other unknown field are rejected with 422. Runs are hermetic: CLI session
  persistence is disabled, so no resumable transcript is written, and host
  and project settings are not loaded (`setting_sources` is empty), so hooks
  or MCP servers from those settings cannot leak into a run. Auto memory is
  disabled (`CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`), and MCP configuration is
  strict and isolated. Managed policy settings and `~/.claude.json` still load.
  Sandboxed runs can invoke the owner's skills in `~/.claude/skills` (as
  `user:<name>`): they load through a skills-only local plugin at
  `~/.cache/agsrv-skills/user` (a single `skills` symlink, outside every
  sandbox-writable path), not through user settings. Requests cannot add skills:
  a skill store or skill resolving into the workspace or sandbox cache is skipped.
  The default system prompt is the Claude Code preset. What still persists after
  a run: files the agent creates or edits in the workspace, and ordinary CLI
  bookkeeping under `~/.claude`.

## Durable job contract

`POST /v1/jobs` requires the same validated Claude/Codex request as
`POST /v1/query`. Provide a stable `Idempotency-Key` on retries: an identical
request reuses its original `job_id`, while conflicting content returns 409.
Poll `GET /v1/jobs/{job_id}` until `succeeded`, `failed`, `cancelled`, or
`interrupted`; cancellation is requested via POST to `/cancel`.
A result with `is_error: true` is recorded as `failed`. Error codes are
sanitized. Non-terminal jobs are bounded, and queue saturation returns 429
with `Retry-After`. Expired terminal records and idempotency keys are removed
after 24 hours by default. Jobs run in-process and **do not survive process
termination**. A graceful shutdown (SIGTERM, SIGINT) marks every unfinished
job, queued or running, `interrupted`. After an abrupt exit, jobs that had
started (`running`) become `interrupted` on the next start without replaying filesystem or Git side effects. Jobs that were
queued but never started (`started_at` is null) are re-validated against the
current policy and re-scheduled; one that no longer validates fails with
`revalidation_failed` (this includes a job whose explicit `cwd` was an empty
scratch directory, since empty scratch directories are removed at startup), and
any beyond `AGSRV_JOBS_MAX_PENDING` fail with `queue_full`. Only one uvicorn worker may
use a given SQLite database; the server rejects concurrent owners via a lock
file alongside the database. Synchronous queries and jobs targeting overlapping
workspace directories are serialized: a job waiting for the lease stays
`queued` and reports `"waiting_for": "workspace"`, while a synchronous query
fails fast with HTTP 409 `{"code": "workspace_busy"}` (and `Retry-After`) after
`AGSRV_WORKSPACE_LEASE_WAIT_SECONDS`. A turn that produces no output for
`AGSRV_TURN_IDLE_SECONDS` is torn down and fails `idle_timeout` (HTTP 504 for
queries), releasing its lease. On idle timeout the turn's whole process tree
(CLI and tool grandchildren, identified by a per-turn environment marker) is
killed; processes of other requests and the health probe are not. A single tool
call that stays silent longer than the idle limit is aborted, so size it above
your longest build or test step. `GET /v1/jobs` lists the caller's jobs newest
first (without result bodies) with `workspace` and `waiting_for`; filter with
`?status=queued|running|succeeded|failed|cancelled|interrupted`. agy results
expose `permission_denials` at the top level; a turn with no text is
`empty_result`, or `permission_denied` when permissions were denied; a JSON-RPC
failure of the turn reports `agy_rpc_error` (numeric code in `backend.error_code`). Oversized transcripts are omitted with
`messages_truncated: true` while retaining the final answer. If even the core
result exceeds the size limit, `result_truncated: true` preserves a minimal
outcome summary. Shared API keys represent one caller and authorize access to the
same job records; use a separate server/key for caller isolation.

## Activity contract

`GET /v1/activity` (same bearer auth as `/v1/jobs`; also available as
`agsrv client activity`) returns a point-in-time snapshot of in-flight
operations only. It never exposes prompts, results, headers, credentials, or
environment values.

```json
{
  "generated_at": "2026-01-01T00:00:00Z",
  "activities": [
    {
      "activity_id": "q_0123456789abcdef",
      "kind": "sync_query",
      "agent": "codex",
      "model": "gpt-x",
      "workspace": "/srv/workspaces/myproject",
      "state": "running",
      "waiting_for": null,
      "job_id": null,
      "started_at": "2026-01-01T00:00:00Z"
    }
  ],
  "counts": {"sync_query": 1, "job": 0, "total": 1},
  "capacity": {"claude": {"limit": 4, "in_use": 0}, "codex": {"limit": 4, "in_use": 1}, "muse": {"limit": 4, "in_use": 0}, "agy": {"limit": 4, "in_use": 0}}
}
```

`kind` is `sync_query` or `job`; `agent` is `claude`, `codex`, `muse`, or
`agy`. `model` is the requested model or null, `workspace` is an absolute path
or null, and `job_id` is set only for jobs (a job is never also counted as a
synchronous query). `state` is `running` or `waiting`; while waiting,
`waiting_for` is `slot` (agent concurrency slot), `workspace` (exclusive
workspace lease), or `probe` (availability handshake). Entries are sorted by
`started_at`, then `activity_id`. Health, info, agent listings, rate limits,
the activity call itself, and standalone availability probes are excluded.

`capacity.<agent>.in_use` counts held agent slots: synchronous turns, running
jobs, in-lease probes held for a turn, and detached cleanup that still holds a
slot after a disconnect. Detached Codex, agy, and Muse cleanup continues after
its activity entry disappears at disconnect, while `in_use` keeps counting the
slot until cleanup finishes. Utility (rate-limit and listing probe) slots are
excluded from capacity.

## Development

Requirements: Python 3.11–3.14 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/dceoy/agsrv.git
cd agsrv
uv sync
uv run agsrv server
```

Since 0.4.0 the last command needs `AGSRV_TMP_STAGING_DIRS` set first — see
[docs/api/deployment.md](docs/api/deployment.md) (Local development).

Swagger UI is at `http://127.0.0.1:8000/docs`.

```sh
uv run ruff format --check .
uv run ruff check .
uv run pyright .
uv run pytest
uv run mkdocs build --strict
```

Dependency versions are tracked in the committed `uv.lock`.

## License

AGPL-3.0-only. See [LICENSE](LICENSE).
