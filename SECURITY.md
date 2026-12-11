# Security

## Reporting a vulnerability

Please report anything that should not be public until it is fixed **privately**, through GitHub's private
vulnerability reporting: the repository's **Security** tab, **Report a vulnerability**
([direct link](https://github.com/Asofwar/Strata-Turbo/security/advisories/new)). Say what you found, how to reproduce it
(the request, the config keys involved, the Strata version), and what an attacker gains. We answer there, fix it in
a release, and credit you in the advisory unless you ask us not to.

Ordinary hardening ideas and findings that are safe to discuss in public are welcome as an
[issue](https://github.com/Asofwar/Strata-Turbo/issues) (upstream's [#544](https://github.com/Niko1221/Strata/issues/544)
collects audit findings) or as a pull request, which we review like our own code.

Supported: the latest release. Fixes go into the next release, not into older ones.

## What the server exposes

Strata runs a model on your PC and serves it over HTTP (`serve/server.py`). Out of the box it is reachable from
this PC only. The details and every setting are in [docs/DETAILS.md](docs/DETAILS.md) ("From other devices",
"Host names", "Web pages without an API key", "Tools from MCP servers").

- **Where it listens.** `127.0.0.1` by default. `--host 0.0.0.0` (or `"host"` in `strata-<model>.json`) opens it to
  your network, and the server then warns when no API key is set.
- **API key.** `"api_key"` in the run config (or `STRATA_API_KEY`) is required on `/v1/*` and on every endpoint
  that shows the model's state, requests or answers (`/status`, `/metrics`, `/settings`, `/mcp`, `/props`, `/slots`,
  `/api/requests`, `/config`) and on every `POST`. It is compared in constant time. Set one before you open the
  server to your network or put a tunnel in front of it.
- **Host check (DNS rebinding, 0.1.38).** Without an API key the server answers only requests whose `Host` is a name
  it knows (`localhost`, an IP address, the address it listens on and, when it listens beyond this PC, this PC's
  name). Others get 403. `"allowed_hosts"` adds names; with an API key the key decides.
- **Origin check (0.1.38).** Without an API key, a browser `POST` to `/v1/*` from another web site's page (it carries
  an `Origin` header) gets 403 unless that origin is Strata's own page, `localhost`, an allowed host, or listed in
  `"trusted_origins"` / `"cors_origins"`. Changing settings (`/settings`, and `/config`: the few run config keys the
  page's Model settings may change - never the network, key, MCP or program keys), `/load` and `/unload` and the
  MCP tools are accepted only as JSON from Strata's own page (or `"trusted_origins"`), so a page elsewhere cannot
  change settings or run tools.
- **CORS** is off unless `"cors_origins"` lists origins, and then only for `/v1/*`.
- **MCP tools** are opt-in: only the servers you put in the run config, only for requests from Strata's own page
  that ask for them. They run with your user's rights, and the model decides when to call them.
- **The request monitor** (`/api-monitor`, which keeps the last prompts and answers in memory) is off unless
  `"api_monitor": true` is set. Apart from it, the server keeps in its process memory the text and tokens of its
  last few prompts, whatever `"api_monitor"` says, to encode the next turn faster; no endpoint shows them, and they
  are gone when the server stops.

## The Terminal

The **Terminal** (`strata`, `bin/strata` in a checkout) starts, watches and stops the engine's server. What it adds to the section
above:

- **The Terminal talks to its server through an owner channel.** One owner process per installation starts and ends the engine,
  and a second client (the monitor) attaches to it. On Linux that is a private Unix socket in a folder only you can open. On Windows it
  is a TCP listener on `127.0.0.1` that answers only requests carrying a 256-bit token kept in an owner-only folder. That is a weaker
  guarantee than a socket other users cannot open: on Windows the token is what protects it, as with any loopback service that has a
  token (`strata_control/owner_transport.py`).
- **Starting a model and serving never download anything.** Downloads happen only in setup, `UPDATE.bat` / `update.sh` and the
  easy installer's update. They come from the fork's GitHub releases and are checked against their SHA-256 (the easy installer's
  update script must be listed in the release's `SHA256SUMS.txt`). Models and saved tuning are never replaced by an update.

### How far to trust `curl | sh` and `irm | iex`

The fork installs with one line:

```sh
curl -fsSL https://github.com/Asofwar/Strata-Turbo/releases/latest/download/install.sh | sh
irm https://github.com/Asofwar/Strata-Turbo/releases/latest/download/install.ps1 | iex
```

Piping a script into a shell runs whatever the server sends, so it deserves the same care as running any downloaded program.
The Windows script downloads `Strata-Turbo-<version>-windows-cuda13.zip` from the latest release, checks it against the release's
`SHA256SUMS.txt`, unzips it and runs `START-HERE.bat`. The Linux script downloads the release's source and runs `./setup.sh`, which
builds the engine on your PC (the fork has not tested Linux). The fork does not publish the
Terminal archive, `install-manifest.txt` or a signed feed.

Those checks have a limit. `SHA256SUMS.txt` comes from the same release as the zip, so all trust rests on HTTPS and on the
`Asofwar/Strata-Turbo` GitHub release itself. The check catches a damaged or half-finished download; it does not protect you if the release has
been replaced by someone who controls it.

If that is not enough: save the script (`curl -fsSLO https://github.com/Asofwar/Strata-Turbo/releases/latest/download/install.sh`), read it, and
run it from the file; or clone the repository and build from source, and check the code you build.

Strata has not had an outside security audit yet.
What Strata downloads, when it uses the internet, what stays on your PC and how downloads are checked is written up in [docs/SAFETY.md](docs/SAFETY.md).
