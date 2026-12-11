# Is Strata safe and private?

This page says what Strata Turbo downloads, where from, when it uses the internet, what stays on your PC and how the
downloads are checked. Everything here comes from reading the code of this version. Each section names the files, so you or
anyone you trust can check it. Where Strata does less than you might hope, the page says so.

## At a glance

- **Your prompts, files, pictures and models stay on your PC.** They leave only when you choose it: you open the server to
  other devices or to the internet, or a program you connect sends them somewhere.
- **There is no telemetry.** Strata sends no usage data, no crash reports and no analytics, and has no account to sign in to.
- **Starting and running a model never downloads anything.** Downloads happen only in setup, `UPDATE.bat` / `update.sh` and
  the easy installer's update.
- **The server listens on your PC only.** Reaching it from another device needs an API key.
- **Once a model is downloaded, Strata runs without internet.** Starting, loading and serving need no connection.
- **Downloads are checked.** Every model file has a fixed SHA-256 and size, and the engine and the release files are checked
  against their SHA-256 (the details are [below](#how-downloads-are-checked)).
- **The code is open.** Anyone can read it, and security problems go to [SECURITY.md](../SECURITY.md).

## Does Strata phone home?

No. A search of the Terminal, the engine server and the installers found no analytics library, no crash reporter and no code
that reports usage anywhere.

Some things sound similar and stay on your PC: the Monitor, `/metrics` and `/v1/telemetry` show hardware readings
(temperature, speed, memory) to you. They are served from your own PC, and they need your API key when you set one.

Like any download, each connection below shows the other side your IP address and the file you asked for.

## When Strata uses the internet

| What | Where it goes | When |
| --- | --- | --- |
| Model files, the picture reader, the speed-up layer (MTP) | huggingface.co, or the mirror in `HF_ENDPOINT` if you set one | When you install a model |
| The same files from ModelScope, for PCs that cannot reach Hugging Face | modelscope.cn | Only if you ask for it (`--source modelscope`). Strata never switches to it by itself |
| The engine zip (`strata-windows-x64.zip`) and its SHA-256 | GitHub Releases of Asofwar/Strata-Turbo, and api.github.com for the checksum | When `START-HERE.bat` (`setup.py`) finds no engine in the folder, or an outdated one |
| The easy installer's update check | github.com: the redirect of `releases/latest` of Asofwar/Strata-Turbo, then that release's `easy-install.ps1` and `SHA256SUMS.txt` | When you start Strata from the easy installer's icon. Off with `no-auto-update.txt` or `STRATA_NO_AUTO_UPDATE=1` |
| llama.cpp source code (a fixed commit) | github.com/ggml-org/llama.cpp | During a model install, if it is not on your PC yet. Strata uses only its model-preparation scripts |
| An image link in an API request | The address in the link | Only when a program sends your server a request with an `http(s)` image link. `--offline` refuses it |
| Remote tool servers (MCP) | The address you put in the run config | Only when you add one |

That is the full list found in the code. Some details:

- **Starting and serving never download.** `strata serve` and `serve/server.py` fetch nothing.
- **The engine itself has no network code.** The part of Strata that runs the model (`src/`, `include/`) contains no
  networking.
- **Building from source** reaches more places. Python from python.org or winget (`START-HERE.bat`), Python packages from
  PyPI (`requirements.txt`, pinned versions), NVIDIA's CUDA libraries from PyPI and, on Ubuntu and Debian, NVIDIA's apt key and
  packages, the Vulkan SDK from LunarG, and llama.cpp and stable-diffusion.cpp source from GitHub. These run only while you
  run the setup.

## What stays on your PC

- **Prompts, attached files and pictures** are handled by the engine on your PC. Models are in the folder you chose.
- **The server listens on `127.0.0.1`**, this PC only (`serve/server.py`, the `--host` option).
- **Opening it to the network needs a key.** Setup accepts `--host 0.0.0.0` only together with `--api-key`. The bare engine
  server (`serve/server.py`) only prints a warning if you open it to your network without a key, so set one yourself in that
  case.
- **Programs you connect** (Claude Code, Codex, and so on) are separate programs with their own network behaviour. Strata
  does not control what they send.

The server also has browser protections (a host check, an origin check, no CORS by default). They are in
[SECURITY.md](../SECURITY.md#what-the-server-exposes).

## How downloads are checked

**Model files.** Every model file that `setup.py` downloads has a fixed SHA-256 and size, written in the code, so the check
needs no network: the Qwen3.8-Flash-Next files, Swift 1.5, the Coder, the Unsloth sizes, the Gyro files, Qwen3.6, the NVFP4
packs, the fork's Cyber-Tiel and Ornith files, the picture reader, the image model files and the speed-up layer (MTP, tensor by
tensor). A file that does not match is deleted and the install stops. A file whose size on the server is not the pinned size
stops it before the download starts.

- If the pinned version of a file is gone from Hugging Face, the install stops and says to update Strata. It does not take
  the repository's current file instead. A tester can set `STRATA_ALLOW_UNPINNED=1` to take the current file anyway, without
  the check. It is off by default, and setup says so when it is set.
- Starting a model does not check its files, and running setup again for a model you have does not download or hash them
  again. A file installed before these hashes existed is kept as it is.
- Files from ModelScope are checked against the same fixed SHA-256. A file without a pin is checked against the hash
  ModelScope publishes, and setup warns when it publishes none.
  (`setup.py`: `REPO_PINS`, `download`, `verify_sha256`; `tools/mtp_fetch.py`.)

**The engine.** `setup.py` checks the engine zip against the SHA-256 that GitHub's API publishes for that release file. If
GitHub cannot say (offline, rate limit), setup warns and installs anyway. `STRATA_SKIP_SHA256=1` switches the check off, and
it is never on by default.

**The one-line install and the easy installer** download the fork's release zip (Windows) or its source (Linux). The Windows
scripts check the zip against the release's `SHA256SUMS.txt`, and the easy installer's update runs a newer `easy-install.ps1`
only when it is listed there. `SHA256SUMS.txt` comes from the same release, so the install trusts HTTPS and the
`Asofwar/Strata-Turbo` release itself. The fork publishes no signed feed. What that means, and how to read the script first,
is in [SECURITY.md](../SECURITY.md#how-far-to-trust-curl--sh-and-irm--iex).

**Code signing.** The Windows scripts and engine are not code-signed, so Windows may warn ("Windows protected your PC" or
Smart App Control).

**What the checks do not cover.** They catch a damaged or swapped download. They cannot protect you if someone who can
publish a release publishes something harmful.

## Open source and reporting a problem

Strata is MIT-licensed and the whole code of this fork is at [github.com/Asofwar/Strata-Turbo](https://github.com/Asofwar/Strata-Turbo)
(it is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata)). Read it, build it and compare. Strata has not had an outside security audit yet.

To report a security problem, use GitHub's private reporting (the repository's **Security** tab), as described in
[SECURITY.md](../SECURITY.md). Ordinary questions and ideas can go to an
[issue](https://github.com/Asofwar/Strata-Turbo/issues).

## Where to check this in the code

| Topic | Files |
| --- | --- |
| Model downloads and pins | `setup.py`, `tools/mtp_fetch.py`, `tools/image/qimage.py` |
| Engine download and its check | `setup.py` (`PREBUILT_URL`, `get_prebuilt`) |
| One-line installers and the easy installer | `packaging/fork/install.sh`, `install.ps1`, `easy-install.ps1` |
| Downloads refused while running | `strata_control/acquisition.py` |
| The server's network exposure | `serve/server.py` (`--host`, `--api-key`), [SECURITY.md](../SECURITY.md) |
