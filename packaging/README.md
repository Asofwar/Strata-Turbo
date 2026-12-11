# Strata Turbo packaging

What the fork builds and publishes, and the scripts that do it. Releases are built by hand on the owner's Windows PC
(RTX 5080): there is no desktop app, no Docker image and no signed update feed.

## What a release holds

| Asset | Made by | What it is |
| --- | --- | --- |
| `strata-windows-x64.zip` | the engine build (CUDA 13, `-DSTRATA_PORTABLE=ON`, archs `75-real;86-real;89-real;120`) | the ready engine that `setup.py` downloads and checks against its SHA-256 |
| `Strata-Turbo-<version>-windows-cuda13.zip` | the checkout plus that engine | the fork's code and engine in one zip: unzip and run `START-HERE.bat` |
| `install.ps1`, `install.sh` | `packaging/fork/` | the one-line installers: they fetch the release and run `START-HERE.bat` / `./setup.sh` |
| `easy-install.ps1`, `Strata-Turbo-Install.cmd` | `packaging/fork/` | the easy installer with no questions; an install made with it updates itself from the icon (docs/EASY_INSTALL.md) |
| `SHA256SUMS.txt` | the release | hashes of every asset; the auto-update runs a newer `easy-install.ps1` only when it is listed here |

## Scripts

- `package_engine.py`: makes an engine component (a folder with `engine-component.json`) from a build folder, and
  `--verify` checks one. The format: [ENGINE-COMPONENT.md](ENGINE-COMPONENT.md).
- `collect_libs.py`: gathers the Linux libraries an engine loads (an `ldd` closure) into the folder `package_engine.py` packs.
- `binary_deps.py`: lists the DLLs and shared libraries a binary imports (used by the checks above).
- `monitor_bundle.py`: builds the self-contained `strata-monitor.pyz` for the Terminal monitor (docs/TERMINAL.md).
