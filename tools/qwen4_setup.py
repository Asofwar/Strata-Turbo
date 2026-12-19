"""Qwen4-35B-A3B GSQ-RCO. The q4_lite CUDA build lives alongside the fork's engine."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
from pathlib import Path

from strata_control.components import Artifact, ComponentError, safe_extract

ARCH = "qwen4exp_q4_lite"
CONTEXT = 1_048_576
KV_BYTES = {"int8": 10_560, "k8v4": 8_160, "q4_0": 5_760}
PACK_GB = {"IQ2_S": 15.5, "IQ3_XXS": 17.5}
ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
SC117 = "SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF"
REVISIONS = {ISTA: "57c1c9fe6aeb68330d48cbe970f17e514896ba88", SC117: "a2172b7ef252d1e0a0b533fe8dfb5d57c03cbc6f"}
FOLDER = "qwen4-35b-a3b"
PLE = "Qwen4-35B-A3B-ngram-Q8_0.gguf"
FILE = "Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf"
ABL_FILE = FILE.replace("-00001", "-abliterated-00001")
PINS = {
    ISTA: {
        PLE: (21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
        FILE.format(q="IQ2_S"): (13_386_391_840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
        FILE.format(q="IQ3_XXS"): (15_537_914_144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    },
    SC117: {
        ABL_FILE.format(q="IQ2_S"): (13_386_391_840, "e3a5937bda38d3fed42c6897b32abb40c56faf837e9403c5be98881319bd0c38"),
        ABL_FILE.format(q="IQ3_XXS"): (15_537_914_144, "8c10000e08a4c97def0fdddf0aeda3bb9c801c832eb256d56aee03c0b5e4b4f3"),
    },
}


def families(hf):
    result = {}
    for key, repo, file, tag in (("qwen4-abl", SC117, ABL_FILE, "qwen4abl-"), ("qwen4", ISTA, FILE, "qwen4-")):
        title = "Qwen4-35B-A3B" + ("-abliterated" if repo == SC117 else "")
        result[key] = {
            "arch": ARCH, "title": title, "name": title.lower(), "tag": tag, "by": repo.split("/")[0],
            "about": "GSQ-RCO, Cyrillic MTP drafts and int8 KV, text only", "vision": False, "mmproj": None,
            "license": "Apache-2.0 https://huggingface.co/" + repo, "kv_bytes_per_token": KV_BYTES["int8"],
            "hf": hf(repo), "file": file, "sha256": PINS[repo], "engine": (0, 1, 79),
            "folder": FOLDER, "shared_files": {PLE: PINS[ISTA][PLE][0]},
            "models": {"IQ2_S": {"about": "smaller expert cache footprint", "ram_gb": 22},
                       "IQ3_XXS": {"about": "higher precision", "ram_gb": 24}},
        }
    return result


# The CUDA packages in Strata v0.2.31's release manifest. Use the GGUF program 'strata',
# not the separate .strata tier host. Only the selected model uses this installation.
RELEASE = "https://github.com/Niko1221/Strata/releases/download/"
ENGINES = {
    ("windows", 13): (756392366, "b0c3e95ac45bc3dd25aa7139e426fb53cc9fbbe9b3ca7d05f73c95d927d90425"),
    ("windows", 12): (1292520881, "54c7c99d548f90021e8a748838bc98f1cebdd483348ece4e32679f1a0b9915d5"),
    ("linux", 13): (779599156, "86058b4f6d539ec4996482e623a42451b4be27dc43c04ed0eeecd0d0033b90a6"),
    ("linux", 12): (1319751105, "20ccd6096ab17da3182ec3f11cdf57eeecf38ecaada5b8a672a61bd06f6da1ed"),
}
# Only these platform-independent Python sources are needed from the release, on both OSes.
TOOLS = ("_paths", "exit_with_parent", "gguf_reader", "iq_pack", "mtp_pack", "qwen4_mtp_rt",
         "qwen4_split_gguf", "strata_gguf", "strata_gguf_core", "strata_quant_tables",
         "strata_quants", "strata_tokenizer")
TOOLS_PIN = (96744110, "e160ee6ae39d7129d6b1133fb38b2d298b609969a62ba7cd41ef3f4b9dfe4cf9")


def cuda13_supported(gpu):
    arch = int(gpu["arch"])
    return arch == 75 or 86 <= arch < 90 or arch >= 120


def vram_reserve(vram_gb, windows):
    """Match the q4_lite engine's WDDM memory floor on Windows display cards."""
    if windows:
        for minimum, reserve in ((15.0, 1280), (9.5, 960), (5.5, 640)):
            if vram_gb >= minimum:
                return reserve
    return 512


def remaining_bytes(path: Path, size: int) -> int:
    if path.is_file() and path.stat().st_size == size:
        return 0
    part = path.with_name(path.name + ".part")
    if not part.is_file():
        return size
    stat = part.stat()
    # The parallel downloader may create a sparse file with its final length on day one.
    written = stat.st_blocks * 512 if hasattr(stat, "st_blocks") else stat.st_size
    return max(0, size - written)


def package_ready(dest, sha, required, tools):
    """Detect an incomplete runtime before launching it or fetching any model data."""
    try:
        if (dest / ".verified").read_text(encoding="ascii") != sha:
            return False
        if not all((dest / name).is_file() and (dest / name).stat().st_size for name in required):
            return False
        if tools:
            return True
        manifest = json.loads((dest / "engine-component.json").read_text(encoding="utf-8"))
        return all((dest / f["path"]).stat().st_size == f["bytes"] for f in manifest["files"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def install_package(root, release, name, pin, download, drop_archive, *, tools=False):
    size, sha = pin
    dest = root / name.removesuffix(".tar.gz")
    marker = dest / ".verified"
    required = ([f"tools/{tool}.py" for tool in TOOLS] if tools else
                ["engine-component.json", "strata.exe" if os.name == "nt" else "strata"])
    if package_ready(dest, sha, required, tools):
        return dest
    archive = root / name
    download(RELEASE + release + "/" + name, archive)
    try:
        Artifact(name, None, sha, size).verify_file(archive)
        marker.unlink(missing_ok=True)
        if tools:
            (dest / "tools").mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive, "r:gz") as tar:
                for path in required:
                    with tar.extractfile(path) as src, (dest / path).open("wb") as out:
                        shutil.copyfileobj(src, out)
        else:
            safe_extract(archive, dest)
        marker.write_text(sha, encoding="ascii")
    finally:
        drop_archive(archive)
    return dest


def runtime(root: Path, toolkit: int, download, drop_archive):
    system = "windows" if os.name == "nt" else "linux"
    name = f"strata-q4-lite-0.1.79-{system}-x86_64-cuda-cuda{toolkit}.tar.gz"
    eng = install_package(root, "v0.2.30", name, ENGINES[system, toolkit], download, drop_archive)
    manifest = json.loads((eng / "engine-component.json").read_text(encoding="utf-8"))
    if manifest.get("shape") != "q4_lite" or manifest.get("variant") != f"cuda{toolkit}":
        (eng / ".verified").unlink(missing_ok=True)
        raise ComponentError("expected the q4_lite CUDA engine")
    exe = eng / ("strata.exe" if os.name == "nt" else "strata")
    env = dict(os.environ)
    var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env[var] = os.pathsep.join([str(eng), env.get(var, "")])
    probe = subprocess.run([str(exe), "--geometry"], env=env, capture_output=True, timeout=60)
    if probe.returncode or probe.stdout.strip() != b"q4_lite":
        (eng / ".verified").unlink(missing_ok=True)
        raise ComponentError(f"{exe} did not report q4_lite: {probe.stderr.decode('utf-8', 'replace')[:500]}")
    tools = install_package(root, "v0.2.31", "strata-control-0.1.80-linux-x86_64.tar.gz",
                            TOOLS_PIN, download, drop_archive, tools=True)
    return eng, tools / "tools"


TRUNK = ("trunk40.gguf",)
DENSE = ("index.txt", "native_experts.txt", "dense.bin")
TOKENIZER = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
             "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja")
MTP = ("mtp-rt/dense.bin", "mtp-rt/dense.txt", "mtp-rt/experts.bin", "mtp-rt/experts.txt")
PROFILE = ("profile.bin",)


def pack_space_gb(pack, model):
    """Only count the remaining output when resuming a conversion."""
    if all((pack / name).is_file() for name in (*TRUNK, *DENSE, *MTP, "qwen4.json")):
        return 0
    existing = sum((pack / name).stat().st_size for name in (*TRUNK, *DENSE, *MTP) if (pack / name).is_file())
    return max(0, PACK_GB[model] - existing / 1e9)


def write_profile(pack):
    # STRP v1: give every layer a slot before allocating a second one. The engine adapts the ranking while running.
    with (pack / "profile.bin").open("wb") as f:
        f.write(struct.pack("<4s5I", b"STRP", 1, 40, 256, 10240, 10240))
        for expert in range(256):
            for layer in range(40):
                f.write(struct.pack("<HH", layer, expert))
        for layer in range(40):
            f.write(struct.pack("<256i", *(expert * 40 + layer for expert in range(256))))


def prepare(tools: Path, gguf: Path, pack: Path, digest: str, run):
    """Checkpoint each conversion so a damaged tokenizer never costs a 13 GB rewrite."""
    pack.mkdir(parents=True, exist_ok=True)
    trunk, rt = pack / TRUNK[0], pack / "mtp-rt"
    stamp = pack / "qwen4.json"
    sizes = {}
    try:
        saved = json.loads(stamp.read_text(encoding="utf-8"))
        if saved["source"] == digest and saved["tools"] == TOOLS_PIN[1] and isinstance(saved["sizes"], dict):
            sizes = saved["sizes"]
    except (OSError, ValueError, KeyError, TypeError):
        pass

    def ready(files):
        return all((pack / f).is_file() and (pack / f).stat().st_size == sizes.get(f) for f in files)

    def record(files):
        for name in files:
            size = (pack / name).stat().st_size
            if not size:
                raise ComponentError(f"empty Qwen4 pack file: {name}")
            sizes[name] = size
        tmp = stamp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"source": digest, "tools": TOOLS_PIN[1], "sizes": sizes}), encoding="utf-8")
        tmp.replace(stamp)

    def convert(script, src, out, *flags):
        run([sys.executable, str(tools / script), "--gguf", str(src), "--out", str(out), *flags],
            env=dict(os.environ, PYTHONUTF8="1"))

    if not ready(TRUNK):
        convert("qwen4_split_gguf.py", gguf, trunk)
        record(TRUNK)
    if not ready(TOKENIZER):
        convert("strata_tokenizer.py", trunk, pack)
        record(TOKENIZER)
    if not ready(DENSE):
        convert("iq_pack.py", trunk, pack, "--compat-bf16")
        record(DENSE)
    if not ready(MTP):
        convert("qwen4_mtp_rt.py", gguf, rt, "--experts", "native")
        record(MTP)
    if not ready(PROFILE):
        write_profile(pack)
        record(PROFILE)


def engine_args(pack: Path, ple: Path, ctx: int, kv: str, reserve: int, stream=False, parallel=None):
    trunk = str(pack / "trunk40.gguf")
    # Growth needs a solo slot and all K/V on the GPU. Streaming uses a fixed window instead.
    cache = [] if parallel and parallel > 1 else ["--kv-grow"]
    if stream:
        cache = ["--kv-resident", "32768"]
    return ["--pack", str(pack), "--native", trunk, "--native-dense-gguf", trunk, "--ple-gguf", str(ple),
            "--expert-profile", str(pack / "profile.bin"), "--expert-cache", "auto", "--prefill", "4096",
            "--mtp", str(pack / "mtp-rt"), "--spec", "3", "--spec-min-p", "0.5",
            "--kv", kv, *cache, "--max-context", str(ctx),
            "--vram-reserve-mib", str(reserve)]
