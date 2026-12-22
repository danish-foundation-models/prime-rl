"""Cache the pinned pure Python Multi-SWE harness as one file on Lustre.

Run in the operational SIF. The live taskset and the installed base layer
stay in place. Only files recorded by the third-party distribution go into
the archive. A new base layer has its own cache key.
"""

import base64
import hashlib
import importlib.util
import os
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from importlib._bootstrap_external import _code_to_hash_pyc
from importlib.metadata import PackagePath, distribution
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def read_source(file: PackagePath) -> tuple[str, bytes]:
    if file.suffix != ".py" or ".." in file.parts or file.hash is None or file.hash.mode != "sha256":
        raise ValueError(f"Unexpected Multi-SWE package entry {file}")
    source = file.read_binary()
    digest = base64.urlsafe_b64encode(hashlib.sha256(source).digest()).decode().rstrip("=")
    if digest != file.hash.value or len(source) != file.size:
        raise ValueError(f"Multi-SWE source does not match installed RECORD for {file}")
    return str(file), source


def main() -> None:
    package = distribution("multi-swe-bench")
    base = Path(package.locate_file(""))
    if base.parent.name != "base" or not (base / ".ready").is_file() or package.version != "1.1.2":
        raise ValueError(f"Expected the LUMI base layer with multi-swe-bench 1.1.2, got {base} ({package.version})")
    target = base.parents[1] / "imports" / f"{base.name}-multi-swe-bench.zip"
    if not target.is_file():
        sources = [f for f in package.files or [] if f.parts[0] == "multi_swe_bench" and f.suffix != ".pyc"]
        if not sources:
            raise RuntimeError(f"No recorded Multi-SWE sources in {base}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
            with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=2) as archive, ThreadPoolExecutor(4) as pool:
                # Generate bytecode with the SIF's CPython. Include sources
                # so zipimport can fall back if the interpreter changes.
                for name, source in pool.map(read_source, sources):
                    code = compile(source, name, "exec", dont_inherit=True)
                    archive.writestr(name, source)
                    bytecode = _code_to_hash_pyc(code, importlib.util.source_hash(source), checked=False)
                    archive.writestr(name + "c", bytecode)
            tmp.flush()
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                pass  # Another builder published its complete archive first.
    print(target)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        main()
