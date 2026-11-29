"""Apply one isolated module variant and launch the actual SGLang server."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    import sglang
    root = Path(__file__).resolve().parent
    source = root / "source"
    source.mkdir(exist_ok=True)
    target = Path(sglang.__file__).parent / "srt/layers/attention/linear/gdn_backend.py"
    expected = (root / "gdn_original.py").read_bytes()
    backup = source / "image-gdn-original.py"
    if not backup.exists():
        actual = target.read_bytes()
        if actual != expected:
            raise RuntimeError(f"Image GDN source mismatch: {hashlib.sha256(actual).hexdigest()} != {hashlib.sha256(expected).hexdigest()}")
        backup.write_bytes(actual)
    variant = os.environ["CONV_E2E_VARIANT"]
    selected = root / ("gdn_original.py" if variant == "baseline" else "gdn_vectorized.py")
    instrumentation = (root / "instrumentation.py").read_text()
    target.write_text(selected.read_text() + "\n\n" + instrumentation)
    for pyc in (target.parent / "__pycache__").glob("gdn_backend.*.pyc"):
        pyc.unlink()
    (source / f"module-{os.environ['CONV_E2E_TAG']}.json").write_text(json.dumps({"target": str(target), "variant": variant, "variant_sha256": hashlib.sha256(selected.read_bytes()).hexdigest(), "instrumentation_sha256": hashlib.sha256(instrumentation.encode()).hexdigest()}, indent=2))
    sys.argv = ["sglang.launch_server", *sys.argv[1:]]
    runpy.run_module("sglang.launch_server", run_name="__main__")


if __name__ == "__main__":
    main()
