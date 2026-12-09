"""Install the verified uv executable on the Linux x86-64 A10 host."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import shutil
import tempfile
from urllib.request import urlopen
import zipfile


VERSION = "0.13.13"
WHEEL = f"uv-{VERSION}-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
SHA256 = "282acd989aab172885143c209d8ecf3b5cce1d38a8756f243567853039f26dde"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path.home() / ".local/bin")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("Use Astral's platform-specific installer outside Linux x86-64.")

    with urlopen(f"https://pypi.org/pypi/uv/{VERSION}/json", timeout=30) as response:
        release = json.load(response)
    wheel = next(asset for asset in release["urls"] if asset["filename"] == WHEEL)
    if wheel["digests"]["sha256"] != SHA256 or not wheel["url"].startswith("https://files.pythonhosted.org/"):
        raise RuntimeError("The PyPI wheel metadata did not match the pinned release.")
    with urlopen(wheel["url"], timeout=90) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise RuntimeError("The downloaded uv wheel did not match its published SHA-256.")

    args.bin_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in ("uv", "uvx"):
            with archive.open(f"uv-{VERSION}.data/scripts/{name}") as source:
                with tempfile.NamedTemporaryFile(dir=args.bin_dir, delete=False) as target:
                    temporary = Path(target.name)
                    shutil.copyfileobj(source, target)
            temporary.chmod(0o755)
            temporary.replace(args.bin_dir / name)
    print(f"Installed uv {VERSION} in {args.bin_dir}")


if __name__ == "__main__":
    main()
