"""Download and verify sources. Never overwrite mismatched local files."""

import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def main():
    data = Path("data")
    data.mkdir(exist_ok=True)
    tasks = json.loads(Path(__file__).with_name("results.json").read_text())["tasks"]
    for row in tasks:
        path = data / (row["dataset"] + ".csv")
        url = (
            "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/"
            + row["source"]
            + ".csv"
        )
        with NamedTemporaryFile(dir=data) as tmp:
            if path.exists():
                candidate = path
            else:
                with urlopen(url, timeout=90) as response:
                    copyfileobj(response, tmp)
                tmp.flush()
                candidate = Path(tmp.name)
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["input_sha256"]:
                    raise ValueError(
                        f"{path} differs from the published input. Use the recorded source version."
                    )
            if not path.exists():
                with path.open("xb") as out, candidate.open("rb") as source:
                    copyfileobj(source, out)
        print("Verified", path)


if __name__ == "__main__":
    main()
