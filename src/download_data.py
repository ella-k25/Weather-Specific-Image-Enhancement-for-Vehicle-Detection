"""Download RTTS and ExDark into data/.

    pip install gdown
    python src/download_data.py

Safe to rerun, skips anything already done.
"""

import argparse
import http.client
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

try:
    import gdown
except ImportError:
    sys.exit("gdown is missing, run: pip install gdown")

RTTS_URL = ("https://utexas.box.com/shared/static/"
            "2yekra41udg9rgyzi3ysi513cps621qz.zip")
EXDARK_IMAGES_ID = "1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx"
EXDARK_LABELS_ID = "1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i"
EXDARK_LIST_URL = ("https://raw.githubusercontent.com/cs-chan/"
                   "Exclusively-Dark-Image-Dataset/master/Groundtruth/"
                   "imageclasslist.txt")

# expected zip sizes in bytes
SIZES = {
    "RTTS.zip": 1067893236,
    "ExDark.zip": 1492131597,
    "ExDark_Annno.zip": 5080194,
}

TRIES = 5


def is_complete(path):
    return path.exists() and path.stat().st_size == SIZES[path.name]


def download_url(url, dest):
    # resumes from a .part file if one is left over
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, TRIES + 1):
        start = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    start = 0  # server ignored the range, start over
                with open(part, "ab" if start else "wb") as f:
                    shutil.copyfileobj(resp, f, length=1 << 20)
        except (OSError, http.client.HTTPException) as e:
            print(f"  interrupted ({e}), retry {attempt}/{TRIES}")
            time.sleep(5)
            continue
        part.rename(dest)
        return
    sys.exit(f"could not download {url}, try again later")


def download_drive(file_id, dest):
    for attempt in range(1, TRIES + 1):
        try:
            gdown.download(id=file_id, output=str(dest), resume=True)
        except Exception as e:  # gdown raises on partial downloads
            print(f"  interrupted ({e}), retry {attempt}/{TRIES}")
            time.sleep(5)
            continue
        if is_complete(dest):
            return
    sys.exit(f"could not download {dest.name}, try again later")


def fetch(name, downloads, getter):
    dest = downloads / name
    if is_complete(dest):
        print(f"{name}: already downloaded")
        return dest
    print(f"{name}: downloading")
    getter(dest)
    if not is_complete(dest):
        sys.exit(f"{name} is the wrong size, delete it and rerun")
    return dest


def unzip(zip_path, into, inner, final):
    # extract, then rename the zip's top folder to its final name
    if final.exists():
        print(f"{final}: already there")
        return
    print(f"{zip_path.name}: extracting")
    into.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if not m.startswith("__MACOSX")]
        for m in members:
            # don't trust paths inside the zip
            if m.startswith("/") or ".." in Path(m).parts:
                sys.exit(f"bad path in {zip_path.name}: {m}")
        z.extractall(into, members)
    if inner != final:
        (into / inner.name).rename(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", default="data", type=Path)
    args = parser.parse_args()

    data = args.data_root
    downloads = data / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)

    # fog
    rtts = fetch("RTTS.zip", downloads, lambda d: download_url(RTTS_URL, d))
    unzip(rtts, data, data / "RTTS", data / "RTTS")

    # low light
    exdark = data / "ExDark"
    images = fetch("ExDark.zip", downloads,
                   lambda d: download_drive(EXDARK_IMAGES_ID, d))
    labels = fetch("ExDark_Annno.zip", downloads,
                   lambda d: download_drive(EXDARK_LABELS_ID, d))
    unzip(images, exdark, exdark / "ExDark", exdark / "images")
    unzip(labels, exdark, exdark / "ExDark_Annno", exdark / "annotations")

    class_list = exdark / "imageclasslist.txt"
    if not class_list.exists():
        print("imageclasslist.txt: downloading")
        download_url(EXDARK_LIST_URL, class_list)

    print("\ndone, next run: python src/convert_to_yolo.py")
    print(f"you can delete {downloads}/ to free about 2.5 GB")


if __name__ == "__main__":
    main()
