"""
Dataset Download Utilities

Download primate reaching dataset from Zenodo with MD5 verification.
Based on neurobench/datasets/utils.py (BSD 3-Clause License, PyTorch Vision).
"""

import os
import sys
import hashlib
import urllib.request
from urllib.error import URLError

try:
    from torch.utils.model_zoo import tqdm
except ImportError:
    from tqdm import tqdm

# Zenodo URL for primate reaching dataset
ZENODO_URL = "https://zenodo.org/record/583331/files/"

# MD5 checksums for integrity verification
MD5_CHECKSUMS = {
    "indy_20160915_01.mat": "ef6a95c5a1a8d2126b90f5be0505e398",
    "indy_20160916_01.mat": "5587d27f46efa3c09a7f589f2addf3a9",
    "indy_20160921_01.mat": "788a0fc779bdfffa8388b1108e1d1ce5",
    "indy_20160927_04.mat": "c7f84c83f10494b34ec836ed2b3c9d58",
    "indy_20160930_02.mat": "87bd8c05d60200a5e0d86fd8e88748e2",
    "indy_20160930_05.mat": "30a8dc9229306d81288e8ae39c9e4942",
    "indy_20161005_06.mat": "5ea300952642e0fc54245144499db9bb",
    "indy_20161006_02.mat": "8e19ada5feee4cdef47a0ec66503076f",
    "indy_20161007_02.mat": "6426f0fe91a9a90f66cbb17c44e20c0d",
    "indy_20161011_03.mat": "90dc409a749b3c0da72b901d2b5d106e",
    "indy_20161013_03.mat": "8f92ff163bc409134af6ebd161dec826",
    "indy_20161014_04.mat": "d8cf4a2866f56b4c46513ff9fe5ddaf4",
    "indy_20161017_02.mat": "7a1bff8e115e7e58eae7cbc63a72ed98",
    "indy_20161024_03.mat": "cc8e198ae6330338af584d9e1204800d",
    "indy_20161025_04.mat": "13589b4c7cfad158e5a1aebd2d71f6e3",
    "indy_20161026_03.mat": "3b5f2c35eecc5175c526869d50f2eada",
    "indy_20161027_03.mat": "bae4f5b76c50e2e2aed775e6d2482fc3",
    "indy_20161206_02.mat": "ce33b61b7870e635bea5cab7601d27c3",
    "indy_20161207_02.mat": "b984a86fd30417fa8301136102caf2ad",
    "indy_20161212_02.mat": "41f420af06373b456ede45da0536a10f",
    "indy_20161220_02.mat": "ad57bf06ac505e4d70ae7100c721b8aa",
    "indy_20170123_02.mat": "a3ce046e0b67b489d19e34a31232d512",
    "indy_20170124_01.mat": "ea1721fefe443420a356b4f93f5bb731"
}

USER_AGENT = "snn-training"


def calculate_md5(fpath: str, chunk_size: int = 1024 * 1024) -> str:
    """Calculate MD5 checksum of a file."""
    if sys.version_info >= (3, 9):
        md5 = hashlib.md5(usedforsecurity=False)
    else:
        md5 = hashlib.md5()
    with open(fpath, "rb") as f:
        while chunk := f.read(chunk_size):
            md5.update(chunk)
    return md5.hexdigest()


def check_integrity(fpath: str, md5: str = None) -> bool:
    """Check if file exists and has correct MD5 checksum."""
    if not os.path.isfile(fpath):
        return False
    if md5 is None:
        return True
    return md5 == calculate_md5(fpath)


def _save_response_content(content, destination, length):
    """Save response content to file with progress bar."""
    with open(destination, "wb") as fh, tqdm(total=length) as pbar:
        for chunk in content:
            if not chunk:
                continue
            fh.write(chunk)
            pbar.update(len(chunk))


def _urlretrieve(url: str, filename: str, chunk_size: int = 1024 * 32):
    """Download URL to file."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        _save_response_content(
            iter(lambda: response.read(chunk_size), b""),
            filename,
            length=response.length,
        )


def _get_redirect_url(url: str, max_hops: int = 3) -> str:
    """Follow redirects and return final URL."""
    initial_url = url
    headers = {"Method": "HEAD", "User-Agent": USER_AGENT}

    for _ in range(max_hops + 1):
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request) as response:
            if response.url == url or response.url is None:
                return url
            url = response.url

    raise RecursionError(
        f"Request to {initial_url} exceeded {max_hops} redirects."
    )


def download_url(url: str, file_path: str, md5: str = None) -> None:
    """
    Download a file from URL with optional MD5 verification.

    Args:
        url: URL to download from
        file_path: Full path to save the file
        md5: Expected MD5 checksum (optional)
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    # Check if file already exists and is valid
    if check_integrity(file_path, md5):
        print(f"Using downloaded and verified file: {file_path}")
        return

    # Follow redirects
    url = _get_redirect_url(url)

    # Download
    try:
        print(f"Downloading {url} to {file_path}")
        _urlretrieve(url, file_path)
    except (URLError, OSError) as e:
        # Try HTTP fallback if HTTPS fails
        if url.startswith("https"):
            url = url.replace("https:", "http:")
            print(f"HTTPS failed, trying HTTP: {url}")
            _urlretrieve(url, file_path)
        else:
            raise e

    # Verify download
    if md5 and not check_integrity(file_path, md5):
        raise RuntimeError(f"Downloaded file {file_path} failed MD5 verification")


def ensure_dataset(data_dir: str, filename: str) -> str:
    """
    Ensure dataset file exists, downloading if necessary.

    Args:
        data_dir: Directory to store/find the dataset
        filename: Dataset filename (e.g., 'indy_20160622_01.mat')

    Returns:
        Full path to the dataset file
    """
    file_path = os.path.join(data_dir, filename)

    if os.path.isfile(file_path):
        # Check integrity if we have a checksum
        md5 = MD5_CHECKSUMS.get(filename)
        if md5 and not check_integrity(file_path, md5):
            print(f"File {file_path} exists but failed MD5 check, re-downloading...")
        else:
            return file_path

    # Download
    if filename not in MD5_CHECKSUMS:
        raise ValueError(
            f"Unknown dataset file: {filename}. "
            f"Available files: {list(MD5_CHECKSUMS.keys())}"
        )

    url = ZENODO_URL + filename
    md5 = MD5_CHECKSUMS[filename]
    download_url(url, file_path, md5)

    return file_path


def list_available_datasets() -> list:
    """Return list of available dataset filenames."""
    return list(MD5_CHECKSUMS.keys())


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download all primate reaching dataset sessions from Zenodo.")
    parser.add_argument("--data-dir", default="data", help="Directory to store downloaded files (default: data)")
    args = parser.parse_args()

    filenames = list_available_datasets()
    print(f"Downloading {len(filenames)} sessions to '{args.data_dir}'...")

    for filename in filenames:
        ensure_dataset(args.data_dir, filename)

    print(f"Done. All {len(filenames)} sessions available in '{args.data_dir}'.")


if __name__ == "__main__":
    main()
