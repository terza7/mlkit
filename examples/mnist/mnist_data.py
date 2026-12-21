"""Download, verify, cache and read the MNIST handwritten digits.

Part of the MNIST example, not of the mlkit package: mlkit stays free of
network access and data files.

    X_train, y_train, X_test, y_test = load_mnist()
    X_train.shape, y_train.shape        # (60000, 784), (60000,)

MNIST: 70 000 grayscale images of 28 x 28 pixels, digits 0-9; 60 000 for
training, 10 000 for testing. The four files are gzip-compressed IDX files:

    bytes 0-1   0x00 0x00
    byte  2     data type, 0x08 = unsigned byte
    byte  3     number of dimensions d (3 for images, 1 for labels)
    then d      big-endian uint32 sizes, e.g. 60000, 28, 28
    then        the values, row by row, one byte each

Only the standard library and NumPy are used.
"""

import gzip
import hashlib
import math
import os
import urllib.request
from pathlib import Path

import numpy as np

# A public mirror of the original files (yann.lecun.com often refuses
# automated downloads). The SHA-256 hashes make the source irrelevant: a file
# that differs in a single byte is rejected.
BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

# Name of the file and its SHA-256 digest (a digest of None would accept any
# file and print its digest, to be written here).
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
}

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "data"

IMAGE_SHAPE = (28, 28)
N_CLASSES = 10

_UNSIGNED_BYTE = 0x08
_CHUNK = 1 << 20        # 1 MiB


def _parse_idx(data):
    """Read an uncompressed IDX file of unsigned bytes into an array.

    Args:
        data (bytes): The whole file.

    Returns:
        np.ndarray: New writable uint8 array with the shape stored in the
        header.

    Raises:
        ValueError: If the file is shorter than its header, the first two
            bytes are not zero, the data type is not unsigned byte, there
            are no dimensions, or the number of values does not match the
            sizes in the header (a truncated or padded file).
    """
    if len(data) < 4:
        raise ValueError(f"not an IDX file: only {len(data)} bytes, the header alone has 4")
    if data[0] != 0 or data[1] != 0:
        raise ValueError(f"not an IDX file: the first two bytes are 0x{data[0]:02x} 0x{data[1]:02x}, not zero")
    if data[2] != _UNSIGNED_BYTE:
        raise ValueError(f"unsupported IDX data type 0x{data[2]:02x}, only unsigned bytes (0x08) are read")
    n_dims = data[3]
    if n_dims == 0:
        raise ValueError("IDX file without dimensions")
    header_end = 4 + 4 * n_dims
    if len(data) < header_end:
        raise ValueError(f"IDX header needs {header_end} bytes for {n_dims} dimensions, the file has {len(data)}")
    # ">u4": big-endian unsigned 32-bit. Read as little-endian (the native
    # order on x86), 60000 would become 1625948160.
    shape = tuple(int(size) for size in np.frombuffer(data, dtype=">u4", count=n_dims, offset=4))
    n_values = len(data) - header_end
    if n_values != math.prod(shape):
        raise ValueError(f"IDX header promises {math.prod(shape)} values of shape {shape}, "
                         f"the file has {n_values} (truncated or padded)")
    # frombuffer gives a read-only view of the bytes; the copy is an ordinary
    # array that does not keep the whole file alive.
    return np.frombuffer(data, dtype=np.uint8, offset=header_end).reshape(shape).copy()


def _sha256(path):
    """Hex SHA-256 digest of a file, read in chunks (no whole file in memory).

    Args:
        path (Path): The file.

    Returns:
        str: 64 lowercase hex digits.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, path, sha256):
    """Make sure `path` holds the verified file from `url`; download it if needed.

    A cached file is used if its digest matches. A download goes to
    ``<name>.part`` first and is renamed only after the digest check, so an
    interrupted or corrupt download never stays in the cache.

    Args:
        url (str): Where to download from (any URL `urllib` opens,
            ``file://`` included).
        path (Path): Where the file is cached.
        sha256 (str or None): Expected hex digest; None accepts any file and
            prints its digest (to be pinned in `FILES`).

    Returns:
        Path: `path`.

    Raises:
        ValueError: If the cached or downloaded file has another digest. A
            corrupt cached file is not deleted (the user should know); a
            corrupt download is.
        urllib.error.URLError: If the download fails (nothing is cached).
    """
    path = Path(path)
    if path.exists():
        if sha256 is None or _sha256(path) == sha256:
            return path
        raise ValueError(f"{path} is corrupt (wrong SHA-256); delete it to download it again")

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    print(f"downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as file:
            while chunk := response.read(_CHUNK):
                file.write(chunk)
        digest = _sha256(partial)
        if sha256 is None:
            print(f"SHA-256 of {path.name}: {digest} (pin it in FILES)")
        elif digest != sha256:
            raise ValueError(f"download of {url} is corrupt: SHA-256 {digest}, expected {sha256}")
    except BaseException:
        # Also on Ctrl+C: a partial file must not be mistaken for a download.
        partial.unlink(missing_ok=True)
        raise
    # Atomic: the cached file is either complete or absent.
    os.replace(partial, path)
    return path


def _images_and_labels(images, labels, name):
    """Check that images and labels of one set fit together; return ``(X, y)``.

    Args:
        images (np.ndarray): uint8, shape (N, 28, 28).
        labels (np.ndarray): uint8, shape (N,).
        name (str): "training" or "test", for the messages.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``X`` (N, 784) uint8 in 0-255,
        ``y`` (N,) ``np.intp``.

    Raises:
        ValueError: If the shapes do not fit or a label is above 9.
    """
    if images.ndim != 3 or images.shape[1:] != IMAGE_SHAPE:
        raise ValueError(f"{name} images must have shape (N, 28, 28), got {images.shape}")
    if labels.ndim != 1:
        raise ValueError(f"{name} labels must have shape (N,), got {labels.shape}")
    if len(images) != len(labels):
        raise ValueError(f"{len(images)} {name} images but {len(labels)} labels")
    if len(labels) and labels.max() >= N_CLASSES:
        raise ValueError(f"{name} labels must be digits 0-9, got {labels.max()}")
    # Kept as uint8: 8 times smaller than float64. Batches are scaled later.
    return images.reshape(len(images), -1), labels.astype(np.intp)


def load_mnist(cache_dir=DEFAULT_CACHE_DIR, *, base_url=BASE_URL):
    """The MNIST training and test sets, downloaded on first use.

    Args:
        cache_dir (str or Path, optional): Folder of the cached .gz files.
            Default: examples/mnist/data (ignored by git).
        base_url (str, optional): Where the files are downloaded from,
            ending in "/". Default: `BASE_URL`.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ``X_train`` (60000, 784) and ``X_test`` (10000, 784), uint8 pixels
        0-255 (divide by 255 per batch, see the ``transform`` of
        `mlkit.data.DataLoader`); ``y_train`` (60000,) and ``y_test`` (10000,), integer
        labels 0-9 (``np.intp``).

    Raises:
        ValueError: If a file is corrupt, is not an IDX file, or images and
            labels do not fit together (counts, image size, labels above 9).
        OSError: If a file is not valid gzip (``gzip.BadGzipFile``) or a
            download fails (``urllib.error.URLError``).
    """
    cache_dir = Path(cache_dir)
    arrays = {}
    for key, (name, sha256) in FILES.items():
        path = _download(base_url + name, cache_dir / name, sha256)
        arrays[key] = _parse_idx(gzip.decompress(path.read_bytes()))
    X_train, y_train = _images_and_labels(arrays["train_images"], arrays["train_labels"], "training")
    X_test, y_test = _images_and_labels(arrays["test_images"], arrays["test_labels"], "test")
    return X_train, y_train, X_test, y_test
