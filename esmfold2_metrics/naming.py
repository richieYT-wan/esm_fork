"""Design names and sequence hashes. Copied from OpenDDE so that folder names match.

Source: `opendde/utils/parsing_utils.py` and `scripts/make_json_from_csv.py`.
"""

import hashlib


def generate_fablab_hash(sequence: str, length: int = 12) -> str:
    """12-character base-36 (0-9, A-Z) code of the MD5 of a sequence.

    The code is left-padded with zeros and cut to `length` characters.
    """
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    base = len(alphabet)
    hash_int = int.from_bytes(hashlib.md5(sequence.encode()).digest(), byteorder="big")
    encoded = []
    while hash_int > 0:
        hash_int, remainder = divmod(hash_int, base)
        encoded.append(alphabet[remainder])
    return "".join(reversed(encoded)).rjust(length, "0")[:length]


def generate_evalengine_hash(sequence: str, length: int = 8) -> str:
    """First `length` hex characters of the MD5 of a sequence."""
    return hashlib.md5(sequence.encode()).hexdigest()[:length]


def design_name(prefix: str, index: int, vh: str) -> str:
    """Design folder name `<prefix>_id_<index, 6 digits>_<fablab hash of the VHH>`.

    `index` counts rows after the subset filter and the row slice, so each row
    range starts at 0. This is what OpenDDE does.
    """
    return f"{prefix}_id_{index:06d}_{generate_fablab_hash(vh)}"


def target_fingerprint(targets) -> str:
    """MD5 of the target sequence(s), joined with `|`. Same as OpenDDE's cache key."""
    payload = "|".join(targets) if isinstance(targets, (list, tuple)) else targets
    return hashlib.md5(payload.encode()).hexdigest()
