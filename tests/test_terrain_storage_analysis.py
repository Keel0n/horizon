"""Offline tests of the Anvil reader, independent of optional compression encoders."""
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from tools import terrain_storage_analysis as terrain


def string(value):
    encoded = value.encode("ascii")
    return struct.pack(">H", len(encoded)) + encoded


def chunk(**tags):
    # A named root compound containing status string tags, plus a payload witness.
    return (b"\x0a\x00\x00" + b"".join(b"\x08" + string(key) + string(value)
                                            for key, value in tags.items())
            + b"\x03" + string("xPos") + struct.pack(">i", 7) + b"\x00")


def region(chunks):
    header = bytearray(8192)
    data = b""
    for index, raw in enumerate(chunks):
        payload = zlib.compress(raw)
        record = struct.pack(">I", len(payload) + 1) + b"\x02" + payload
        sectors = (len(record) + 4095) // 4096
        offset = 2 + len(data) // 4096
        header[4 * index:4 * index + 4] = offset.to_bytes(3, "big") + bytes([sectors])
        data += record.ljust(sectors * 4096, b"\x00")
    return header + data


class TerrainStorageTests(unittest.TestCase):
    def test_full_status_uses_current_name_with_legacy_fallback(self):
        cases = [
            ({"status": "minecraft:full"}, True),
            ({"Status": "minecraft:full"}, True),
            ({"status": "minecraft:full", "Status": "minecraft:noise"}, True),
            ({"status": "minecraft:noise", "Status": "minecraft:full"}, False),
            ({"status": "minecraft:full", "Status": "minecraft:full"}, True),
            ({"status": "minecraft:noise"}, False),
            ({"Status": "minecraft:noise"}, False),
            ({}, False),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.0.0.mca"
            for tags, expected in cases:
                with self.subTest(tags=tags):
                    path.write_bytes(region([chunk(**tags)]))
                    found = list(terrain.chunks(path))
                    self.assertEqual(found, [dict(tags, xPos=7)] if expected else [])

    def test_mixed_region_includes_every_full_chunk_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.0.0.mca"
            path.write_bytes(region([chunk(status="minecraft:full"),
                                     chunk(status="minecraft:noise"),
                                     chunk(Status="minecraft:full")]))
            self.assertEqual(list(terrain.chunks(path)),
                             [{"status": "minecraft:full", "xPos": 7},
                              {"Status": "minecraft:full", "xPos": 7}])


if __name__ == "__main__":
    unittest.main()
