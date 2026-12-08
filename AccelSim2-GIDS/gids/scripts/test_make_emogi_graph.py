"""EMOGI layout, CSR validity, CPU reference correctness and SSD-image spec checks."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import make_emogi_graph as emogi


def bam_read_col(data: bytes):
    """Replay bfs/main.cu: read count, typeT, vertex_count--, then (vertex_count+1) u64 offsets."""
    vertex_count, type_t = struct.unpack_from("<QQ", data, 0)
    vertex_count -= 1
    offsets = struct.unpack_from(f"<{vertex_count + 1}Q", data, 16)
    return vertex_count, type_t, list(offsets)


def bam_read_dst(data: bytes):
    edge_count, type_t = struct.unpack_from("<QQ", data, 0)
    return edge_count, type_t, list(struct.unpack_from(f"<{edge_count}Q", data, 16))


class GeneratorTests(unittest.TestCase):
    def test_matches_cpp_topology_hashes(self):
        # Values produced by the make_graph in gids_bam_api_workloads.cu (same seed handling).
        expected = {(256, 4, 1): (1962, "51234d3ca545956c"), (35, 3, 7): (180, "fcc2e992caa522a0"),
                    (2, 1, 5): (0, "4a779e8a636989e7"), (513, 4, 12345): (4042, "c24902ce2ce7034c")}
        for (vertices, degree, seed), (edges, digest) in expected.items():
            rows, columns, topology_hash = emogi.make_graph(vertices, degree, seed)
            self.assertEqual((len(rows) - 1, len(columns), f"{topology_hash:016x}"), (vertices, edges, digest))

    def test_csr_is_valid_symmetric_sorted_deduplicated_two_components(self):
        rows, columns, _ = emogi.make_graph(64, 3, 9)
        self.assertEqual(rows[0], 0)
        self.assertEqual(rows[-1], len(columns))
        self.assertEqual(rows, sorted(rows))
        for vertex in range(64):
            neighbors = columns[rows[vertex]:rows[vertex + 1]]
            self.assertEqual(neighbors, sorted(set(neighbors)), vertex)
            self.assertNotIn(vertex, neighbors)
            for neighbor in neighbors:
                self.assertIn(vertex, columns[rows[neighbor]:rows[neighbor + 1]])
                self.assertEqual(neighbor < 32, vertex < 32, "edges never cross the half split")
        self.assertEqual(sorted(set(emogi.cc_labels(rows, columns))), [0, 32])

    def test_deterministic_and_seed_sensitive(self):
        self.assertEqual(emogi.make_graph(100, 4, 3), emogi.make_graph(100, 4, 3))
        self.assertNotEqual(emogi.make_graph(100, 4, 3)[2], emogi.make_graph(100, 4, 4)[2])
        self.assertEqual(emogi.make_graph(100, 4, 0)[2], emogi.make_graph(100, 4, emogi.DEFAULT_SEED_STATE)[2])
        for bad in ((1, 1, 1), (8, 0, 1)):
            with self.assertRaises(ValueError):
                emogi.make_graph(*bad)

    def test_weights_symmetric_and_bounded(self):
        rows, columns, _ = emogi.make_graph(40, 3, 2)
        weights = emogi.make_weights(rows, columns, 2, 17)
        self.assertEqual(len(weights), len(columns))
        self.assertTrue(all(1 <= weight <= 17 for weight in weights))
        for vertex in range(40):
            for edge in range(rows[vertex], rows[vertex + 1]):
                neighbor = columns[edge]
                back = rows[neighbor] + columns[rows[neighbor]:rows[neighbor + 1]].index(vertex)
                self.assertEqual(weights[edge], weights[back])
        self.assertNotEqual(weights, emogi.make_weights(rows, columns, 3, 17))


class LayoutTests(unittest.TestCase):
    def test_header_bytes_and_bam_loader_replay(self):
        rows, columns = [0, 2, 3, 3], [1, 2, 0]
        col = emogi.encode_col(rows)
        dst = emogi.encode_dst(columns)
        val = emogi.encode_val([5, 6, 7], "u32")
        self.assertEqual(col[:16], (4).to_bytes(8, "little") + (8).to_bytes(8, "little"))
        self.assertEqual(dst[:16], (3).to_bytes(8, "little") + (8).to_bytes(8, "little"))
        self.assertEqual(val[:16], (3).to_bytes(8, "little") + (4).to_bytes(8, "little"))
        self.assertEqual((len(col), len(dst), len(val)), (16 + 4 * 8, 16 + 3 * 8, 16 + 3 * 4))
        vertex_count, type_t, offsets = bam_read_col(col)
        self.assertEqual((vertex_count, type_t, offsets), (3, 8, rows))
        self.assertEqual(bam_read_dst(dst), (3, 8, columns))
        self.assertEqual(struct.unpack_from("<3I", val, 16), (5, 6, 7))
        self.assertEqual(struct.unpack_from("<3f", emogi.encode_val([5, 6, 7], "f32"), 16), (5.0, 6.0, 7.0))
        self.assertEqual(emogi.decode_header(dst), (3, 8))

    def test_optional_padding_follows_bam_rounding(self):
        self.assertEqual(emogi.bam_padded_size(24), 4096)
        self.assertEqual(emogi.bam_padded_size(4096), 8192)
        self.assertEqual(emogi.bam_padded_size(4097), 8192)
        padded = emogi.encode_dst([1, 2, 3], pad=True)
        self.assertEqual(len(padded), 16 + 4096)
        self.assertEqual(padded[16 + 24:], bytes(4096 - 24))
        self.assertEqual(bam_read_dst(padded)[2], [1, 2, 3])

    def test_weight_range_checks(self):
        with self.assertRaises(ValueError):
            emogi.encode_val([1 << 32], "u32")
        with self.assertRaises(ValueError):
            emogi.encode_val([1 << 24], "f32")


class ReferenceTests(unittest.TestCase):
    # Two components: {0,1,2,3} as a path 0-1-2-3 plus chord 0-2, and {4,5}.
    ROWS = [0, 2, 4, 7, 8, 9, 10]
    COLUMNS = [1, 2, 0, 2, 0, 1, 3, 2, 5, 4]
    WEIGHTS = [1, 5, 1, 1, 5, 1, 2, 2, 7, 7]

    def test_bfs_cc_sssp_on_tiny_graph(self):
        self.assertEqual(emogi.bfs_distances(self.ROWS, self.COLUMNS, 0), [0, 1, 1, 2, None, None])
        self.assertEqual(emogi.bfs_distances(self.ROWS, self.COLUMNS, 3), [2, 2, 1, 0, None, None])
        self.assertEqual(emogi.cc_labels(self.ROWS, self.COLUMNS), [0, 0, 0, 0, 4, 4])
        self.assertEqual(emogi.sssp_distances(self.ROWS, self.COLUMNS, self.WEIGHTS, 0), [0, 1, 2, 4, None, None])
        self.assertEqual(emogi.sssp_distances(self.ROWS, self.COLUMNS, self.WEIGHTS, 5), [None] * 4 + [7, 0])

    def test_reference_document_encodes_sentinels(self):
        result = emogi.reference(self.ROWS, self.COLUMNS, self.WEIGHTS, 0, 0xABC, {"seed": 1}, {})
        self.assertEqual(result["bfs"]["distances"], [0, 1, 1, 2, 0xFFFFFFFF, 0xFFFFFFFF])
        self.assertEqual((result["bfs"]["reachable"], result["bfs"]["levels"]), (4, 2))
        self.assertEqual(result["cc"]["component_count"], 2)
        self.assertEqual(result["sssp"]["distances"], [0, 1, 2, 4, 0xFFFFFFFF, 0xFFFFFFFF])
        self.assertEqual(result["topology_hash"], "0000000000000abc")
        self.assertEqual((result["vertex_count"], result["edge_count"]), (6, 10))
        with self.assertRaises(ValueError):
            emogi.reference(self.ROWS, self.COLUMNS, self.WEIGHTS, 6, 0, {}, {})


class SsdImageSpecTests(unittest.TestCase):
    def test_spec_string(self):
        self.assertEqual(emogi.ssd_image_spec(Path("/data/g"), 0), "0=/data/g.bel.dst:16")
        self.assertEqual(emogi.ssd_image_spec(Path("/data/g"), 4096, 1 << 20),
                         "4096=/data/g.bel.dst:16;1048576=/data/g.bel.val:16")
        self.assertEqual(emogi.ssd_image_spec(Path("/data/g"), 8192, 16384, page_size=8192, dst_payload_bytes=100),
                         "8192=/data/g.bel.dst:16;16384=/data/g.bel.val:16")

    def test_alignment_and_overlap_checks(self):
        for kwargs in ({"dst_offset": 100}, {"dst_offset": 0, "val_offset": 100}, {"dst_offset": 0, "val_offset": 0},
                       {"dst_offset": 0, "val_offset": 4096, "dst_payload_bytes": 4096},
                       {"dst_offset": 4096, "val_offset": 0, "page_size": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    emogi.ssd_image_spec(Path("/data/g"), **kwargs)
        self.assertTrue(emogi.ssd_image_spec(Path("/data/g"), 0, 8192, dst_payload_bytes=4096))


class EndToEndTests(unittest.TestCase):
    def test_write_graph_files_and_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            stem = Path(directory) / "sub" / "ring"
            result = emogi.write_graph(stem, 64, 3, 9, "u32", 0, 255, False)
            col = (stem.parent / "ring.bel.col").read_bytes()
            dst = (stem.parent / "ring.bel.dst").read_bytes()
            val = (stem.parent / "ring.bel.val").read_bytes()
            vertex_count, _, offsets = bam_read_col(col)
            edge_count, _, columns = bam_read_dst(dst)
            self.assertEqual((vertex_count, edge_count), (64, result["edge_count"]))
            self.assertEqual(offsets[-1], edge_count)
            self.assertEqual(len(val), 16 + 4 * edge_count)
            self.assertEqual(len(dst), 16 + 8 * edge_count, "unpadded by default")
            reference = json.loads((stem.parent / "ring.ref.json").read_text())
            self.assertEqual(reference["bfs"]["distances"],
                             [0xFFFFFFFF if d is None else d for d in emogi.bfs_distances(offsets, columns, 0)])
            self.assertEqual(reference["cc"]["labels"], emogi.cc_labels(offsets, columns))
            self.assertEqual(reference["cc"]["component_count"], 2)
            self.assertEqual(reference["files"]["dst"]["payload_bytes"], 8 * edge_count)
            self.assertEqual(reference["generator"]["bam_input_argument"], str(stem.resolve()) + ".bel")
            self.assertEqual(reference["topology_hash"], f"{emogi.make_graph(64, 3, 9)[2]:016x}")
            padded = emogi.write_graph(Path(directory) / "padded", 64, 3, 9, "f32", 0, 255, True)
            self.assertEqual(padded["files"]["dst"]["bytes"], 16 + emogi.bam_padded_size(8 * edge_count))
            self.assertEqual(padded["topology_hash"], result["topology_hash"])

    def test_cli_generation_and_spec(self):
        with tempfile.TemporaryDirectory() as directory:
            stem = Path(directory) / "g"
            run = subprocess.run([sys.executable, str(Path(emogi.__file__).resolve()), "--out", str(stem),
                                  "--vertices", "600", "--degree", "4", "--seed", "3"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            summary = json.loads(run.stdout)
            self.assertEqual(summary["vertex_count"], 600)
            self.assertGreater(summary["files"]["dst"]["payload_bytes"], 4096, "payload spans several pages")
            self.assertTrue((stem.parent / "g.bel.col").exists() and (stem.parent / "g.ref.json").exists())
            spec = subprocess.run([sys.executable, str(Path(emogi.__file__).resolve()), "--out", str(stem),
                                   "--print-ssd-image-spec", "--dst-offset", "4096", "--val-offset", "1048576"],
                                  capture_output=True, text=True)
            self.assertEqual(spec.returncode, 0, spec.stderr)
            self.assertEqual(spec.stdout.strip(),
                             f"4096={stem.resolve()}.bel.dst:16;1048576={stem.resolve()}.bel.val:16")
            overlap = subprocess.run([sys.executable, str(Path(emogi.__file__).resolve()), "--out", str(stem),
                                      "--print-ssd-image-spec", "--dst-offset", "0", "--val-offset", "4096"],
                                     capture_output=True, text=True)
            self.assertEqual(overlap.returncode, 2, "val inside the padded dst payload must be refused")
            bad = subprocess.run([sys.executable, str(Path(emogi.__file__).resolve()), "--out", str(stem),
                                  "--vertices", "1"], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
