"""Pure-Python unit tests for GLB unit-scale baking (rigifier.export._scale_glb_in_place).

Runs without Blender: `python -m unittest tests/test_export_glb.py`
"""

import json
import os
import struct
import sys
import tempfile
import types
import unittest

import numpy as np

# Allow importing rigifier.export without bpy installed (pure-Python unit test).
if "bpy" not in sys.modules:
    sys.modules["bpy"] = types.ModuleType("bpy")
    sys.modules["mathutils"] = types.ModuleType("mathutils")
    sys.modules["mathutils"].Vector = tuple
    sys.modules["mathutils"].Matrix = tuple
    sys.modules["mathutils"].Quaternion = tuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Load _scale_glb_in_place cleanly without triggering Blender-dependent sibling imports
import importlib.util

_spec = importlib.util.spec_from_file_location("rigifier_export_unit", os.path.join(REPO, "rigifier", "export.py"))
# Provide lightweight stubs for relative imports in rigifier.export
_pkg = types.ModuleType("rigifier")
_pkg.__path__ = [os.path.join(REPO, "rigifier")]
sys.modules.setdefault("rigifier", _pkg)
for _sub in ("controls", "motion", "parts", "pipeline", "skeleton", "skin"):
    _m = types.ModuleType(f"rigifier.{_sub}")
    if _sub == "skeleton":
        _m.ROLE = "rf_role"
        _m.FINGER_BONES = ()
        _m.engine_name = lambda *a, **k: ""
    elif _sub == "pipeline":
        _m.skinned_meshes = lambda rig: []
    sys.modules.setdefault(f"rigifier.{_sub}", _m)
    setattr(_pkg, _sub, _m)

from rigifier.export import _scale_glb_in_place  # noqa: E402


def _pack_glb(gltf: dict, bin_bytes: bytes) -> bytes:
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (-len(jbytes)) % 4
    jbytes += b" " * jpad
    bpad = (-len(bin_bytes)) % 4
    bin_bytes = bin_bytes + b"\x00" * bpad
    total = 12 + 8 + len(jbytes) + 8 + len(bin_bytes)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(jbytes), 0x4E4F534A)
        + jbytes
        + struct.pack("<II", len(bin_bytes), 0x004E4942)
        + bin_bytes
    )


def _unpack_glb(path: str):
    with open(path, "rb") as f:
        raw = f.read()
    magic, ver, length = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and ver == 2 and length == len(raw)
    jlen, jtype = struct.unpack_from("<II", raw, 12)
    assert jtype == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    boff = 20 + jlen
    blen, btype = struct.unpack_from("<II", raw, boff)
    assert btype == 0x004E4942
    return gltf, raw[boff + 8 : boff + 8 + blen]


class TestScaleGlbInPlace(unittest.TestCase):
    def _write_and_scale(self, gltf: dict, bin_bytes: bytes, scale: float):
        fd, path = tempfile.mkstemp(suffix=".glb")
        os.close(fd)
        try:
            with open(path, "wb") as f:
                f.write(_pack_glb(gltf, bin_bytes))
            _scale_glb_in_place(path, scale)
            return _unpack_glb(path)
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_strided_positions_sparse_morph_ibm_and_animation(self):
        # 1) Interleaved POSITION (12B) + NORMAL (12B), byteStride = 24
        pos = np.array([[10.0, 20.0, 30.0], [-40.0, 50.0, 60.0]], dtype="<f4")
        nrm = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype="<f4")
        interleaved = np.hstack([pos, nrm]).tobytes()
        off_inter = 0

        # 2) Sparse morph-target POSITION delta (1 vertex of 2)
        sp_idx = np.array([1], dtype="<u2").tobytes() + b"\x00\x00"  # 4B aligned
        off_sp_idx = len(interleaved)
        sp_val = np.array([[100.0, -200.0, 300.0]], dtype="<f4").tobytes()
        off_sp_val = off_sp_idx + len(sp_idx)

        # 3) Inverse bind matrix (column-major 4x4: translation in elements 12..14)
        ibm = np.eye(4, dtype="<f4")
        ibm[3, :3] = [10.0, 20.0, -30.0]  # column-major row 3 = translation col
        ibm_bytes = ibm.tobytes()
        off_ibm = off_sp_val + len(sp_val)

        # 4) Animation translation (scaled) and rotation (must stay untouched)
        anim_t = np.array([[50.0, 100.0, 150.0]], dtype="<f4").tobytes()
        off_at = off_ibm + len(ibm_bytes)
        anim_r = np.array([[0.0, 0.0, 0.7071, 0.7071]], dtype="<f4").tobytes()
        off_ar = off_at + len(anim_t)

        blob = interleaved + sp_idx + sp_val + ibm_bytes + anim_t + anim_r
        gltf = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": off_inter, "byteLength": len(interleaved), "byteStride": 24},
                {"buffer": 0, "byteOffset": off_sp_idx, "byteLength": 2},
                {"buffer": 0, "byteOffset": off_sp_val, "byteLength": len(sp_val)},
                {"buffer": 0, "byteOffset": off_ibm, "byteLength": len(ibm_bytes)},
                {"buffer": 0, "byteOffset": off_at, "byteLength": len(anim_t)},
                {"buffer": 0, "byteOffset": off_ar, "byteLength": len(anim_r)},
            ],
            "accessors": [
                {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 2, "type": "VEC3",
                 "min": [-40.0, 20.0, 30.0], "max": [10.0, 50.0, 60.0]},
                {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 2, "type": "VEC3"},
                {"componentType": 5126, "count": 2, "type": "VEC3",
                 "min": [0.0, -200.0, 0.0], "max": [100.0, 0.0, 300.0],
                 "sparse": {"count": 1,
                            "indices": {"bufferView": 1, "componentType": 5123},
                            "values": {"bufferView": 2}}},
                {"bufferView": 3, "componentType": 5126, "count": 1, "type": "MAT4"},
                {"bufferView": 4, "componentType": 5126, "count": 1, "type": "VEC3"},
                {"bufferView": 5, "componentType": 5126, "count": 1, "type": "VEC4"},
            ],
            "nodes": [{"name": "Root", "translation": [10.0, -20.0, 30.0]}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "targets": [{"POSITION": 2}]}]}],
            "skins": [{"joints": [0], "inverseBindMatrices": 3}],
            "animations": [{
                "samplers": [{"input": 0, "output": 4}, {"input": 0, "output": 5}],
                "channels": [
                    {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                    {"sampler": 1, "target": {"node": 0, "path": "rotation"}},
                ],
            }],
        }

        g2, b2 = self._write_and_scale(gltf, blob, 0.01)

        # Interleaved POSITION scaled, NORMAL untouched
        inter_out = np.frombuffer(b2[off_inter : off_inter + len(interleaved)], dtype="<f4").reshape(2, 6)
        np.testing.assert_allclose(inter_out[:, :3], pos * 0.01, atol=1e-6)
        np.testing.assert_allclose(inter_out[:, 3:], nrm, atol=1e-6)
        np.testing.assert_allclose(g2["accessors"][0]["min"], [-0.4, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(g2["accessors"][0]["max"], [0.1, 0.5, 0.6], atol=1e-6)

        # Sparse morph target scaled
        sp_out = np.frombuffer(b2[off_sp_val : off_sp_val + len(sp_val)], dtype="<f4").reshape(1, 3)
        np.testing.assert_allclose(sp_out, [[1.0, -2.0, 3.0]], atol=1e-6)
        np.testing.assert_allclose(g2["accessors"][2]["min"], [0.0, -2.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(g2["accessors"][2]["max"], [1.0, 0.0, 3.0], atol=1e-6)

        # Node translation scaled
        np.testing.assert_allclose(g2["nodes"][0]["translation"], [0.1, -0.2, 0.3], atol=1e-6)

        # IBM translation column scaled, diagonal untouched
        ibm_out = np.frombuffer(b2[off_ibm : off_ibm + len(ibm_bytes)], dtype="<f4").reshape(4, 4)
        np.testing.assert_allclose(ibm_out[3, :3], [0.1, 0.2, -0.3], atol=1e-6)
        np.testing.assert_allclose(np.diag(ibm_out), [1.0, 1.0, 1.0, 1.0], atol=1e-6)

        # Animation translation scaled, rotation untouched
        at_out = np.frombuffer(b2[off_at : off_at + len(anim_t)], dtype="<f4").reshape(1, 3)
        ar_out = np.frombuffer(b2[off_ar : off_ar + len(anim_r)], dtype="<f4").reshape(1, 4)
        np.testing.assert_allclose(at_out, [[0.5, 1.0, 1.5]], atol=1e-6)
        np.testing.assert_allclose(ar_out, [[0.0, 0.0, 0.7071, 0.7071]], atol=1e-6)

    def test_rejects_draco_and_quantization(self):
        for ext in ("KHR_draco_mesh_compression", "KHR_mesh_quantization"):
            gltf = {"asset": {"version": "2.0"}, "extensionsUsed": [ext], "buffers": [{"byteLength": 4}]}
            with self.assertRaises(RuntimeError):
                self._write_and_scale(gltf, b"\x00\x00\x00\x00", 0.01)


if __name__ == "__main__":
    unittest.main()
