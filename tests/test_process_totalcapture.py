import importlib
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


class _Tensor:
    def __init__(self, data):
        self._arr = np.asarray(data, dtype=np.float32)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def ndim(self):
        return self._arr.ndim

    def float(self):
        return _Tensor(self._arr.astype(np.float32))

    def clone(self):
        return _Tensor(self._arr.copy())

    def contiguous(self):
        return _Tensor(np.ascontiguousarray(self._arr))

    def view(self, *shape):
        return _Tensor(self._arr.reshape(*shape))

    def reshape(self, *shape):
        return _Tensor(self._arr.reshape(*shape))

    def squeeze(self, dim=None):
        arr = (
            np.squeeze(self._arr, axis=dim)
            if dim is not None
            else np.squeeze(self._arr)
        )
        return _Tensor(arr)

    def unsqueeze(self, dim):
        return _Tensor(np.expand_dims(self._arr, axis=dim))

    def matmul(self, other):
        other_arr = other._arr if isinstance(other, _Tensor) else np.asarray(other)
        return _Tensor(np.matmul(self._arr, other_arr))

    def mean(self, dim=None):
        return _Tensor(np.mean(self._arr, axis=dim))

    def neg_(self):
        np.negative(self._arr, out=self._arr)
        return self

    def numpy(self):
        return self._arr

    def __getitem__(self, item):
        if isinstance(item, _Tensor):
            item = item._arr.astype(np.int64)
        elif isinstance(item, tuple):
            item = tuple(
                sub._arr.astype(np.int64) if isinstance(sub, _Tensor) else sub
                for sub in item
            )
        res = self._arr[item]
        if np.ndim(res) == 0:
            return float(res)
        return _Tensor(res)

    def __setitem__(self, item, value):
        val = value._arr if isinstance(value, _Tensor) else value
        self._arr[item] = val

    def __add__(self, other):
        other_arr = other._arr if isinstance(other, _Tensor) else other
        return _Tensor(self._arr + other_arr)

    def __sub__(self, other):
        other_arr = other._arr if isinstance(other, _Tensor) else other
        return _Tensor(self._arr - other_arr)

    def __mul__(self, other):
        other_arr = other._arr if isinstance(other, _Tensor) else other
        return _Tensor(self._arr * other_arr)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other_arr = other._arr if isinstance(other, _Tensor) else other
        return _Tensor(self._arr / other_arr)

    def __neg__(self):
        return _Tensor(-self._arr)

    def __len__(self):
        return len(self._arr)


def _torch_load(path, **kwargs):
    with open(path, "rb") as f:
        return pickle.load(f)


def _torch_save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _zeros(*shape, dtype=None):
    target = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
    return _Tensor(np.zeros(target, dtype=np.float32))


def _make_torch_shim():
    """Create a minimal numpy-backed torch shim when PyTorch is unavailable."""
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _Tensor
    torch_mod.int = np.int64
    torch_mod.float32 = np.float32
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mod.device = lambda name: name
    torch_mod.tensor = lambda data, dtype=None: _Tensor(
        np.asarray(data, dtype=np.float32 if dtype is None else dtype)
    )
    torch_mod.from_numpy = lambda arr: _Tensor(arr)
    torch_mod.zeros = _zeros
    torch_mod.zeros_like = lambda t: _Tensor(np.zeros_like(t._arr))
    torch_mod.stack = lambda seq, dim=0: _Tensor(
        np.stack([x._arr for x in seq], axis=dim)
    )
    torch_mod.cat = lambda seq, dim=0: _Tensor(
        np.concatenate([x._arr for x in seq], axis=dim)
    )
    torch_mod.load = _torch_load
    torch_mod.save = _torch_save
    return torch_mod


def _make_math_shim(torch_mod):
    math_mod = types.ModuleType("mobileposer.articulate.math")

    def axis_angle_to_rotation_matrix(a):
        arr = a.numpy()
        orig_shape = arr.shape[:-1]
        mats = Rotation.from_rotvec(arr.reshape(-1, 3)).as_matrix().astype(np.float32)
        return torch_mod.from_numpy(mats.reshape(*orig_shape, 3, 3))

    def rotation_matrix_to_axis_angle(r):
        arr = r.numpy()
        orig_shape = arr.shape[:-2]
        rot = Rotation.from_matrix(arr.reshape(-1, 3, 3))
        vecs = rot.as_rotvec().astype(np.float32)
        return torch_mod.from_numpy(vecs.reshape(*orig_shape, 3))

    math_mod.axis_angle_to_rotation_matrix = axis_angle_to_rotation_matrix
    math_mod.rotation_matrix_to_axis_angle = rotation_matrix_to_axis_angle
    return math_mod


@pytest.fixture
def process_module(monkeypatch):
    """Import mobileposer.process with a safe ParametricModel stub."""
    added_modules = []
    try:
        import torch as real_torch  # noqa: F401

        has_torch = True
    except ModuleNotFoundError:
        has_torch = False

    if not has_torch:
        torch_mod = _make_torch_shim()
        monkeypatch.setitem(sys.modules, "torch", torch_mod)

        art_mod = types.ModuleType("mobileposer.articulate")
        model_mod = types.ModuleType("mobileposer.articulate.model")
        math_mod = _make_math_shim(torch_mod)
        art_mod.model = model_mod
        art_mod.math = math_mod
        monkeypatch.setitem(sys.modules, "mobileposer.articulate", art_mod)
        monkeypatch.setitem(sys.modules, "mobileposer.articulate.model", model_mod)
        monkeypatch.setitem(sys.modules, "mobileposer.articulate.math", math_mod)
        added_modules.extend(
            [
                "mobileposer.articulate",
                "mobileposer.articulate.model",
                "mobileposer.articulate.math",
            ]
        )
    else:
        import mobileposer.articulate.model as model_mod
        import torch as torch_mod

    class DummyParametricModel:
        def __init__(self, *args, **kwargs):
            pass

        def forward_kinematics(self, pose, shape=None, tran=None, calc_mesh=False):
            n = pose.shape[0]
            grot = torch_mod.zeros(n, 24, 3, 3)
            joint = torch_mod.zeros(n, 24, 3)
            vert = torch_mod.zeros(n, 6890, 3)
            if calc_mesh:
                return grot, joint, vert
            return grot, joint

    monkeypatch.setattr(
        model_mod, "ParametricModel", DummyParametricModel, raising=False
    )
    for mod_name in ["mobileposer.config", "mobileposer.process"]:
        if mod_name in sys.modules:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    process = importlib.import_module("mobileposer.process")
    yield process

    for mod_name in ["mobileposer.process", "mobileposer.config", *added_modules]:
        sys.modules.pop(mod_name, None)


def _write_vicon_pos_file(path: Path, n_frames: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "LeftFoot\tRightFoot\tSpine\t\n"
    lines = [header]
    for idx in range(n_frames):
        vals = [
            f"{idx * 1.0} {idx * 2.0} {idx * 3.0}",
            f"{idx * 1.0} {idx * 2.0} {idx * 3.0}",
            f"{idx * 1.0} {idx * 0.5} {-idx * 1.0}",
        ]
        lines.append("\t".join(vals) + "\t\n")
    path.write_text("".join(lines), encoding="utf-8")


def _write_totalcapture_sequence(
    root: Path,
    subject: str,
    activity: str,
    imu_frames: int = 60,
    amass_frames: int = 62,
    vicon_frames: int = 64,
):
    imu_dir = root / "raw" / "TotalCapture" / "IMU"
    imu_dir.mkdir(parents=True, exist_ok=True)
    acc = np.arange(imu_frames * 6 * 3, dtype=np.float32).reshape(imu_frames, 6, 3)
    ori = np.broadcast_to(
        np.eye(3, dtype=np.float32), (imu_frames, 6, 3, 3)
    ).copy()
    with open(imu_dir / f"{subject.lower()}_{activity}.pkl", "wb") as f:
        pickle.dump({"acc": acc, "ori": ori}, f)

    amass_dir = root / "raw" / "AMASS" / "TotalCapture" / subject
    amass_dir.mkdir(parents=True, exist_ok=True)
    poses = np.zeros((amass_frames, 52, 3), dtype=np.float32)
    poses[:, 0, 0] = 0.3
    poses[:, 37, 1] = np.linspace(0.1, 0.7, amass_frames, dtype=np.float32)
    np.savez(
        amass_dir / f"{activity}_poses.npz",
        poses=poses.reshape(amass_frames, 156),
    )

    _write_vicon_pos_file(
        root
        / "raw"
        / "TotalCapture"
        / "raw"
        / subject
        / activity
        / "gt_skel_gbl_pos.txt",
        vicon_frames,
    )


def _configure_paths(monkeypatch, process_module, tmp_path: Path):
    processed = tmp_path / "processed"
    eval_dir = processed / "eval"
    processed.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(process_module.paths, "processed_datasets", processed)
    monkeypatch.setattr(process_module.paths, "eval_dir", eval_dir)
    monkeypatch.setattr(process_module.paths, "raw_amass", tmp_path / "raw" / "AMASS")
    monkeypatch.setattr(
        process_module.paths,
        "calibrated_totalcapture",
        tmp_path / "raw" / "TotalCapture" / "IMU",
    )
    monkeypatch.setattr(
        process_module.paths,
        "raw_totalcapture_official",
        tmp_path / "raw" / "TotalCapture" / "raw",
    )
    return eval_dir


def _to_numpy(tensor):
    return np.asarray(tensor.numpy() if hasattr(tensor, "numpy") else tensor)


def test_process_totalcapture_without_pose_pt_and_downsamples(
    monkeypatch, process_module, tmp_path
):
    eval_dir = _configure_paths(monkeypatch, process_module, tmp_path)
    _write_totalcapture_sequence(
        tmp_path, "S1", "acting1", imu_frames=60, amass_frames=62, vicon_frames=64
    )

    process_module.process_totalcapture()

    out_path = eval_dir / "totalcapture.pt"
    assert out_path.exists()
    data = process_module.torch.load(out_path)
    assert len(data["acc"]) == 1
    assert len(data["ori"]) == 1
    assert len(data["pose"]) == 1
    assert len(data["tran"]) == 1

    # 60 Hz -> TARGET_FPS (30 Hz): 60 aligned frames become 30 frames
    expected_frames = 60 // max(1, round(60 / process_module.TARGET_FPS))
    assert tuple(data["acc"][0].shape) == (expected_frames, 6, 3)
    assert tuple(data["ori"][0].shape) == (expected_frames, 6, 3, 3)
    assert tuple(data["pose"][0].shape) == (expected_frames, 24, 3, 3)
    assert tuple(data["tran"][0].shape) == (expected_frames, 3)

    # Verify trans was downsampled with step=2 (frame 1 corresponds to original frame 2)
    tran_arr = _to_numpy(data["tran"][0])
    np.testing.assert_allclose(
        tran_arr[1], np.array([-2.0, 1.0, 2.0]) * 0.0254, rtol=1e-5
    )

    # Verify joint 23 received joint 37 rotation and root was aligned by amass_rot
    pose_arr = _to_numpy(data["pose"][0])
    assert not np.allclose(pose_arr[0, 23], np.eye(3))
    amass_rot = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    root_rot = Rotation.from_rotvec([0.3, 0.0, 0.0]).as_matrix().astype(np.float32)
    np.testing.assert_allclose(
        pose_arr[0, 0], amass_rot @ root_rot, rtol=1e-5, atol=1e-5
    )


def test_process_totalcapture_skips_missing_imu_sequences(
    monkeypatch, process_module, tmp_path
):
    eval_dir = _configure_paths(monkeypatch, process_module, tmp_path)
    _write_totalcapture_sequence(
        tmp_path, "S1", "acting1", imu_frames=40, amass_frames=40, vicon_frames=40
    )
    _write_vicon_pos_file(
        tmp_path
        / "raw"
        / "TotalCapture"
        / "raw"
        / "S1"
        / "acting2"
        / "gt_skel_gbl_pos.txt",
        40,
    )

    process_module.process_totalcapture()

    data = process_module.torch.load(eval_dir / "totalcapture.pt")
    assert len(data["acc"]) == 1
    assert len(data["tran"]) == 1


def test_readme_documents_totalcapture_sources_and_dataset_flag():
    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    assert "dip.is.tuebingen.mpg.de" in readme
    assert "totalcapture" in readme.lower()
    assert "calibrated_totalcapture" in readme
    assert "raw_totalcapture_official" in readme
