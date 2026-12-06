"""Run with python tests/strand_surfels_export_test.py path/to/hair_recon on CUDA."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


WIDTH, HEIGHT = 65, 49
CAMERAS = {2: -20, 3: -18, 10: 38}
ISOLATED_CAMERA = 10


def write_scene(directory):
    x = np.broadcast_to(np.arange(WIDTH), (HEIGHT, WIDTH))
    cameras = {}
    for camera_id, translation in CAMERAS.items():
        cameras[str(camera_id)] = {
            'intrinsic': [[120, 0, 32], [0, 120, 24], [0, 0, 1]],
            'extrinsic': [[1, 0, 0, translation], [0, 1, 0, 0], [0, 0, 1, 0]],
        }
        stripes = 128 + 95 * np.cos(2 * np.pi * (x - translation / 10) / 6)
        stripes[:12] = 128
        Image.fromarray(stripes.astype(np.uint8)).save(directory / f'{camera_id}.png')
    (directory / 'cameras.json').write_text(json.dumps({'cameras': cameras}))


def run_mvs(executable, directory, scale, export):
    name = f'export-{scale}' if export else 'legacy'
    config = directory / f'{name}.toml'
    export_paths = ''
    if export:
        export_paths = f'smhc_int_dir = "{name}/int"\nsmhc_filtered_dir = "{name}/filtered"\n'
    config.write_text(
        '[data]\ncameras_json = "cameras.json"\nimage_dir = "%d.png"\n'
        f'output_dir = "{name}"\ndownsample = {scale}\n{export_paths}'
        '[mvs]\nmin_depth = 1200.0\nmax_depth = 1200.0\n'
        'num_hierarchy_levels = 1\nmin_angle = -1.0\nmax_angle = 90.0\n'
        'num_view_select = 1\niterations = 1\nrefinement_iterations = 0\n'
        'patch_size = 5\npt_sample_radius = 3.0\npt_sample_kappa = 5\n'
        '[mvs.gabor]\nnum_orientations = 24\nkernel_size = 9\n'
        'sigma = 2.0\ngamma = 0.5\nlambda = 6.0\n'
        '[mvs.fusion]\nmin_neighbors = 1\ncost_threshold = 2.0\n'
        'position_threshold = 22.0\norientation_threshold = 100.0\n'
    )
    subprocess.run([executable, 'mvs', config], cwd=directory, check=True)
    return directory / name


def check_export(directory, scale):
    positions = np.load(directory / 'filtered/filtered_positions.npy')
    directions = np.load(directory / 'filtered/filtered_directions.npy')
    assert positions.dtype == directions.dtype == np.float32
    assert positions.shape == directions.shape and positions.shape[1] == 4
    assert len(positions) > 100
    np.testing.assert_allclose(positions[:, 2:], 1.2, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(directions[:, :3], axis=1), 1.0, atol=1e-6)
    assert np.all(directions[:, 2] >= 0)
    assert np.all((directions[:, 3] >= 0) & (directions[:, 3] <= 1))

    offset = 0
    for camera_id in sorted(CAMERAS, key=str):
        int_map = np.load(directory / 'int' / f'int_map_{camera_id:06d}.npy')
        assert int_map.dtype == np.float32
        assert int_map.shape == (HEIGHT, WIDTH, 3)
        valid = int_map[..., 0] > 0
        assert np.all(int_map[..., 0][~valid] == -1)
        if camera_id == ISOLATED_CAMERA:
            assert not valid.any()
            if scale == 1.0:
                assert np.all(int_map[:5, :, 2] == 0)
                patch = int_map[18:-6, 9:-9]
                assert np.all(patch[..., 2] > 0)
                np.testing.assert_allclose(patch[..., 1], np.pi / 2, atol=np.deg2rad(16))
            continue

        assert valid.any()
        np.testing.assert_allclose(int_map[..., 0][valid], 1.2, atol=1e-5)
        if scale == 1.0:
            y, x = np.nonzero(valid)
            count = len(x)
            points = positions[offset:offset + count]
            np.testing.assert_allclose(
                120 * (points[:, 0] + CAMERAS[camera_id] / 1000) / points[:, 3] + 32,
                x, atol=1e-4,
            )
            np.testing.assert_allclose(120 * points[:, 1] / points[:, 3] + 24, y,
                                       atol=1e-4)
            np.testing.assert_allclose(directions[offset:offset + count, :2],
                                       int_map[..., 1:][valid])
            offset += count
    if scale == 1.0:
        assert offset == len(positions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hair_recon', type=Path)
    executable = parser.parse_args().hair_recon.resolve()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        write_scene(directory)
        legacy = run_mvs(executable, directory, 1.0, export=False)
        assert sorted(path.name for path in legacy.iterdir()) == ['fused.ply']
        for scale in (1.0, 0.5):
            check_export(run_mvs(executable, directory, scale, export=True), scale)
