"""Dataset identity, safe staging, alpha-aware resizing, and scene validation."""

import contextlib
import csv
import fcntl
import hashlib
import json
import shlex
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from gaussiancube_data.cameras import load_transforms
from gaussiancube_data.config import write_json


CATEGORIES = {"02958343": "car", "03001627": "chair"}


def stable_seed(scene_id, seed=42):
    return int.from_bytes(hashlib.sha256((str(seed) + ":" + scene_id).encode()).digest()[:4], "big")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


@contextlib.contextmanager
def scene_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read_manifest(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    for row in rows:
        parts = PurePosixPath(row["scene_id"]).parts
        if len(parts) != 2 or parts[0] not in CATEGORIES or any(part in (".", "..") for part in parts):
            raise ValueError("Invalid scene ID: " + row["scene_id"])
        if row.get("mesh_root") not in ("staged", "shapenet"):
            raise ValueError("Unsupported manifest format; use a new output root")
        rel = PurePosixPath(row["mesh_relpath"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Invalid relative asset path")
        if row.get("category") != CATEGORIES[parts[0]]:
            raise ValueError("Manifest category does not match synset")
        if row["scene_id"] in seen:
            raise ValueError("Duplicate scene ID")
        seen.add(row["scene_id"])
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def material_dependencies(mesh):
    """Validate material libraries and image maps before launching Blender."""
    mesh = Path(mesh)
    dependencies = [mesh]
    for line in mesh.read_text(errors="replace").splitlines():
        if line.lstrip().startswith("mtllib "):
            library = mesh.parent / line.strip().split(None, 1)[1]
            if not library.is_file():
                raise FileNotFoundError(library)
            dependencies.append(library)
            for entry in library.read_text(errors="replace").splitlines():
                tokens = shlex.split(entry, comments=True)
                if tokens and (tokens[0].lower().startswith("map_") or tokens[0].lower() in ("bump", "disp", "decal")):
                    texture = library.parent / tokens[-1]
                    if not texture.is_file():
                        raise FileNotFoundError(texture)
                    dependencies.append(texture)
    base = mesh.resolve().parent.parent
    return {path.resolve().relative_to(base).as_posix(): file_hash(path) for path in sorted(set(dependencies))}


def resolve_rows(rows, shapenet_root, data_root):
    result = []
    for row in rows:
        base = Path(data_root) / "assets" if row["mesh_root"] == "staged" else Path(shapenet_root)
        mesh = base / row["mesh_relpath"]
        if base.resolve() not in mesh.resolve().parents:
            raise ValueError("Mesh path escapes asset root")
        result.append({**row, "mesh_path": str(mesh.resolve())})
    return result


def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare_manifest(shapenet_root, data_root, count=2, seed=42, dry_run=False,
                     categories=("02958343", "03001627"), manifest_name="pilot", validate_assets=True):
    if count is not None and count < 1:
        raise ValueError("Object limit must be positive or None")
    categories = sorted(categories)
    if not categories or len(set(categories)) != len(categories) or set(categories) - set(CATEGORIES):
        raise ValueError("Select distinct car/chair synsets")
    if not manifest_name or Path(manifest_name).name != manifest_name:
        raise ValueError("Manifest name must be a single path component")
    shapenet_root, data_root = Path(shapenet_root), Path(data_root)
    manifest = data_root / "manifests" / (manifest_name + ".csv")
    selection = {"format_version": 2, "categories": categories, "count_per_category": count, "seed": seed,
                 "dataset_version": "ShapeNetCore-v2"}
    if manifest.exists():
        frozen = json.loads(manifest.with_suffix(".json").read_text())
        if frozen["selection"] != selection:
            raise ValueError("Existing manifest has different membership settings; choose a new manifest/root")
        if frozen["sha256"] != file_hash(manifest):
            raise ValueError("Frozen manifest checksum changed")
        rows = resolve_rows(read_manifest(manifest), shapenet_root, data_root)
        if validate_assets:
            for row in rows:
                if material_dependencies(row["mesh_path"]) != json.loads(row["asset_hashes"]):
                    raise ValueError("Manifest asset identity changed: " + row["scene_id"])
        return rows
    rows = []
    for synset in categories:
        folder = shapenet_root / synset
        if folder.is_dir():
            object_ids = sorted(path.name for path in folder.iterdir() if path.is_dir())
            source = "shapenet"
        else:
            with zipfile.ZipFile(shapenet_root / (synset + ".zip")) as archive:
                object_ids = sorted({PurePosixPath(name).parts[1] for name in archive.namelist()
                                     if name.startswith(synset + "/") and len(PurePosixPath(name).parts) >= 3})
            source = "staged"
        selected = object_ids if count is None else object_ids[:count]
        if not selected or (count is not None and len(selected) != count):
            raise ValueError("Not enough objects in " + synset)
        if source == "staged" and not dry_run:
            with zipfile.ZipFile(shapenet_root / (synset + ".zip")) as archive:
                prefixes = tuple(synset + "/" + object_id + "/" for object_id in selected)
                for member in archive.infolist():
                    if member.filename.startswith(prefixes) and not member.is_dir():
                        name = PurePosixPath(member.filename)
                        if ".." in name.parts or name.is_absolute():
                            raise ValueError("Unsafe archive path")
                        destination = data_root / "assets" / member.filename
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(member) as src, destination.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
        for object_id in selected:
            scene = synset + "/" + object_id
            relpath = scene + "/models/model_normalized.obj"
            base = data_root / "assets" if source == "staged" else shapenet_root
            mesh = base / relpath
            hashes = {} if dry_run and source == "staged" else material_dependencies(mesh)
            rows.append({"scene_id": scene, "category": CATEGORIES[synset], "mesh_root": source,
                         "mesh_relpath": relpath, "seed": str(stable_seed(scene, seed)),
                         "dataset_version": "ShapeNetCore-v2", "asset_hashes": json.dumps(hashes, sort_keys=True)})
    if not dry_run:
        write_manifest(manifest, rows)
        atomic_json(manifest.with_suffix(".json"), {"selection": selection, "sha256": file_hash(manifest)})
    return resolve_rows(rows, shapenet_root, data_root)


def validate_scene(path, resolution, views=150, expected_identity=None, show_progress=False):
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text())
    if not metadata.get("complete") or metadata["resolution"] != resolution:
        raise ValueError("Incomplete scene or resolution mismatch")
    if expected_identity is not None and metadata["identity"] != expected_identity:
        raise ValueError("Render configuration or asset mismatch")
    transforms = json.loads((path / "transforms.json").read_text())
    if len(transforms["frames"]) != views:
        raise ValueError("Incorrect frame count")
    hashes = metadata["file_hashes"]
    if hashes.get("transforms.json") != file_hash(path / "transforms.json"):
        raise ValueError("Camera metadata checksum mismatch")
    for frame in tqdm(transforms["frames"], desc="Validating %dpx views" % resolution, unit="view", disable=not show_progress):
        name = frame["file_path"]
        image_path = path / name
        if path.resolve() not in image_path.resolve().parents:
            raise ValueError("Image path escapes scene")
        with Image.open(image_path) as image:
            if image.size != (resolution, resolution) or image.mode != "RGBA":
                raise ValueError("Incorrect image dimensions or format")
            image.verify()
        if hashes.get(name) != file_hash(image_path):
            raise ValueError("Image checksum mismatch: " + name)
    return metadata


def downsample_scene(source, target, resolution=128):
    source, target = Path(source), Path(target)
    native = validate_scene(source, 512)
    identity = identity_hash({"source_identity": native["identity"], "source_hashes": native["file_hashes"],
                              "resolution": resolution, "filter": "premultiplied-alpha-lanczos-v1"})
    if (target / "metadata.json").exists():
        return validate_scene(target, resolution, expected_identity=identity)
    target.mkdir(parents=True, exist_ok=True)
    transforms = json.loads((source / "transforms.json").read_text())
    factor = resolution / 512
    for key in ("fl_x", "fl_y", "cx", "cy"):
        if key in transforms:
            transforms[key] *= factor
    transforms["w"], transforms["h"] = resolution, resolution
    hashes = {}
    for frame in transforms["frames"]:
        for key in ("fl_x", "fl_y", "cx", "cy"):
            if key in frame:
                frame[key] *= factor
        name = frame["file_path"]
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source / name) as image:
            image.convert("RGBa").resize((resolution, resolution), Image.Resampling.LANCZOS).convert("RGBA").save(destination)
        hashes[name] = file_hash(destination)
    atomic_json(target / "transforms.json", transforms)
    hashes["transforms.json"] = file_hash(target / "transforms.json")
    metadata = {**native, "resolution": resolution, "identity": identity, "source": str(source.resolve()),
                "filter": "premultiplied-alpha-lanczos-v1", "file_hashes": hashes}
    atomic_json(target / "metadata.json", metadata)
    return metadata


def load_fitting_scene(path, resolution, show_progress=True):
    metadata = validate_scene(path, resolution, show_progress=show_progress)
    cameras, paths = load_transforms(Path(path) / "transforms.json")
    images = []
    for name in tqdm(paths, desc="Loading %dpx images" % resolution, unit="view", disable=not show_progress):
        with Image.open(name) as image:
            rgba = np.asarray(image, dtype=np.float32) / 255
        rgb = rgba[..., :3] * rgba[..., 3:] + 1 - rgba[..., 3:]
        images.append(torch.from_numpy((rgb * 255).astype(np.uint8).astype(np.float32) / 255))
    positions = cameras["camera_to_worlds"][5:, :3, 3]
    extent = ((positions - positions.mean(0)).norm(dim=-1).max() * 1.1).item()
    if extent <= 0:
        raise ValueError("Fitting cameras have zero spatial extent")
    return cameras, torch.stack(images), extent, metadata
