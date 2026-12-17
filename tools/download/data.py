"""Download evaluation logs, three-camera inputs, synthetic scenes and maps."""

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

REPOSITORY = "OpenDriveLab/OpenScene"
REVISION = "a76f840b65e972bc45e56c2adced897498e9a026"
CAMERAS = {"CAM_F0", "CAM_L0", "CAM_R0"}
MAPS = "https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip"


def destination(name, output):
    parts = PurePosixPath(name).parts
    if not parts or parts[0] == "/" or ".." in parts:
        raise ValueError(f"Unsafe archive path: {name}")
    cameras = {part.upper() for part in parts} & {
        "CAM_F0",
        "CAM_L0",
        "CAM_L1",
        "CAM_L2",
        "CAM_R0",
        "CAM_R1",
        "CAM_R2",
        "CAM_B0",
    }
    if cameras and not cameras & CAMERAS:
        return None
    if "navhard_two_stage" in parts:
        relative = parts[parts.index("navhard_two_stage") :]
    elif "meta_datas" in parts:
        relative = ("navsim_logs", *parts[parts.index("meta_datas") + 1 :])
    elif "sensor_blobs" in parts:
        relative = ("sensor_blobs", *parts[parts.index("sensor_blobs") + 1 :])
    else:
        return None
    return output.joinpath(*relative)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_archive(filename, output, revision):
    records = output / ".downloads"
    records.mkdir(parents=True, exist_ok=True)
    marker = records / (Path(filename).name + ".json")
    if marker.exists() and json.loads(marker.read_text())["revision"] == revision:
        return
    path = Path(
        hf_hub_download(
            REPOSITORY,
            filename,
            repo_type="dataset",
            revision=revision,
            local_dir=records,
        )
    )
    metadata = get_hf_file_metadata(
        hf_hub_url(REPOSITORY, filename, repo_type="dataset", revision=revision)
    )
    digest = checksum(path)
    if re.fullmatch(r"[0-9a-f]{64}", metadata.etag or "") and digest != metadata.etag:
        path.unlink()
        raise ValueError(f"SHA256 mismatch: {filename}")
    written = skipped = 0
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            target = destination(member.name, output)
            if target is None or member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive entry: {member.name}")
            if target.exists() and target.stat().st_size == member.size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            suffix = hashlib.sha1(filename.encode()).hexdigest()[:8]
            temporary = target.with_name(target.name + "." + suffix + ".tmp")
            with archive.extractfile(member) as source, temporary.open("wb") as file:
                shutil.copyfileobj(source, file)
            temporary.replace(target)
            written += 1
    if not written + skipped:
        raise ValueError(f"No expected data found in {filename}")
    marker.write_text(
        json.dumps(
            {
                "filename": filename,
                "revision": revision,
                "sha256": digest,
                "written": written,
                "skipped": skipped,
            }
        )
        + "\n"
    )
    path.unlink()
    print(
        f"{filename}: {written} files extracted, {skipped} already present", flush=True
    )


def download_maps(output):
    marker = output / ".downloads/maps.json"
    if marker.exists():
        return
    path = output / ".downloads/maps.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(MAPS, stream=True, timeout=(20, 180)) as response:
        response.raise_for_status()
        with path.open("wb") as file:
            for block in response.iter_content(8 * 1024 * 1024):
                file.write(block)
    digest = checksum(path)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if not parts or parts[0] == "/" or ".." in parts:
                raise ValueError(f"Unsafe map path: {member.filename}")
            if member.is_dir():
                continue
            if "nuplan-maps-v1.0" in parts:
                parts = parts[parts.index("nuplan-maps-v1.0") + 1 :]
            target = output / "maps" / Path(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as file:
                shutil.copyfileobj(source, file)
    marker.write_text(json.dumps({"url": MAPS, "sha256": digest}) + "\n")
    path.unlink()
    print("Maps extracted", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=["navtest", "navhard", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    files = ["openscene-v1.1/openscene_metadata_test.tgz"]
    files += [
        f"openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_{index}.tgz"
        for index in range(32)
    ]
    if args.split in ("navhard", "all"):
        files += [
            f"navsim-v2/navsim_v2.2_navhard_two_stage_{part}.tar.gz"
            for part in ("curr_sensors", "hist_sensors", "scene_pickles")
        ]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        maps = executor.submit(download_maps, args.output)
        futures = [
            executor.submit(download_archive, name, args.output, args.revision)
            for name in files
        ]
        for future in [maps, *futures]:
            future.result()


if __name__ == "__main__":
    main()
