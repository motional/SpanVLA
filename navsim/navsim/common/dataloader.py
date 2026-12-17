from __future__ import annotations

import lzma
import pickle
from pathlib import Path
from typing import Any

from navsim.common.dataclasses import AgentInput, Scene, SceneFilter, SensorConfig
from navsim.planning.metric_caching.metric_cache import MetricCache
from tqdm import tqdm


def _resolve_s3_path_to_local(cache_path: str) -> str:
    """Resolve S3 cache path to local directory by downloading metadata."""
    if not cache_path.startswith('s3://') and not cache_path.startswith('s3:/'):
        # Local path, return as is
        return cache_path

    # Normalize S3 path
    if cache_path.startswith('s3:/') and not cache_path.startswith('s3://'):
        cache_path = cache_path.replace('s3:/', 's3://', 1)

    import tempfile
    import os

    s3_client = boto3.client('s3')
    bucket_name = cache_path.split('/')[2]
    prefix = '/'.join(cache_path.split('/')[3:])
    if prefix and not prefix.endswith('/'):
        prefix += '/'

    # Download metadata directory
    temp_dir = tempfile.mkdtemp()

    try:
        # List and download metadata files
        response = s3_client.list_objects_v2(Bucket=bucket_name, Prefix=prefix + "metadata/")
        if 'Contents' in response:
            for obj in response['Contents']:
                key = obj['Key']
                if key.endswith('.csv'):
                    local_path = os.path.join(temp_dir, "metadata", os.path.basename(key))
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    s3_client.download_file(bucket_name, key, local_path)

        return temp_dir

    except ClientError as e:
        raise FileNotFoundError(f"Error downloading S3 metadata {cache_path}: {e}")


def filter_scenes(data_path: Path, scene_filter: SceneFilter) -> dict[str, list[dict[str, Any]]]:
    """
    Load a set of scenes from dataset, while applying scene filter configuration.
    :param data_path: root directory of log folder
    :param scene_filter: scene filtering configuration class
    :return: dictionary of raw logs format
    """

    def split_list(input_list: list[Any], num_frames: int, frame_interval: int) -> list[list[Any]]:
        """Helper function to split frame list according to sampling specification."""
        return [input_list[i : i + num_frames] for i in range(0, len(input_list), frame_interval)]

    filtered_scenes: dict[str, Scene] = {}
    stop_loading: bool = False

    # filter logs
    log_files = list(data_path.iterdir())

    filter_tokens = False
    token_matched = False
    if scene_filter.tokens is not None:
        filter_tokens = True
        tokens = set(scene_filter.tokens)
        # Pre-filter by filename: internal data uses <log>_<token>.pkl naming,
        # so we can locate target files directly without unpickling everything.
        matched = [f for f in log_files if any(t in f.stem for t in tokens)]
        if matched:
            log_files = matched
            token_matched = True

    # Only fall back to log_names filter when token pre-filter didn't narrow files down.
    if not token_matched and scene_filter.log_names is not None:
        log_names_set = set(scene_filter.log_names)
        log_files = [
            f for f in log_files
            if f.stem in log_names_set
            or any(f.stem.startswith(ln + "_") for ln in log_names_set)
        ]

    # print(f"[DEBUG] Starting to process {len(log_files)} PKL files from {data_path}")
    # print(f"[DEBUG] SceneFilter config: num_frames={scene_filter.num_frames}, frame_interval={scene_filter.frame_interval}")
    # assert(0)

    # Hardcode specific log name for debugging
    # hardcoded_log_name = "2021.06.09.14.58.55_veh-35_01894_02311"  # Change this to your desired log name
    # log_files = [f for f in log_files if f.name.replace('.pkl', '') == hardcoded_log_name]

    for log_pickle_path in tqdm(log_files, desc="Loading logs"):
        # print(f"\n[DEBUG] Processing PKL file: {log_pickle_path.name}")

        # Load PKL file
        scene_dict_list = pickle.load(open(log_pickle_path, "rb"))
        # print(f"[DEBUG] Loaded {len(scene_dict_list)} frames from PKL file") # number of "frame_idx"
        # print(f"[DEBUG] Scene dict list: {scene_dict_list}")
        # assert(0)

        if scene_dict_list:
            first_frame = scene_dict_list[0]
            # print(f"[DEBUG] First frame: {first_frame}")
            # assert(0)
            log_name = first_frame.get("log_name", "unknown")
            # print(f"[DEBUG] Log name: {log_name}")
            # print(f"[DEBUG] First frame token: {first_frame.get('token', 'unknown')}") # "token" is frame token
            # print(f"[DEBUG] Time range: {first_frame.get('timestamp', 'unknown')} to {scene_dict_list[-1].get('timestamp', 'unknown')}") # "timestamp"

        # Split into scenes using sliding window
        # print(f"[DEBUG] Splitting {len(scene_dict_list)} frames into scenes (num_frames={scene_filter.num_frames}, frame_interval={scene_filter.frame_interval})")
        # assert(0)

        scene_count = 0
        for frame_list in split_list(scene_dict_list, scene_filter.num_frames, scene_filter.frame_interval):
            scene_count += 1

            # Filter scenes which are too short
            if len(frame_list) < scene_filter.num_frames:
                # print(f"[DEBUG] Scene {scene_count} filtered: too short ({len(frame_list)} < {scene_filter.num_frames})")
                continue

            # Filter scenes with no route
            current_frame_idx = scene_filter.num_history_frames - 1
            current_frame = frame_list[current_frame_idx]
            if scene_filter.has_route and len(current_frame["roadblock_ids"]) == 0:
                # print(f"[DEBUG] Scene {scene_count} filtered: no route (empty roadblock_ids)")
                continue

            # Filter by token
            token = frame_list[scene_filter.num_history_frames - 1]["token"]
            if filter_tokens and token not in tokens:
                # print(f"[DEBUG] Scene {scene_count} filtered: token {token} not in filter list")
                continue

            # Valid scene found
            # print(f"[DEBUG] Scene {scene_count} accepted: current token={token}, frames={len(frame_list)}")
            filtered_scenes[token] = frame_list

            if (scene_filter.max_scenes is not None) and (len(filtered_scenes) >= scene_filter.max_scenes):
                stop_loading = True
                break

            if filter_tokens and len(filtered_scenes) >= len(tokens):
                stop_loading = True
                break

        if stop_loading:
            break

    print(f"\n[DEBUG] filter_scenes completed: loaded {len(filtered_scenes)} total scenes from {len(log_files)} PKL files")
    # assert(0)
    return filtered_scenes



class SceneLoader:
    """Simple data loader of scenes from logs."""

    def __init__(
        self,
        data_path: Path,
        sensor_blobs_path: Path,
        scene_filter: SceneFilter,
        sensor_config: SensorConfig = SensorConfig.build_no_sensors(),
    ):
        """
        Initializes the scene data loader.
        :param data_path: root directory of log folder
        :param sensor_blobs_path: root directory of sensor data
        :param scene_filter: dataclass for scene filtering specification
        :param sensor_config: dataclass for sensor loading specification, defaults to no sensors
        """
        self.scene_frames_dicts = filter_scenes(data_path, scene_filter)
        self._sensor_blobs_path = sensor_blobs_path
        self._scene_filter = scene_filter
        self._sensor_config = sensor_config

    @property
    def tokens(self) -> list[str]:
        """
        :return: list of scene identifiers for loading.
        """
        return list(self.scene_frames_dicts.keys())

    def __len__(self) -> int:
        """
        :return: number for scenes possible to load.
        """
        return len(self.tokens)

    def __getitem__(self, idx) -> str:
        """
        :param idx: index of scene
        :return: unique scene identifier
        """
        return self.tokens[idx]

    def get_scene_from_token(self, token: str) -> Scene:
        """
        Loads scene given a scene identifier string (token).
        :param token: scene identifier string.
        :return: scene dataclass
        """
        assert token in self.tokens
        return Scene.from_scene_dict_list(
            self.scene_frames_dicts[token],
            self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            num_future_frames=self._scene_filter.num_future_frames,
            sensor_config=self._sensor_config,
        )

    def get_agent_input_from_token(self, token: str) -> AgentInput:
        """
        Loads agent input given a scene identifier string (token).
        :param token: scene identifier string.
        :return: agent input dataclass
        """
        assert token in self.tokens
        return AgentInput.from_scene_dict_list(
            self.scene_frames_dicts[token],
            self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            sensor_config=self._sensor_config,
        )

    def get_tokens_list_per_log(self) -> dict[str, list[str]]:
        """
        Collect tokens for each logs file given filtering.
        :return: dictionary of logs names and tokens
        """
        # generate a dict that contains a list of tokens for each log-name
        tokens_per_logs: dict[str, list[str]] = {}
        for token, scene_dict_list in self.scene_frames_dicts.items():
            log_name = scene_dict_list[0]["log_name"]
            if tokens_per_logs.get(log_name):
                tokens_per_logs[log_name].append(token)
            else:
                tokens_per_logs.update({log_name: [token]})
        return tokens_per_logs


class MetricCacheLoader:
    """Simple dataloader for metric cache."""

    def __init__(self, cache_path: Path, file_name: str = "metric_cache.pkl"):
        """
        Initializes the metric cache loader.
        :param cache_path: directory of cache folder
        :param file_name: file name of cached files, defaults to "metric_cache.pkl"
        """
        self._file_name = file_name
        self.metric_cache_paths = self._load_metric_cache_paths(cache_path)

    def _load_metric_cache_paths(self, cache_path: Path) -> dict[str, Path]:
        import csv
        paths = {}
        for metadata in sorted((cache_path / 'metadata').glob('*.csv')):
            with metadata.open() as file:
                rows = csv.reader(file)
                next(rows, None)
                for row in rows:
                    if not row or not row[0]:
                        continue
                    path = Path(row[0])
                    if not path.is_file():
                        local = cache_path.joinpath(*path.parts[-4:])
                        if local.is_file():
                            path = local
                    paths[path.parts[-2]] = path
        if not paths:
            raise ValueError(f"No metric cache paths in {cache_path / 'metadata'}")
        return paths

    @property
    def tokens(self) -> list[str]:
        """
        :return: list of scene identifiers for loading.
        """
        return list(self.metric_cache_paths.keys())

    def __len__(self):
        """
        :return: number for scenes possible to load.
        """
        return len(self.metric_cache_paths)

    def __getitem__(self, idx: int) -> MetricCache:
        """
        :param idx: index of cache to cache to load
        :return: metric cache dataclass
        """
        return self.get_from_token(self.tokens[idx])

    def get_from_token(self, token: str) -> MetricCache:
        """
        Load metric cache from scene identifier
        :param token: unique identifier of scene
        :return: metric cache dataclass
        """
        with lzma.open(self.metric_cache_paths[token], "rb") as f:
            metric_cache: MetricCache = pickle.load(f)
        return metric_cache

    def to_pickle(self, path: Path) -> None:
        """
        Dumps complete metric cache into pickle.
        :param path: directory of cache folder
        """
        full_metric_cache = {}
        for token in tqdm(self.tokens):
            full_metric_cache[token] = self.get_from_token(token)
        with open(path, "wb") as f:
            pickle.dump(full_metric_cache, f)
