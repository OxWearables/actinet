import json
import numpy as np
import pandas as pd
import os
from tqdm.auto import tqdm
from joblib import Parallel, delayed
import warnings
import actipy
from glob import glob
import subprocess
from urllib import request
import zipfile
from typing import Any, Iterable, List, Optional, Tuple, Type

from actinet.utils.utils import is_good_window, resize
from actinet.utils.model_config import MODEL_CONFIG

ACC_COLS = ["x", "y", "z"]


def load_data(
    datafile: str,
    sample_rate: int = 100,
    annot_type: Type[Any] = str,
    lowpass_hz: Optional[float] = None,
    resample_rate: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load data from a file and process it using actipy.

    Args:
        datafile (str): Path to the data file.
        sample_rate (int): Sampling rate of the data. Defaults to 100.
        annot_type (type): Type of annotation. Defaults to <class 'str'>.

    Returns:
        pd.DataFrame: Processed data.

    """
    if ".parquet" in datafile:
        data = pd.read_parquet(datafile)
        data.dropna(inplace=True)

    else:
        data = pd.read_csv(
            datafile,
            index_col=[0],
            parse_dates=True,
            dtype={"x": "f4", "y": "f4", "z": "f4", "annotation": annot_type},
        )

    data, _ = actipy.process(
        data,
        sample_rate=sample_rate,
        verbose=False,
        lowpass_hz=lowpass_hz,
        resample_hz=resample_rate,
    )
    return data


def make_windows(
    data: pd.DataFrame,
    anno_dict: pd.DataFrame,
    anno_label: str,
    winsec: int = 30,
    sample_rate: int = 100,
    resample_rate: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create windows from the input data.

    Args:
        data (pd.DataFrame): Input data.
        anno_dict (pd.DataFrame): Annotation dictionary.
        anno_label (string): Column in annotation dictionary to convert raw annotations to activities.
        winsec (int): Window size in seconds.
        sample_rate (int): Sampling rate of the data.
        resample_rate (int): Resampling rate. Needs to be 30Hz for SSL model.

    Returns:
        tuple: Tuple containing the windowed data, labels, and timestamps.

    """
    x_windows: List[np.ndarray] = []
    labels: List[Any] = []
    times: List[Any] = []

    for t, w in data.resample(f"{winsec}s", origin="start"):

        if len(w) < 1:
            continue

        t = t.to_numpy()

        x = w[ACC_COLS]

        annot = w["annotation"]

        if pd.isna(annot).all():  # skip if annotation is NA
            continue

        if not is_good_window(x, sample_rate * winsec, ACC_COLS):  # skip if bad window
            continue

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unable to sort modes")
            y = (
                anno_dict.loc[annot.dropna(), f"label:{anno_label}"]
                .mode(dropna=False)
                .iloc[0]
            )

        x_windows.append(x.to_numpy())
        labels.append(y)
        times.append(t)

    X = np.stack(x_windows)
    Y = np.stack(labels)
    T = np.stack(times)

    if resample_rate != sample_rate:
        X = resize(X, int(resample_rate * winsec))

    return X, Y, T


def load_all_and_make_windows(
    datafiles: Iterable[str],
    annofile: str,
    out_dir: Optional[str] = None,
    anno_label: str = "Walmsley2020",
    sample_rate: int = 100,
    winsec: int = 30,
    resample_rate: int = 30,
    lowpass_hz: Optional[float] = None,
    downsampling_method: str = "nn",
    n_jobs: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load data from multiple files, create windows, and save the results.

    Args:
        datafiles (list): List of data file paths.
        annofile (str): Path to the annotation file.
        out_dir (str | None): Output directory to save the results. Outputs not saved if None.
        n_jobs (int): Number of parallel jobs.

    Returns:
        tuple: Tuple containing the windowed data, labels, timestamps, and participant IDs.

    """

    def worker(datafile: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if downsampling_method == "nn":
            X, Y, T = make_windows(
                load_data(
                    datafile,
                    sample_rate,
                    resample_rate=resample_rate,
                    lowpass_hz=lowpass_hz,
                ),
                anno_dict,
                anno_label,
                winsec,
                resample_rate,
                resample_rate,
            )
        elif downsampling_method == "linear":
            X, Y, T = make_windows(
                load_data(
                    datafile,
                    sample_rate,
                    lowpass_hz=lowpass_hz,
                ),
                anno_dict,
                anno_label,
                winsec,
                sample_rate,
                resample_rate,
            )
        else:
            raise ValueError("Invalid downsampling method")

        participant_id = os.path.basename(datafile).split(".")[
            0
        ]  # participant ID based on file name
        participant_ids = np.asarray([participant_id] * len(X))
        return X, Y, T, participant_ids

    anno_dict = pd.read_csv(annofile, index_col="annotation", dtype="string")

    window_sets = Parallel(n_jobs=n_jobs)(
        delayed(worker)(datafile)
        for datafile in tqdm(datafiles, desc="Load and making windows: ")
    )
    x_parts, y_parts, time_parts, participant_parts = zip(
        *window_sets
    )

    X = np.vstack(x_parts)
    Y = np.hstack(y_parts)
    T = np.hstack(time_parts)
    P = np.hstack(participant_parts)

    if out_dir:
        info = {
            "sample_rate": sample_rate,
            "winsec": winsec,
            "resample_rate": resample_rate,
            "lowpass_hz": lowpass_hz,
            "downsampling_method": downsampling_method,
            "anno_label": anno_label,
        }

        # Save arrays for future use
        os.makedirs(out_dir, exist_ok=True)
        np.save(f"{out_dir}/X.npy", X)
        np.save(f"{out_dir}/Y.npy", Y)
        np.save(f"{out_dir}/T.npy", T)
        np.save(f"{out_dir}/pid.npy", P)

        with open(f"{out_dir}/info.json", "w") as f:
            json.dump(info, f, indent=4)

    return X, Y, T, P


def make_labels(
    data: pd.DataFrame,
    anno_dict: pd.DataFrame,
    anno_label: str,
    sample_rate: int = 100,
    winsec: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    labels: List[Any] = []
    times: List[Any] = []
    for t, w in data.resample(f"{winsec}s", origin="start"):
        if len(w) < 1:
            continue

        t = t.to_numpy()

        annot = w["annotation"]

        if pd.isna(annot).all():  # skip if annotation is NA
            y = np.nan

        elif not is_good_window(
            w, sample_rate * winsec, ACC_COLS
        ):  # skip if bad window
            y = np.nan

        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Unable to sort modes")
                y = (
                    anno_dict.loc[annot.dropna(), f"label:{anno_label}"]
                    .mode(dropna=False)
                    .iloc[0]
                )

        labels.append(y)
        times.append(t)

    Y = np.stack(labels)
    T = np.stack(times)

    return Y, T


def extract_accelerometer_features(n_jobs: int) -> None:
    def process_file(file_number: int) -> Optional[subprocess.CompletedProcess]:
        filename = f"P{file_number:03}.csv.gz"

        if len(glob(f"data/capture24/bbaa/P{file_number:03}*")) != 4:
            command = f'accProcess data/capture24/{filename} --csvTimeFormat "yyyy-MM-dd HH:mm:ss.SSSSSS" --csvTimeXYZTempColsIndex "0,1,2,3" -o "data/capture24/bbaa" --activityClassification False --deleteIntermediateFiles False'
            process = subprocess.run(command, shell=True, capture_output=True)

            return process
        return None

    Parallel(n_jobs=n_jobs)(
        delayed(process_file)(file_number) for file_number in tqdm(range(1, 152))
    )


def prepare_participant_accelerometer_data(
    pid: int, annotations_file: str, anno_label: str, verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_file_name = f"data/capture24/P{pid:03}.csv.gz"
    features_file_name = f"data/capture24/bbaa/P{pid:03}-epoch.csv.gz"

    raw_file = pd.read_csv(
        raw_file_name,
        index_col="time",
        parse_dates=True,
        dtype={"x": "f4", "y": "f4", "z": "f4", "annotation": str},
    )
    features_file = pd.read_csv(features_file_name, index_col="time")

    if verbose:
        print(
            f"First accelerometer timestamp: {features_file.index[0]}\n"
            + f"First actipy timestamp: {raw_file.index[0]}\n"
            + f"Last accelerometer timestamp: {features_file.index[-1]}\n"
            + f"Last actipy timestamp: {raw_file.index[-1]}\n"
        )

    Y, T = make_labels(
        raw_file,
        pd.read_csv(annotations_file, index_col="annotation", dtype="string"),
        anno_label,
    )

    features = MODEL_CONFIG[anno_label]["rf_features"]

    X = features_file[features].to_numpy()
    Y, T = Y[: len(X)], T[: len(X)]
    P = np.array([f"P{pid:03}"] * len(X))

    mask = ~(pd.isna(Y) | (Y == "nan"))
    X, Y, T, P = X[mask], Y[mask], T[mask], P[mask]

    return X, Y, T, P


def prepare_accelerometer_data(
    annotation_file: str,
    anno_label: str,
    out_dir: Optional[str],
    n_jobs: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    participant_sets = Parallel(n_jobs=n_jobs)(
        delayed(prepare_participant_accelerometer_data)(
            file_number, annotation_file, anno_label
        )
        for file_number in tqdm(range(1, 152))
    )
    x_parts, y_parts, time_parts, participant_parts = zip(
        *participant_sets
    )

    X = np.vstack(x_parts)
    Y = np.hstack(y_parts)
    T = np.hstack(time_parts)
    P = np.hstack(participant_parts)

    if out_dir:
        # Save arrays for future use
        os.makedirs(out_dir, exist_ok=True)
        np.save(f"{out_dir}/X.npy", X)
        np.save(f"{out_dir}/Y.npy", Y)
        np.save(f"{out_dir}/T.npy", T)
        np.save(f"{out_dir}/pid.npy", P)

    return X, Y, T, P


def download_data(
    url: str, zip_path: str, extract_path: str, verbose: bool = True
) -> None:
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)

    if os.path.exists(zip_path):
        if verbose:
            print(f"{zip_path} already exists. Skipping download.")
    else:
        if verbose:
            print(f"Downloading {url}...")
        request.urlretrieve(url, zip_path)

        if verbose:
            print(f"Download complete.\nExtracting {zip_path}...")

    if not os.path.exists(extract_path):
        os.makedirs(extract_path)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_path)

        if verbose:
            print("Extraction complete.")

    else:
        if verbose:
            print(f"{extract_path} already exists. Skipping extraction.")


def make_acc_df(path: str, save_path: str, sample_rate: int = 100) -> None:
    if os.path.exists(save_path):
        print(f"File {save_path} already exists. Skipping generation.")
        return

    X = np.load(os.path.join(path, "X.npy"))
    Y = np.load(os.path.join(path, "Y.npy"))
    pid = np.load(os.path.join(path, "pid.npy"))

    num_samples = X.shape[0] * X.shape[1]
    start_time = pd.Timestamp("2023-01-01 12:00:00")
    time = pd.date_range(
        start=start_time,
        periods=num_samples,
        freq=pd.Timedelta(seconds=1 / sample_rate),
    )

    X_flat = X.reshape(-1, 3)

    Y_repeated = np.repeat(Y, X.shape[1])
    pid_repeated = np.repeat(pid, X.shape[1])

    df = pd.DataFrame(
        {
            "x": X_flat[:, 0],
            "y": X_flat[:, 1],
            "z": X_flat[:, 2],
            "time": time,
            "label": Y_repeated,
            "pid": pid_repeated,
        }
    )

    df.set_index("time", inplace=True)

    df.to_csv(save_path, index=True)
