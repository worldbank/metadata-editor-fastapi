"""Read Stata .dta files with pyreadstat, falling back to pandas when decoding fails."""

from __future__ import annotations

import re
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pandas as pd
import pyreadstat

from src.utils.date_formats import date_category

logger = logging.getLogger(__name__)

DEFAULT_ENCODINGS = [
    None,
    "utf-8",
    "latin1",
    "cp1252",
    "iso-8859-1",
    "cp850",
    "windows-1252",
]

DEFAULT_CHUNK_SIZE = int(os.environ.get("DTA_CHUNK_SIZE", "50000"))
MAX_ROWS_FULL_READ = int(os.environ.get("DTA_MAX_ROWS_FULL_READ", "500000"))
MAX_FILE_SIZE_FULL_READ = int(
    os.environ.get("DTA_MAX_FILE_SIZE_FULL_READ", str(200 * 1024 * 1024))
)
DEFAULT_MEMORY_BUDGET_BYTES = int(
    os.environ.get("DTA_MEMORY_BUDGET_BYTES", str(1024 * 1024 * 1024))
)
BYTES_PER_CELL_OBJECT = 8
BYTES_PER_CELL_NUMERIC = 8

_STATA_TYPE_TO_READSTAT = {
    "b": "int8",
    "h": "int16",
    "l": "int32",
    "f": "float",
    "d": "double",
    "byte": "int8",
    "int": "int16",
    "long": "int32",
    "float": "float",
    "double": "double",
}


def estimate_dta_memory_bytes(
    rows: int, cols: int, user_missing: bool = True
) -> int:
    """Rough in-memory estimate for a fully loaded DataFrame."""
    bytes_per_cell = BYTES_PER_CELL_OBJECT if user_missing else BYTES_PER_CELL_NUMERIC
    return rows * cols * bytes_per_cell


def should_use_chunked_read(
    file_path: str,
    meta: object | None = None,
    usecols: list[str] | None = None,
    user_missing: bool = True,
) -> bool:
    """Return True when the file should be processed in chunks instead of a full read."""
    if meta is None:
        _, meta = read_dta(
            file_path,
            metadataonly=True,
            usecols=usecols,
            user_missing=user_missing,
        )

    rows = meta.number_rows
    cols = meta.number_columns
    file_size = os.path.getsize(file_path)

    if rows >= MAX_ROWS_FULL_READ:
        logger.debug(
            "Using chunked read for %s: rows %s >= %s",
            file_path,
            rows,
            MAX_ROWS_FULL_READ,
        )
        return True
    if file_size >= MAX_FILE_SIZE_FULL_READ:
        logger.debug(
            "Using chunked read for %s: size %s >= %s",
            file_path,
            file_size,
            MAX_FILE_SIZE_FULL_READ,
        )
        return True
    estimated = estimate_dta_memory_bytes(rows, cols, user_missing)
    if estimated >= DEFAULT_MEMORY_BUDGET_BYTES:
        logger.debug(
            "Using chunked read for %s: estimated memory %s >= %s",
            file_path,
            estimated,
            DEFAULT_MEMORY_BUDGET_BYTES,
        )
        return True
    return False


def _require_dta_file(file_path: str) -> None:
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist!")


@contextmanager
def dta_read_snapshot(file_path: str):
    """Yield the original DTA path for chunked reads.

    Do not copy or hard-link: large files cannot fit on a small /tmp, and the
    source file is expected to remain in place for the duration of the job.
    """
    _require_dta_file(file_path)
    yield file_path


def _pandas_dtype_to_readstat(dtype) -> str:
    kind = dtype.kind
    if kind == "i":
        if dtype.itemsize <= 1:
            return "int8"
        if dtype.itemsize <= 2:
            return "int16"
        if dtype.itemsize <= 4:
            return "int32"
        return "int64"
    if kind == "f":
        return "double" if dtype.itemsize >= 8 else "float"
    if kind in ("O", "U", "S"):
        return "string"
    return "string"


def _stata_type_to_readstat(typ) -> str:
    if isinstance(typ, int):
        return "string"
    return _STATA_TYPE_TO_READSTAT.get(typ, "string")


def _normalize_value_labels(value_labels: dict | None) -> dict:
    if not value_labels:
        return {}
    normalized = {}
    for var, labels in value_labels.items():
        normalized[var] = {
            (int(k) if hasattr(k, "item") else k): v for k, v in labels.items()
        }
    return normalized


def _meta_from_stata_reader(
    reader: pd.io.stata.StataReader,
    df: pd.DataFrame | None = None,
    usecols: list[str] | None = None,
) -> SimpleNamespace:
    reader._ensure_open()
    varlist = list(reader._varlist)
    fmtlist = list(reader._fmtlist)
    typlist = list(reader._typlist)
    var_labels = reader.variable_labels()
    value_labels = _normalize_value_labels(reader.value_labels())

    if usecols:
        selected = [name for name in varlist if name in usecols]
    else:
        selected = varlist

    index_by_name = {name: idx for idx, name in enumerate(varlist)}
    column_names_to_labels = {
        name: var_labels.get(name, "") for name in selected
    }
    readstat_variable_types = {}
    original_variable_types = {}
    variable_display_width = {}

    for name in selected:
        idx = index_by_name[name]
        readstat_variable_types[name] = _stata_type_to_readstat(typlist[idx])
        original_variable_types[name] = fmtlist[idx]
        if df is not None and name in df.columns:
            readstat_variable_types[name] = _pandas_dtype_to_readstat(df[name].dtype)
            if readstat_variable_types[name] == "string":
                original_variable_types[name] = f"str{df[name].astype(str).str.len().max() or 1}"
        variable_display_width[name] = 0

    number_rows = reader._nobs if df is None else len(df)
    number_columns = len(selected)

    filtered_value_labels = {
        name: value_labels[name]
        for name in selected
        if name in value_labels
    }

    return SimpleNamespace(
        column_names=selected,
        column_names_to_labels=column_names_to_labels,
        number_rows=number_rows,
        number_columns=number_columns,
        variable_value_labels=filtered_value_labels,
        readstat_variable_types=readstat_variable_types,
        original_variable_types=original_variable_types,
        variable_measure={name: "unknown" for name in selected},
        variable_display_width=variable_display_width,
        missing_user_values={},
    )


def _read_dta_pandas(
    file_path: str,
    metadataonly: bool = False,
    usecols: list[str] | None = None,
) -> tuple[pd.DataFrame, SimpleNamespace]:
    columns = list(usecols) if usecols else None

    with pd.io.stata.StataReader(file_path) as reader:
        if metadataonly:
            meta = _meta_from_stata_reader(reader, df=None, usecols=columns)
            df = pd.DataFrame(columns=meta.column_names)
            return df, meta

        df = pd.read_stata(
            file_path,
            convert_dates=False,
            convert_categoricals=False,
            convert_missing=False,
            columns=columns,
        )
        meta = _meta_from_stata_reader(reader, df=df, usecols=columns)
        return df, meta


def _is_unicode_error(exc: Exception) -> bool:
    return isinstance(exc, (UnicodeDecodeError, UnicodeError))


def _is_date_conversion_error(exc: Exception) -> bool:
    """True when pyreadstat/pandas cannot decode Stata date missings (e.g. days=-2147483648)."""
    if isinstance(exc, OverflowError):
        return True
    msg = str(exc)
    return "must have magnitude" in msg and "days=" in msg


def _is_chr_conversion_error(exc: Exception) -> bool:
    """True when pyreadstat cannot map a Stata extended-missing code to a letter."""
    return isinstance(exc, ValueError) and "chr() arg not in range" in str(exc)


def _is_readstat_encoding_error(exc: Exception) -> bool:
    """True when libreadstat cannot transcode a string (e.g. latin-1 bytes in a UTF-8 file)."""
    return isinstance(exc, pyreadstat.ReadstatError) and "invalid byte sequence" in str(exc)


def _is_recoverable_decode_error(exc: Exception) -> bool:
    return (
        _is_unicode_error(exc)
        or _is_date_conversion_error(exc)
        or _is_chr_conversion_error(exc)
        or _is_readstat_encoding_error(exc)
    )


def _probe_pyreadstat_read(
    file_path: str,
    kwargs: dict,
    *,
    require_data_sample: bool = True,
) -> None:
    """Raise if pyreadstat cannot read metadata (and optionally one data row)."""
    meta_kwargs = dict(kwargs)
    meta_kwargs["metadataonly"] = True
    pyreadstat.read_dta(file_path, **meta_kwargs)

    if not require_data_sample:
        return

    sample_kwargs = dict(kwargs)
    sample_kwargs["metadataonly"] = False
    sample_kwargs["row_offset"] = 0
    sample_kwargs["row_limit"] = 1
    pyreadstat.read_dta(file_path, **sample_kwargs)


_STATA_DAY_CUSTOM = re.compile(r"^%-?td.+")
_STATA_CLOCK_CUSTOM = re.compile(r"^%-?t[cC].+")


def custom_date_formats(original_variable_types: dict) -> tuple[list[str], list[str]]:
    """Stata day / clock formats with a display part (e.g. %tcCCYY-NN-DD_HH:MM:SS).

    pyreadstat converts only the Stata formats it knows; others come back as raw day or
    millisecond counts. These lists go to its extra_date_formats / extra_datetime_formats.
    Time-of-day clocks (%tcHH:MM:SS) are left out: pyreadstat already reads them as times.
    """
    dates, datetimes = set(), set()
    for fmt in (original_variable_types or {}).values():
        if not isinstance(fmt, str):
            continue
        fmt = fmt.strip()
        if _STATA_DAY_CUSTOM.match(fmt) and date_category(fmt) == "date":
            dates.add(fmt)
        elif _STATA_CLOCK_CUSTOM.match(fmt) and date_category(fmt) == "datetime":
            datetimes.add(fmt)
    return sorted(dates), sorted(datetimes)


def _with_custom_date_formats(file_path: str, kwargs: dict) -> dict:
    """kwargs plus the file's custom Stata date formats, if reading still works with them."""
    try:
        meta_kwargs = dict(kwargs)
        meta_kwargs["metadataonly"] = True
        meta_kwargs["usecols"] = None
        _, meta = pyreadstat.read_dta(file_path, **meta_kwargs)
        dates, datetimes = custom_date_formats(getattr(meta, "original_variable_types", {}))
    except Exception:  # metadata already read once by the probe; keep what worked
        return kwargs
    if not dates and not datetimes:
        return kwargs
    extended = dict(kwargs)
    if dates:
        extended["extra_date_formats"] = dates
    if datetimes:
        extended["extra_datetime_formats"] = datetimes
    try:
        _probe_pyreadstat_read(file_path, extended, require_data_sample=True)
    except Exception as e:
        logger.warning("Custom Stata date formats not usable for %s (%s); read as numbers", file_path, e)
        return kwargs
    return extended


def _resolve_pyreadstat_kwargs(
    file_path: str,
    usecols: list[str] | None = None,
    user_missing: bool = True,
    encodings: list[str | None] | None = None,
) -> dict | None:
    """Probe encodings with metadata and a one-row data sample; return kwargs that work."""
    encodings_to_try = encodings or DEFAULT_ENCODINGS
    last_error: Exception | None = None
    saw_recoverable_error = False

    for missing_flag in (True, False) if user_missing else (False,):
        for encoding in encodings_to_try:
            kwargs = {
                "metadataonly": False,
                "usecols": usecols,
                "user_missing": missing_flag,
            }
            if encoding is not None:
                kwargs["encoding"] = encoding
            try:
                _probe_pyreadstat_read(file_path, kwargs, require_data_sample=True)
                return _with_custom_date_formats(file_path, kwargs)
            except UnicodeDecodeError as e:
                saw_recoverable_error = True
                last_error = e
            except (UnicodeError, OverflowError, pyreadstat.ReadstatError, ValueError) as e:
                last_error = e
                if _is_recoverable_decode_error(e):
                    saw_recoverable_error = True

    if saw_recoverable_error:
        return None

    raise last_error if last_error else RuntimeError(f"Failed to read DTA file: {file_path}")


def read_dta(
    file_path: str,
    metadataonly: bool = False,
    usecols: list[str] | None = None,
    user_missing: bool = True,
    encodings: list[str | None] | None = None,
) -> tuple[pd.DataFrame, object]:
    """Read a Stata .dta file, falling back to pandas when pyreadstat cannot decode it."""
    kwargs = _resolve_pyreadstat_kwargs(
        file_path,
        usecols=usecols,
        user_missing=user_missing,
        encodings=encodings,
    )
    if kwargs is not None:
        read_kwargs = dict(kwargs)
        read_kwargs["metadataonly"] = metadataonly
        if kwargs.get("user_missing") is False and user_missing:
            logger.debug("Read DTA file with user_missing=False: %s", file_path)
        try:
            return pyreadstat.read_dta(file_path, **read_kwargs)
        except (UnicodeDecodeError, UnicodeError, OverflowError) as e:
            logger.warning(
                "pyreadstat failed to decode DTA values for %s (%s); using pandas.read_stata",
                file_path,
                e,
            )
        except pyreadstat.ReadstatError as e:
            if not _is_readstat_encoding_error(e):
                raise
            logger.warning(
                "pyreadstat failed to decode DTA values for %s (%s); using pandas.read_stata",
                file_path,
                e,
            )
        except ValueError as e:
            if not (_is_date_conversion_error(e) or _is_chr_conversion_error(e)):
                raise
            logger.warning(
                "pyreadstat failed to decode DTA values for %s (%s); using pandas.read_stata",
                file_path,
                e,
            )

    logger.warning(
        "pyreadstat failed to decode DTA file %s; using pandas.read_stata",
        file_path,
    )
    return _read_dta_pandas(file_path, metadataonly=metadataonly, usecols=usecols)


def _convert_mixed_column(series: pd.Series) -> pd.Series:
    def try_convert(x):
        try:
            if isinstance(x, float) and x.is_integer():
                return int(x)
            return int(str(x)) if str(x).lstrip("-").isdigit() else x
        except (ValueError, TypeError):
            return x

    return series.apply(try_convert)


def _apply_encoding(kwargs: dict, encoding: str | None) -> dict:
    out = dict(kwargs)
    if encoding is None:
        out.pop("encoding", None)
    else:
        out["encoding"] = encoding
    return out


def _encoding_attempts(
    current: str | None,
    encodings: list[str | None] | None = None,
) -> list[str | None]:
    ordered: list[str | None] = []
    for encoding in (current, *(encodings or DEFAULT_ENCODINGS)):
        if encoding not in ordered:
            ordered.append(encoding)
    return ordered


def _iter_dta_chunks_pandas(
    file_path: str,
    chunksize: int,
    usecols: list[str] | None = None,
    start_offset: int = 0,
) -> Iterator[tuple[pd.DataFrame, SimpleNamespace]]:
    columns = list(usecols) if usecols else None
    with pd.io.stata.StataReader(file_path) as reader:
        meta = _meta_from_stata_reader(reader, df=None, usecols=columns)
        expected_rows = meta.number_rows
        row_offset = 0
        chunk_index = 0
        if start_offset:
            if start_offset > expected_rows:
                raise RuntimeError(
                    f"Cannot skip to offset {start_offset} for {file_path}: "
                    f"file has {expected_rows} rows"
                )
            remaining_skip = start_offset
            while remaining_skip > 0:
                _require_dta_file(file_path)
                skip_n = min(chunksize, remaining_skip)
                skipped = reader.read(
                    skip_n,
                    convert_dates=False,
                    convert_categoricals=False,
                    convert_missing=False,
                    columns=columns,
                )
                if skipped is None or skipped.empty:
                    break
                row_offset += len(skipped)
                remaining_skip -= len(skipped)
                if len(skipped) < skip_n:
                    break
            if row_offset != start_offset:
                raise RuntimeError(
                    f"Failed to skip to offset {start_offset} in pandas DTA read "
                    f"for {file_path}: landed at {row_offset}"
                )
        while row_offset < expected_rows:
            _require_dta_file(file_path)
            try:
                chunk = reader.read(
                    chunksize,
                    convert_dates=False,
                    convert_categoricals=False,
                    convert_missing=False,
                    columns=columns,
                )
            except StopIteration:
                break
            if chunk is None or chunk.empty:
                break
            if columns:
                chunk = chunk[[name for name in columns if name in chunk.columns]]
            chunk_index += 1
            logger.info(
                "Read DTA chunk %s for %s (pandas): %s rows (offset %s, cumulative %s/%s)",
                chunk_index,
                file_path,
                len(chunk),
                row_offset,
                row_offset + len(chunk),
                expected_rows,
            )
            yield chunk, meta
            row_offset += len(chunk)
            if len(chunk) < chunksize:
                break
    if row_offset < expected_rows:
        raise RuntimeError(
            f"Incomplete DTA read for {file_path}: read {row_offset} rows, "
            f"expected {expected_rows}"
        )


def prepare_dta_dataframe(df: pd.DataFrame, meta: object) -> pd.DataFrame:
    """Apply dtype/missing conversions for typed export (Stata/SPSS), not CSV.

    Not used by write_dta_to_csv; CSV has no types and to_csv stringifies as read.
    See ExportDatafile for mixed-column cleanup on non-CSV export formats.
    """
    df = df.convert_dtypes()
    missing_user_values = getattr(meta, "missing_user_values", None) or {}
    for col in df.columns:
        if col in missing_user_values:
            df[col] = _convert_mixed_column(df[col])
    return df


def _read_dta_chunk_pyreadstat(
    file_path: str,
    chunk_kwargs: dict,
    *,
    row_offset: int,
) -> tuple[pd.DataFrame, object]:
    """Read one pyreadstat chunk, retrying with user_missing=False on chr() errors."""
    try:
        return pyreadstat.read_dta(file_path, **chunk_kwargs)
    except ValueError as e:
        if not _is_chr_conversion_error(e) or not chunk_kwargs.get("user_missing"):
            raise
        logger.warning(
            "pyreadstat user_missing=True failed at offset %s for %s (%s); "
            "retrying chunk with user_missing=False",
            row_offset,
            file_path,
            e,
        )
        retry_kwargs = dict(chunk_kwargs)
        retry_kwargs["user_missing"] = False
        return pyreadstat.read_dta(file_path, **retry_kwargs)


def _read_dta_chunk_with_encoding_retry(
    file_path: str,
    chunk_kwargs: dict,
    *,
    row_offset: int,
    encodings: list[str | None] | None = None,
) -> tuple[pd.DataFrame, object, dict]:
    """Read a chunk, retrying encodings when libreadstat hits invalid byte sequences.

    The first-row encoding probe can succeed while a later chunk fails, so keep
    trying the remaining encodings and return the kwargs that worked.
    """
    current_encoding = chunk_kwargs.get("encoding")
    last_error: Exception | None = None

    for encoding in _encoding_attempts(current_encoding, encodings):
        attempt = _apply_encoding(chunk_kwargs, encoding)
        try:
            df, meta = _read_dta_chunk_pyreadstat(
                file_path, attempt, row_offset=row_offset
            )
            if encoding != current_encoding:
                logger.warning(
                    "pyreadstat encoding %r failed at offset %s for %s (%s); "
                    "continuing with encoding %r",
                    current_encoding,
                    row_offset,
                    file_path,
                    last_error,
                    encoding,
                )
            return df, meta, attempt
        except (UnicodeError, pyreadstat.ReadstatError) as e:
            last_error = e
            if not (_is_unicode_error(e) or _is_readstat_encoding_error(e)):
                raise
            logger.debug(
                "pyreadstat encoding %r failed at offset %s for %s: %s",
                encoding,
                row_offset,
                file_path,
                e,
            )

    raise last_error if last_error else RuntimeError(
        f"Failed to read DTA chunk at offset {row_offset}: {file_path}"
    )


def _iter_dta_chunks_pyreadstat(
    file_path: str,
    chunksize: int,
    read_kwargs: dict,
    usecols: list[str] | None = None,
    encodings: list[str | None] | None = None,
) -> Iterator[tuple[pd.DataFrame, object]]:
    """Read a DTA file in chunks using explicit row_offset / row_limit."""
    meta_kwargs = dict(read_kwargs)
    meta_kwargs["metadataonly"] = True
    meta_kwargs["usecols"] = usecols
    try:
        _, meta = pyreadstat.read_dta(file_path, **meta_kwargs)
    except (OverflowError, ValueError, UnicodeError, pyreadstat.ReadstatError) as e:
        if not _is_recoverable_decode_error(e):
            raise
        logger.warning(
            "pyreadstat metadata read failed for %s (%s); using pandas.read_stata",
            file_path,
            e,
        )
        yield from _iter_dta_chunks_pandas(file_path, chunksize, usecols=usecols)
        return

    expected_rows = meta.number_rows
    row_offset = 0
    chunk_index = 0
    active_kwargs = dict(read_kwargs)

    while row_offset < expected_rows:
        _require_dta_file(file_path)
        chunk_kwargs = dict(active_kwargs)
        chunk_kwargs["metadataonly"] = False
        chunk_kwargs["usecols"] = usecols
        chunk_kwargs["row_offset"] = row_offset
        chunk_kwargs["row_limit"] = chunksize

        try:
            df, _chunk_meta, used_kwargs = _read_dta_chunk_with_encoding_retry(
                file_path,
                chunk_kwargs,
                row_offset=row_offset,
                encodings=encodings,
            )
        except (OverflowError, ValueError, UnicodeError, pyreadstat.ReadstatError) as e:
            if not _is_recoverable_decode_error(e):
                raise
            logger.warning(
                "pyreadstat chunk read failed at offset %s for %s (%s); "
                "using pandas.read_stata for remaining rows",
                row_offset,
                file_path,
                e,
            )
            yield from _iter_dta_chunks_pandas(
                file_path,
                chunksize,
                usecols=usecols,
                start_offset=row_offset,
            )
            return

        if used_kwargs.get("encoding") != active_kwargs.get("encoding"):
            active_kwargs = _apply_encoding(active_kwargs, used_kwargs.get("encoding"))
        if used_kwargs.get("user_missing") != active_kwargs.get("user_missing"):
            active_kwargs["user_missing"] = used_kwargs.get("user_missing")

        if df is None or len(df) == 0:
            logger.warning(
                "Empty chunk at offset %s for %s (expected %s rows total)",
                row_offset,
                file_path,
                expected_rows,
            )
            break

        chunk_index += 1
        logger.info(
            "Read DTA chunk %s for %s: %s rows (offset %s, cumulative %s/%s)",
            chunk_index,
            file_path,
            len(df),
            row_offset,
            row_offset + len(df),
            expected_rows,
        )
        yield df, meta

        row_offset += len(df)
        if len(df) < chunksize:
            break

    if row_offset < expected_rows:
        raise RuntimeError(
            f"Incomplete DTA read for {file_path}: read {row_offset} rows, "
            f"expected {expected_rows}"
        )


def iter_dta_chunks(
    file_path: str,
    chunksize: int = DEFAULT_CHUNK_SIZE,
    usecols: list[str] | None = None,
    user_missing: bool = True,
    encodings: list[str | None] | None = None,
) -> Iterator[tuple[pd.DataFrame, object]]:
    """Yield (chunk, meta) pairs for a DTA file."""
    read_kwargs = _resolve_pyreadstat_kwargs(
        file_path,
        usecols=usecols,
        user_missing=user_missing,
        encodings=encodings,
    )
    if read_kwargs is None:
        logger.info("Using pandas StataReader chunks for %s", file_path)
        yield from _iter_dta_chunks_pandas(file_path, chunksize, usecols=usecols)
        return

    yield from _iter_dta_chunks_pyreadstat(
        file_path,
        chunksize,
        read_kwargs,
        usecols=usecols,
        encodings=encodings,
    )


def _validate_exported_row_count(
    rows_written: int,
    expected_rows: int,
    file_path: str,
) -> None:
    if rows_written != expected_rows:
        raise RuntimeError(
            f"DTA export incomplete for {file_path}: wrote {rows_written} rows, "
            f"expected {expected_rows}"
        )


def write_dta_to_csv(
    file_path: str,
    csv_filepath: str,
    user_missing: bool = True,
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> None:
    """Write a DTA file to CSV using a full read or chunked streaming."""
    _require_dta_file(file_path)
    _, meta = read_dta(
        file_path,
        metadataonly=True,
        user_missing=user_missing,
    )
    expected_rows = meta.number_rows

    if should_use_chunked_read(file_path, meta=meta, user_missing=user_missing):
        logger.info(
            "Writing DTA to CSV in chunks: %s (%s rows expected)",
            file_path,
            expected_rows,
        )
        rows_written = 0
        first = True
        try:
            with dta_read_snapshot(file_path) as stable_path:
                for chunk, chunk_meta in iter_dta_chunks(
                    stable_path,
                    chunksize=chunksize,
                    user_missing=user_missing,
                ):
                    # CSV has no types; to_csv stringifies values as read from pyreadstat.
                    # prepare_dta_dataframe (convert_dtypes + mixed-column cleanup) is only
                    # needed when re-exporting to Stata/SPSS — see ExportDatafile.
                    # Skipped here to avoid per-chunk CPU cost with no meaningful CSV benefit.
                    # chunk = prepare_dta_dataframe(chunk, chunk_meta)
                    chunk.to_csv(
                        csv_filepath,
                        mode="w" if first else "a",
                        header=first,
                        index=False,
                    )
                    rows_written += len(chunk)
                    logger.info(
                        "Wrote DTA CSV chunk for %s: %s rows (cumulative %s/%s)",
                        file_path,
                        len(chunk),
                        rows_written,
                        expected_rows,
                    )
                    first = False
        except Exception:
            if (
                rows_written > 0
                and rows_written < expected_rows
                and os.path.exists(csv_filepath)
            ):
                try:
                    os.unlink(csv_filepath)
                    logger.warning(
                        "Removed incomplete CSV after failed export: %s (%s/%s rows)",
                        csv_filepath,
                        rows_written,
                        expected_rows,
                    )
                except OSError:
                    pass
            raise
        if rows_written == 0:
            raise RuntimeError(f"No data read from DTA file: {file_path}")
        _validate_exported_row_count(rows_written, expected_rows, file_path)
        return

    df, meta = read_dta(file_path, user_missing=user_missing)
    # See chunked path above: no prepare_dta_dataframe before CSV write.
    # df = prepare_dta_dataframe(df, meta)
    df.to_csv(csv_filepath, index=False)
    _validate_exported_row_count(len(df), expected_rows, file_path)
