"""Load a complete scoring CSV without coercing IDs or invalid values."""

import csv
import re

import numpy as np
import pandas as pd

from src.data_pipeline import FEATURES, ID


COLUMNS = (ID, *FEATURES)
INTEGER_TEXT = re.compile(r"[0-9]{1,16}")


class InputError(ValueError):
    pass


def parse_value(field, cell, line):
    value = cell.strip()
    if not value:
        return np.nan
    if not INTEGER_TEXT.fullmatch(value) or int(value) > 2**53 - 1:
        raise InputError(f"Line {line}: {field} must be a nonnegative whole number or blank.")
    number = int(value)
    if field == "complains" and number not in {0, 1}:
        raise InputError(f"Line {line}: complains must be 0, 1 or blank.")
    return number


def read_batch(path):
    keys, seen, values = [], set(), []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            headings = next(reader, [])
            if len(headings) != len(COLUMNS) or set(headings) != set(COLUMNS):
                raise InputError("CSV must contain customer_id and the nine documented features once.")
            for row in reader:
                if len(row) != len(headings):
                    raise InputError(f"Line {reader.line_num}: incorrect field count.")
                entry = dict(zip(headings, row))
                key = entry[ID]
                if not key.strip() or key in seen:
                    raise InputError(f"Line {reader.line_num}: IDs must be nonblank and unique.")
                seen.add(key)
                keys.append(key)
                values.append([parse_value(field, entry[field], reader.line_num) for field in FEATURES])
    except (UnicodeError, csv.Error) as error:
        raise InputError("Input is not a well-formed UTF-8 CSV.") from error
    if not keys:
        raise InputError("Scoring CSV contains no records.")
    return keys, pd.DataFrame(values, columns=list(FEATURES), dtype=float)
