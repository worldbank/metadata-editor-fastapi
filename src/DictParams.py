from pydantic import BaseModel, field_validator
from typing import List, Optional, Dict, Any
from src.UserMissings import UserMissings
from src.WeightsColumns import WeightsColumns


class DictParams(BaseModel):
    """Parameters for generating data dictionary"""

    file_path: str
    var_names: List = []
    weights: List[WeightsColumns] = []

    @field_validator("weights", mode="after")
    @classmethod
    def filter_weights_field_eq_weight_field(cls, v: List[WeightsColumns]) -> List[WeightsColumns]:
        """Remove any weight where field == weight_field (degenerate case)."""
        if not v:
            return v
        return [w for w in v if w.field != w.weight_field]
    missings: Optional[Dict[str, Any]] = {}  # Allow None values
    dtypes: Dict[str, Any] = {}
    value_labels: Dict[str, Any] = {}
    name_labels: Dict[str, Any] = {}
    categorical: List[str] = []
    # Frequency lists are skipped rather than truncated; see src/utils/categorical.py.
    # The editor states these; 0 means unlimited.
    frequency_auto_limit: int = 5000
    frequency_max_limit: int = 10000
    export_format: str = "csv"
    export_options: Optional[Dict[str, Any]] = {}  # format-specific options (e.g. {"version": 14} for Stata)
    output_filename: Optional[str] = None  # desired output filename (without extension); defaults to source file's base name
    output_folder: Optional[str] = None  # folder for the exported file; defaults to a tmp folder next to the source file
    exclude_fields: List[str] = []  # field names to remove from exported file
    # Date variables for export: {name: {"category": "date|datetime|time", "name": "%td",
    # "source_name": "%td"}}; see src/utils/date_export.py.
    date_formats: Dict[str, Dict[str, Any]] = {}
    # Numeric display formats for Stata/SPSS export: {name: "%04.0f" | "N4" | "F8.2" | ...},
    # the stored or user-edited format; see src/utils/display_formats.py.
    display_formats: Dict[str, str] = {}
