from pathlib import Path
import pandas as pd

DEFAULT_EXCEL_PATH = Path(__file__).resolve().parent / "sample.xlsx"


def load_excel_sheets(path=DEFAULT_EXCEL_PATH):
    """Read all sheets from an Excel workbook into a dict of DataFrames."""
    excel_path = Path(path)
    if not excel_path.is_file():
        raise FileNotFoundError(f"Excel file not found: {excel_path}")
    return pd.read_excel(excel_path, sheet_name=None)


if __name__ == "__main__":
    sheets = load_excel_sheets()
    print("Sheet names:", list(sheets.keys()))
    for name, df in sheets.items():
        print(f"\n--- {name} ---")
        print(df)