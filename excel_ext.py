import pandas as pd

path = "/Users/chetansingh/Desktop/GenAI/lect03"
df = pd.read_excel(path)
print(df)

print(dir(pd))

sheets = pd.read_excel(path,sheet_name=None)

#Display all sheet names
print(sheets.keys())