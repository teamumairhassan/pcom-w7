"""Merge several training CSVs (same schema) into one file without duplicate package versions.
Usage: python merge_datasets.py out.csv in1.csv in2.csv ...
Rows are de-duplicated on `purl`; the first occurrence (in the order of the arguments) is kept.
The shipped data/merged_dataset.csv was built with this order:
  dataset_clean_vul.csv, dataset__2_.csv, dataset__3_.csv, dataset___4.csv
(32,391 rows in -> 31,074 unique purls out)."""
import sys, pandas as pd
out, ins = sys.argv[1], sys.argv[2:]
a = pd.concat([pd.read_csv(f, low_memory=False) for f in ins], ignore_index=True)
m = a.drop_duplicates("purl", keep="first").reset_index(drop=True)
m.to_csv(out, index=False)
print(len(a), "rows in ->", len(m), "unique purls out")
