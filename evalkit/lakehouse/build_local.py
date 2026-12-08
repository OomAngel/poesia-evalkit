"""Build the same tables locally as Delta folders (no Databricks needed).

    conda run -n lakehouse python -m evalkit.lakehouse.build_local evalkit/out/exports/<export_id> [--to evalkit/out/delta]

Uses the ``lakehouse`` env of ``databricks/environment.yml`` (Java 21, PySpark 4.0, Delta 4.0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))  # the repository root, for evalkit

from evalkit.core import tables as poesia_tables  # noqa: E402


def spark_session():
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    b = (
        SparkSession.builder.appName("poesia-tables")
        .master("local[2]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"
        )
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
    )
    return configure_spark_with_delta_pip(b).getOrCreate()


def build(spark, export: Path, to: Path) -> dict[str, int]:
    """Every table from one export folder, written as a Delta folder under ``to``; rows per table."""
    tables = poesia_tables.build_all(spark, str(export.parent), export.name)
    counts = {}
    for name, df in tables.items():
        path = str(to / name)
        df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(path)
        counts[name] = spark.read.format("delta").load(path).count()
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path, help="an export folder of export_mlflow.py")
    ap.add_argument("--to", type=Path, default=REPO / "evalkit" / "out" / "delta")
    a = ap.parse_args()
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    for name, rows in build(spark, a.export, a.to).items():
        print(f"{name}: {rows} rows")
    spark.stop()


if __name__ == "__main__":
    main()
