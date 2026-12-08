"""PoesIA evaluation tables: bronze -> silver -> gold, in plain PySpark.

The same functions run locally (``evalkit/lakehouse/build_local.py``, Delta on disk, and the tests) and in
the Lakeflow pipeline (``databricks/src/pipeline.py``, Unity Catalog tables). Input is one export
folder of ``evalkit/lakehouse/export_mlflow.py``.

* bronze: the exported rows as they came, plus the export id and the load time.
* silver: typed rows that pass their checks; failures go to ``silver_rejects`` with the reason,
  never silently dropped.
* gold: ``gold_eval_by_language`` (one row per evaluated run and language, the last logged value
  of each quality metric), ``gold_training_curves`` (loss by step) and ``gold_quality`` (rows in,
  passed and rejected per table).
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

BRONZE_TABLES = ("experiments", "runs", "metrics", "params", "tags", "model_versions")
LANGUAGES = ("es", "en", "it", "de", "fr")
QUALITY_METRICS = (
    "metre_pass_rate",
    "rhyme_accuracy",
    "line_count_accuracy",
    "syllable_abs_dev",
    "poems",
)
# Run settings promoted from params to columns of silver_runs (the rest stay in silver_params).
RUN_PARAMS = (
    "base_model",
    "adapter",
    "model",
    "quantization",
    "lora_r",
    "lora_alpha",
    "seed",
    "samples",
    "config",
)
CURVE_METRICS = ("loss", "eval_loss", "train_loss", "learning_rate", "grad_norm")


def read_bronze_table(
    spark: SparkSession, export_dir: str, export_id: str, table: str
) -> DataFrame:
    """One exported table as it came, with lineage columns."""
    df = spark.read.json(f"{export_dir}/{export_id}/{table}.jsonl")
    return df.withColumn("_export_id", F.lit(export_id)).withColumn(
        "_loaded_at", F.current_timestamp()
    )


def read_bronze(spark: SparkSession, export_dir: str, export_id: str) -> dict[str, DataFrame]:
    """One DataFrame per exported table, with lineage columns."""
    return {t: read_bronze_table(spark, export_dir, export_id, t) for t in BRONZE_TABLES}


# The silver checks, defined once. Each rule: (name, SQL condition a good row meets, the reason recorded
# when it fails). build_silver (local runs, tests) applies them as reject reasons; the Lakeflow pipeline
# (src/pipeline.py) applies the same rules as expectations and keeps the failed rows in silver_rejects.
RULES: dict[str, list[tuple[str, str, str]]] = {
    "metrics": [
        ("known run", "_run_known", "metric of an unknown run"),
        (
            "numeric value",
            "value IS NOT NULL AND NOT coalesce(is_nan, false) AND NOT isnan(value)",
            "value is not a number",
        ),
        ("has key", "key IS NOT NULL", "metric without a key"),
    ],
    "runs": [
        ("has id", "run_id IS NOT NULL", "run without an id"),
        ("known experiment", "experiment IS NOT NULL", "run of an unknown experiment"),
    ],
}
SILVER_METRIC_COLUMNS = ("run_id", "key", "value", "step", "logged_at", "_export_id")


def all_rules(table: str) -> str:
    """One SQL condition that a row meets when it passes every rule of ``table``."""
    return " AND ".join(f"coalesce(({cond}), false)" for _, cond, _ in RULES[table])


def failure_reason(table: str) -> F.Column:
    """The reason of the first rule a row fails, or null when it passes them all."""
    reason = F.lit(None).cast("string")
    for _, cond, why in reversed(RULES[table]):
        reason = F.when(~F.coalesce(F.expr(f"({cond})"), F.lit(False)), F.lit(why)).otherwise(
            reason
        )
    return reason


def rejects_of(df: DataFrame, table: str) -> DataFrame:
    """The rows of ``df`` that fail a rule of ``table``, as silver_rejects rows with the reason."""
    failed = df.withColumn("_reason", failure_reason(table)).filter(F.col("_reason").isNotNull())
    return failed.select(
        F.lit(table).alias("table"),
        F.col("_reason").alias("reason"),
        F.to_json(F.struct(*[c for c in df.columns if not c.startswith("_")])).alias("row"),
        "_export_id",
    )


def metrics_to_check(metrics: DataFrame, runs: DataFrame) -> DataFrame:
    """Typed metric rows with ``_run_known``, before the rules."""
    runs_ids = runs.select(F.col("run_uuid").cast("string").alias("_rid")).distinct()
    m = metrics.select(
        F.col("run_uuid").cast("string").alias("run_id"),
        F.col("key").cast("string").alias("key"),
        F.col("value").cast("double").alias("value"),
        F.col("step").cast("long").alias("step"),
        (F.col("timestamp").cast("long") / 1000).cast("timestamp").alias("logged_at"),
        F.col("is_nan").cast("boolean").alias("is_nan"),
        "_export_id",
    )
    return (
        m.join(runs_ids, m.run_id == runs_ids._rid, "left")
        .withColumn("_run_known", F.col("_rid").isNotNull())
        .drop("_rid")
    )


def runs_to_check(runs: DataFrame, experiments: DataFrame) -> DataFrame:
    """Typed run rows joined to their experiment's name, before the rules."""
    exps = experiments.select(
        F.col("experiment_id").cast("string").alias("experiment_id"),
        F.col("name").alias("experiment"),
    )
    return runs.select(
        F.col("run_uuid").cast("string").alias("run_id"),
        F.col("experiment_id").cast("string").alias("experiment_id"),
        F.col("name").alias("run_name"),
        "status",
        (F.col("start_time").cast("long") / 1000).cast("timestamp").alias("started_at"),
        (F.col("end_time").cast("long") / 1000).cast("timestamp").alias("ended_at"),
        "lifecycle_stage",
        "_export_id",
    ).join(exps, "experiment_id", "left")


def silver_params(params: DataFrame) -> DataFrame:
    return params.select(
        F.col("run_uuid").cast("string").alias("run_id"),
        "key",
        F.col("value").cast("string").alias("value"),
    )


def with_settings(runs: DataFrame, params: DataFrame, tags: DataFrame) -> DataFrame:
    """Passed runs with their settings as columns and their git commit."""
    wide = (
        params.filter(F.col("key").isin(*RUN_PARAMS))
        .groupBy("run_id")
        .pivot("key", list(RUN_PARAMS))
        .agg(F.first("value"))
    )
    t = tags.select(F.col("run_uuid").cast("string").alias("run_id"), "key", "value")
    commit = (
        t.filter(F.col("key").isin("mlflow.source.git.commit", "git_commit"))
        .groupBy("run_id")
        .agg(F.first("value").alias("git_commit"))
    )
    return runs.join(wide, "run_id", "left").join(commit, "run_id", "left")


def build_silver(b: dict[str, DataFrame]) -> dict[str, DataFrame]:
    """Typed, checked rows; every failed check lands in ``silver_rejects`` with its reason."""
    m = metrics_to_check(b["metrics"], b["runs"])
    r = runs_to_check(b["runs"], b["experiments"])
    params = silver_params(b["params"])
    return {
        "silver_runs": with_settings(r.filter(all_rules("runs")), params, b["tags"]),
        "silver_metrics": m.filter(all_rules("metrics")).select(*SILVER_METRIC_COLUMNS),
        "silver_params": params,
        "silver_rejects": rejects_of(m, "metrics").unionByName(rejects_of(r, "runs")),
    }


def build_gold(s: dict[str, DataFrame]) -> dict[str, DataFrame]:
    m = s["silver_metrics"]
    # The last logged value of each metric of each run.
    last = (
        m.withColumn(
            "_rn",
            F.row_number().over(
                Window.partitionBy("run_id", "key").orderBy(
                    F.col("step").desc(), F.col("logged_at").desc()
                )
            ),
        )
        .filter("_rn = 1")
        .drop("_rn")
    )
    pattern = rf"^({'|'.join(LANGUAGES)})_({'|'.join(QUALITY_METRICS)})$"
    q = (
        last.filter(F.col("key").rlike(pattern))
        .withColumn("language", F.regexp_extract("key", pattern, 1))
        .withColumn("metric", F.regexp_extract("key", pattern, 2))
        .groupBy("run_id", "language")
        .pivot("metric", list(QUALITY_METRICS))
        .agg(F.first("value"))
        .withColumn("poems", F.col("poems").cast("int"))
    )
    run_cols = [
        "run_id",
        "experiment",
        "run_name",
        "started_at",
        "base_model",
        "adapter",
        "model",
        "quantization",
        "lora_r",
        "seed",
        "samples",
        "git_commit",
    ]
    eval_by_language = q.join(s["silver_runs"].select(*run_cols), "run_id", "left")

    curves = m.filter(F.col("key").isin(*CURVE_METRICS)).join(
        s["silver_runs"].select("run_id", "experiment", "run_name"), "run_id", "left"
    )

    counts = []
    for table, df in (("runs", s["silver_runs"]), ("metrics", m)):
        rej = s["silver_rejects"].filter(F.col("table") == table)
        counts.append(
            df.agg(F.count("*").alias("passed"))
            .crossJoin(rej.agg(F.count("*").alias("rejected")))
            .select(F.lit(table).alias("table"), "passed", "rejected")
        )
    quality = counts[0].unionByName(counts[1])
    return {
        "gold_eval_by_language": eval_by_language,
        "gold_training_curves": curves,
        "gold_quality": quality,
    }


def build_all(spark: SparkSession, export_dir: str, export_id: str) -> dict[str, DataFrame]:
    b = read_bronze(spark, export_dir, export_id)
    s = build_silver(b)
    g = build_gold(s)
    return {**{f"bronze_{k}": v for k, v in b.items()}, **s, **g}
