"""A tiny MLflow store (SQLite) with known values, faults and private fields, for the open stack's tests.

One evaluation run with Spanish scores, a NaN metric and a metric of an unknown run (both must be
rejected), private fields (user, paths, repository URL, an over-long param holding poem text) and a
trace table holding a poem: the export must carry none of them. Also a command, so CI can run the
export, the table build and DuckDB on it with the paid folders deleted:

    python -m evalkit.tests.synthetic_store <folder>      # -> <folder>/mlflow.db
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

POEM = "En un lugar de la Mancha, de cuyo nombre no quiero acordarme"
RUN, ORPHAN = "r1", "ghost"


def store(path: Path) -> Path:
    """Write the synthetic store as ``path/mlflow.db`` and return its path."""
    db = path / "mlflow.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        create table experiments(experiment_id int, name text, artifact_location text,
            lifecycle_stage text, creation_time int, last_update_time int, workspace text);
        create table runs(run_uuid text, name text, source_type text, source_name text,
            entry_point_name text, user_id text, status text, start_time int, end_time int,
            source_version text, lifecycle_stage text, artifact_uri text, experiment_id int,
            deleted_time int);
        create table metrics(key text, value real, timestamp int, run_uuid text, step int, is_nan int);
        create table params(key text, value text, run_uuid text);
        create table tags(key text, value text, run_uuid text);
        create table model_versions(name text, version int, creation_time int, last_updated_time int,
            description text, user_id text, current_stage text, source text, run_id text,
            status text, status_message text, run_link text, storage_location text, workspace text);
        create table spans(trace_id text, content text);
        """
    )
    con.execute(
        "insert into experiments values (4,'poesia-evaluation','/home/someuser/mlruns/4','active',1,1,'')"
    )
    con.execute(
        "insert into runs values (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            RUN,
            "eval-a",
            "LOCAL",
            "/home/someuser/x.py",
            "",
            "angel",
            "FINISHED",
            1_700_000_000_000,
            1_700_000_100_000,
            "",
            "active",
            "/home/someuser/mlruns/4/r1",
            4,
            None,
        ),
    )
    metrics = [
        ("es_metre_pass_rate", 0.5, 1, RUN, 0, 0),
        ("es_metre_pass_rate", 0.75, 2, RUN, 1, 0),  # the last step wins
        ("es_rhyme_accuracy", 0.4, 2, RUN, 1, 0),
        ("es_poems", 18.0, 2, RUN, 1, 0),
        ("loss", 2.0, 1, RUN, 0, 0),
        ("loss", float("nan"), 2, RUN, 1, 1),  # rejected: not a number
        ("loss", 1.0, 3, ORPHAN, 0, 0),  # rejected: unknown run
    ]
    con.executemany("insert into metrics values (?,?,?,?,?,?)", metrics)
    con.executemany(
        "insert into params values (?,?,?)",
        [
            ("base_model", "Qwen/Qwen3-4B", RUN),
            ("output_dir", "/home/someuser/models", RUN),
            ("prompt", POEM * 50, RUN),
            ("seed", "7", RUN),
        ],
    )
    con.executemany(
        "insert into tags values (?,?,?)",
        [
            ("mlflow.user", "angel", RUN),
            ("mlflow.source.git.repoURL", "git@github.com:x/y", RUN),
            ("mlflow.source.git.commit", "abc123", RUN),
        ],
    )
    con.execute("insert into spans values ('t', ?)", (POEM,))
    con.commit()
    con.close()
    return db


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    print(store(folder))
