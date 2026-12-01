# Databricks notebook source
# # HL7 v2 ingest — Lakeflow Declarative Pipeline
#
# Raw HL7 message files → `bronze_hl7` → `silver_hl7` → `gold_all_segments` → one wide
# table per HL7 segment type (`gold_al1`, `gold_pid`, `gold_pv1`, …).
#
# ### Modernisation notes vs the previous version
# * Current Lakeflow API (`from pyspark import pipelines as dp`) instead of `import dlt`.
# * Reads use `spark.readStream.table(...)`, which replaces `dlt.read_stream(...)`.
# * No `%pip install hl7apy` — unsupported in a pipeline source file. The dependency is
#   declared in `resources/pipeline.yml` under `environment.dependencies`.
# * Each message is read whole via Auto Loader's `wholetext` option, replacing a
#   stateful `groupBy`/`collect_list` that re-assembled files line by line.
# * Parse failures land in `parse_error` with an expectation on them, instead of being
#   swallowed by bare `except:` blocks and disguised as an `"ERROR"` message type.
# * Per-segment field columns are generated from `HL7_SEGMENTS` rather than ~400 lines of
#   hand-written `col(...)` calls. That also fixed a real gap: the old `gold_pv1`
#   enumerated PV1_1–40 and PV1_51–54, silently dropping fields 41–50.

# COMMAND ----------

from pyspark import pipelines as dp
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    MapType,
    StringType,
    StructField,
    StructType,
)

# Supplied by resources/pipeline.yml -> configuration.source_volume_path
SOURCE_VOLUME_PATH = spark.conf.get("source_volume_path")

# HL7 v2 segments surfaced as gold tables, with the highest field number defined by the
# standard for each. Field columns are generated from this map.
HL7_SEGMENTS = {
    "MSH": 21,  # Message header
    "EVN": 7,   # Event type
    "PID": 39,  # Patient identification
    "PV1": 54,  # Patient visit
    "AL1": 6,   # Patient allergy information  <- what the coding agent reads
    "OBR": 50,  # Observation request
    "OBX": 35,  # Observation result
    "CTI": 4,   # Clinical trial identification
}

print(f"HL7 source: {SOURCE_VOLUME_PATH}")
print(f"gold tables: {', '.join('gold_' + s.lower() for s in HL7_SEGMENTS)}")

# COMMAND ----------

# ## HL7 parsing UDF

# COMMAND ----------

PARSED_SCHEMA = StructType(
    [
        StructField("message_type", StringType(), True),
        StructField("message_datetime", StringType(), True),
        StructField("patient_id", StringType(), True),
        StructField("patient_name", StringType(), True),
        StructField("parse_error", StringType(), True),
        StructField(
            "segments",
            ArrayType(
                StructType(
                    [
                        StructField("segment_id", StringType(), True),
                        StructField("fields", MapType(StringType(), StringType()), True),
                    ]
                )
            ),
            True,
        ),
    ]
)

def _field_value(segment, attr):
    """Read one HL7 field, returning None when absent or unparseable."""
    try:
        value = getattr(segment, attr).value
    except (AttributeError, IndexError, ValueError, KeyError):
        return None
    return value or None

@F.udf(returnType=PARSED_SCHEMA)
def parse_hl7_message(raw):
    """Parse one HL7 v2 message into a typed struct.

    Failures are returned in ``parse_error`` so the row still reaches bronze and the
    expectation on ``silver_hl7`` can surface it.
    """
    from hl7apy.parser import parse_message

    if not raw or not raw.strip():
        return (None, None, None, None, "empty message", [])

    # HL7 requires carriage-return segment separators; files often carry newlines.
    normalised = raw.replace("\r\n", "\r").replace("\n", "\r").strip()

    try:
        message = parse_message(normalised, find_groups=False)
    except Exception as exc:  # noqa: BLE001 - surfaced via parse_error
        return (None, None, None, None, f"{type(exc).__name__}: {exc}", [])

    message_type = message_datetime = patient_id = patient_name = None
    segments = []

    for segment in message.children:
        if segment.name == "MSH":
            message_type = _field_value(segment, "msh_9")
            message_datetime = _field_value(segment, "msh_7")
        elif segment.name == "PID":
            patient_id = _field_value(segment, "pid_3")
            patient_name = _field_value(segment, "pid_5")

        fields = {}
        for field in segment.children:
            value = getattr(field, "value", None)
            if value:
                fields[field.name] = value
        segments.append((segment.name, fields))

    return (message_type, message_datetime, patient_id, patient_name, None, segments)

# COMMAND ----------

# ## Bronze — one row per HL7 message file

# COMMAND ----------

@dp.table(
    name="bronze_hl7",
    comment="Raw HL7 v2 messages, one row per source file, with the parsed struct attached.",
    table_properties={"quality": "bronze"},
)
def bronze_hl7():
    raw = (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "text")
        .option("cloudFiles.includeExistingFiles", "true")
        # One row per file — an HL7 message is a whole document, not a set of lines.
        .option("wholetext", "true")
        .load(SOURCE_VOLUME_PATH)
    )
    return (
        raw.select(
            F.col("_metadata.file_path").alias("source_file"),
            F.col("_metadata.file_modification_time").alias("source_modified_at"),
            F.col("value").alias("raw_message"),
        )
        .withColumn("parsed", parse_hl7_message(F.col("raw_message")))
        .withColumn("ingested_at", F.current_timestamp())
    )

# COMMAND ----------

# ## Silver — message-level attributes promoted to columns

# COMMAND ----------

@dp.table(
    name="silver_hl7",
    comment="One row per HL7 message with message-level attributes promoted to columns.",
    table_properties={"quality": "silver"},
)
@dp.expect_or_drop("message_parsed", "parse_error IS NULL")
@dp.expect("has_patient_id", "patient_id IS NOT NULL")
@dp.expect("has_segments", "size(segments) > 0")
def silver_hl7():
    return spark.readStream.table("bronze_hl7").select(
        "source_file",
        "source_modified_at",
        "ingested_at",
        F.col("parsed.message_type").alias("message_type"),
        F.col("parsed.message_datetime").alias("message_datetime"),
        F.col("parsed.patient_id").alias("patient_id"),
        F.col("parsed.patient_name").alias("patient_name"),
        F.col("parsed.parse_error").alias("parse_error"),
        F.col("parsed.segments").alias("segments"),
    )

# COMMAND ----------

# ## Gold — every segment, long form

# COMMAND ----------

@dp.table(
    name="gold_all_segments",
    comment="One row per HL7 segment occurrence, fields as a map. Long-form companion to the per-segment tables.",
    table_properties={"quality": "gold"},
)
def gold_all_segments():
    return (
        spark.readStream.table("silver_hl7")
        .select(
            "source_file",
            "message_type",
            "message_datetime",
            "patient_id",
            "patient_name",
            "ingested_at",
            F.explode("segments").alias("segment"),
        )
        .select(
            "source_file",
            "message_type",
            "message_datetime",
            "patient_id",
            "patient_name",
            "ingested_at",
            F.col("segment.segment_id").alias("segment_id"),
            F.col("segment.fields").alias("fields"),
        )
    )

# COMMAND ----------

# ## Gold — one wide table per segment type, generated from `HL7_SEGMENTS`

# COMMAND ----------

def _register_segment_table(segment_id: str, max_field: int):
    """Register a gold table that flattens one segment type into typed columns."""

    @dp.table(
        name=f"gold_{segment_id.lower()}",
        comment=(
            f"HL7 {segment_id} segments flattened to columns {segment_id}_1..{segment_id}_{max_field}. "
            "Generated from HL7_SEGMENTS in hl7_pipeline.py."
        ),
        table_properties={"quality": "gold"},
    )
    def _segment_table(segment_id=segment_id, max_field=max_field):
        field_columns = [
            F.col("fields").getItem(f"{segment_id}_{i}").alias(f"{segment_id}_{i}")
            for i in range(1, max_field + 1)
        ]
        return (
            spark.readStream.table("gold_all_segments")
            .filter(F.col("segment_id") == segment_id)
            .select(
                "source_file",
                "patient_id",
                "patient_name",
                "message_type",
                "message_datetime",
                "ingested_at",
                *field_columns,
            )
        )

    return _segment_table

for _segment_id, _max_field in HL7_SEGMENTS.items():
    _register_segment_table(_segment_id, _max_field)
