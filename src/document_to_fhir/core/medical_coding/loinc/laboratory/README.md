# LOINC Prediction System

The **LOINC Prediction System** is a modular research framework designed to help
map clinical lab test details to canonical [LOINC](https://loinc.org/) codes.
It uses LLMs to perform semantic enrichment of LOINC structured knowledge bases
to enable accurate, context-aware predictions.

The system operates in two distinct phases:

1.  **Knowledge Base Construction (Offline)**: Builds an offline precomputed
    dataset by enriching standard LOINC data with predicted core analytes and
    synonyms using LLMs.
2.  **Runtime Querying (Online)**: Performs multi-layered retrieval based on
    analyte signatures, specimen/system filtering, and directional fuzzy token
    overlap with damped popularity log-rank prior.

---

## Codebase Architecture

The project is organized into modular "axes" and shared infrastructure:

### 1. `axes_kb/`
Houses the unified CLI entry point (`builder_main.py`) and individual axis
modules:

- **LLM-enriched axes (`core_analyte/`, `property/`, `system/`)**:
  - `builder.py`: Core logic to build the offline Knowledge Base via LLM.
  - `prompt.py`: Contains LLM prompt templates.
  - `index.py` / `mapper.py`: Logic for indexing and mapping terms at runtime
    (`core_analyte/` also includes `normalize.py` for token/anagram signature
    normalization).
- **Rule-based axis (`scale_type/`)**:
  - `mapper.py`: Regex/heuristic `ScaleMapper` that maps raw test results to
    canonical LOINC scales at runtime (no offline LLM build required).

### 2. Main API for Querying

- [`query.py`](query.py): The runtime engine that interfaces with indices to
  execute multi-layered retrieval and directional fuzzy token ranking.

---

## Getting Started

### Prerequisites
1.  **LOINC Dataset**: Download the official LOINC Table (CSV) from
    [loinc.org](https://loinc.org/downloads/loinc-table/).
2.  **API Access**: Ensure you have a valid LLM API key.
3.  **Python Version**: Tested with Python 3.13.12.

### Setup
Configure your environment:
```bash
export API_KEY="your_api_key_here"
```

---

## 1. Knowledge Base Construction (Offline)

The builder iterates over a filtered LOINC dataset and uses LLMs to predict
canonical features for different axes (Core Analyte, System, Property). It
writes enriched CSVs that serve as the foundation for the search index and
mappers.

#### Running the Builders

##### Recommended: Unified KB Builder (`build_all_kbs`)

Use the unified `build_all_kbs` CLI to build all three Laboratory LOINC axes
(or combine them with Radiology LOINC and SNOMED KBs in one pass) and emit a
verified `coding_config.yaml` (supports `--loinc_csv` or `--loinc_zip`):

In a standard Python environment:

```bash
python -m venv venv
source venv/bin/activate  # Or venv\Scripts\activate on Windows
pip install -r requirements-kb.txt
python -m src.document_to_fhir.core.medical_coding.build_all_kbs \
  --output_dir="/path/to/coding_kbs" \
  --loinc_csv="/path/to/LoincTable.csv" \
  --client_type="gemma" \
  --model_name="gemma-4-26b-a4b-it" \
  --max_rank=2000 \
  --workers=10 \
  --api_key="$API_KEY"
```

Re-running without `--overwrite` automatically reuses completed axes and resumes
any missing analyte rows. Pass `--loinc_zip="/path/to/Loinc_2.81.zip"` instead
of `--loinc_csv` to extract `Loinc.csv` (and the RSNA Playbook, if present)
automatically. For full 20K LOINC builds with high-output cloud models, override
the conservative defaults (`--batch_size=5`, `--max_attempts=4`) for higher
throughput and retry resilience—for example,
`--max_rank=20000 --batch_size=50 --max_attempts=100 --workers=10`.

##### Single-Domain / Advanced Builder CLI (`builder_main`)

Use `builder_main` directly when building individual axes (`--axes`), limiting
rows (`--limit`), or adding unranked codes (`--additional_loinc_codes_file`):

To run the builder in a standard Python environment (after installing `requirements-kb.txt` as shown above):

```bash
python -m src.document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.builder_main \
  --axes="all" \
  --loinc_csv_path="/path/to/input/LoincTable.csv" \
  --output_csv_folder="/path/to/output/folder/" \
  --client_type="litellm" \
  --model_name="gemma-4-26b-a4b-it" \
  --max_rank=2000 \
  --workers=10 \
  --batch_size=5 \
  --resume
```

### Configuration Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--axes` | `core_analyte` | Comma-separated axes to build (`core_analyte`, `property`, `system`, or `all`). |
| `--loinc_csv_path` | (Required) | Path to the source LOINC CSV. |
| `--output_csv_folder` | (Required) | Folder where enriched CSVs are saved. |
| `--client_type` | (Required) | Type of LLM client to use (`gemini`, `gemma`, `litellm`). |
| `--api_key` | (Required) | Your LLM API key. |
| `--model_name` | (Required) | The model identifier for inference. |
| `--max_rank` | `2000` | Maximum `COMMON_TEST_RANK` to include (`1 <= rank <= max_rank`). **Codes with no rank (empty, `NaN`, or `0`) are discarded.** |
| `--limit` | `0` | Max rows to process (use `0` for all). |
| `--workers` | `10` | Number of parallel threads for enrichment. |
| `--batch_size` | `5` | Batch size for LLM processing. Set according to LLM client limitations. |
| `--max_attempts` | `4` | Maximum number of attempts for processing LOINC batches. |
| `--resume` | `False` | Resume build from existing output CSV if it exists. |
| `--additional_loinc_codes_file` | `None` | Path to a newline-delimited text file of `LOINC_NUM` codes to look up in `--loinc_csv_path` and include regardless of `--max_rank`. |
| `--filename_suffix` | `""` | Optional suffix to add to output filenames. |

#### Filtering & Handling Unranked LOINC Codes
When loading the source LOINC CSV (`read_loinc_kb`), the builder applies the
following filtering rules:

1. **Class Type Filter**: Only retains records with `CLASSTYPE` in `[1, 2]`
   (Laboratory and Clinical classes) and deduplicates by `LOINC_NUM`.
2. **Rank Filter (`--max_rank`)**: The master LOINC table (`--loinc_csv_path`)
   contains all LOINC codes and their metadata, but only a subset of common
   tests have a `COMMON_TEST_RANK` assigned. When filtering by `--max_rank`, the
   builder only retains rows with `1 <= COMMON_TEST_RANK <= max_rank`. **Any
   LOINC code without a rank (`NaN`, empty, or `<= 0`) is discarded.**
3. **Including Unranked or Custom Codes (`--additional_loinc_codes_file`)**: To
   include unranked codes (or codes ranked above `--max_rank`), pass a text file
   containing one `LOINC_NUM` per line (e.g., `1234-5`) via
   `--additional_loinc_codes_file`.
   - **Where metadata comes from**: These codes must exist in the master LOINC
     CSV (`--loinc_csv_path`). The file only specifies which `LOINC_NUM` IDs to
     retain (`df_loinc["LOINC_NUM"].isin(...)`); all associated details
     (`COMPONENT`, `SYSTEM`, `PROPERTY`, `SCALE_TYP`, `LONG_COMMON_NAME`,
     `EXAMPLE_UCUM_UNITS`, etc.) are populated directly from the corresponding
     rows in `--loinc_csv_path`.
   - The builder processes the **union** of codes matching `--max_rank` and the
     codes matched from `--additional_loinc_codes_file` (provided their
     `CLASSTYPE` is in `[1, 2]`).
   - *Runtime ranking note*: During online querying, unranked codes included in
     the KB are assigned a fallback rank of `99999` when computing the damped
     log-rank tie-breaker.

#### Output Filenames
`builder_main` writes enriched CSVs to `--output_csv_folder` using the following
naming convention:

- **`core_analyte`**: `analyte_records__<loinc_stem>__top_<max_rank>[__limit_<limit>]__<client_type>__<model_name>__<YYYYMMDD>[__<suffix>].csv`
- **`property` / `system`**: `loinc_axis_<axis>_kb_top_<max_rank>[__limit_<limit>]__<client_type>__<model_name>__<YYYYMMDD>[__<suffix>].csv`

*(Note: Because the filename includes `<YYYYMMDD>`, `--resume` looks for an
existing file matching the current date and flag combination.)*

---

## 2. Runtime Querying (Online)

Once the Knowledge Base is built, use the `LaboratoryLoincQueryEngine` to
perform searches.
*(Note: `AnalytesIndex.from_csv()` strictly requires two-tier Core Analyte KB
CSVs containing `strict_synonyms` and `lenient_synonyms` columns; legacy
single-column `synonyms` CSVs are no longer supported.)*

```python
from document_to_fhir.common.schema import resources
from document_to_fhir.core.medical_coding.loinc.laboratory import query as lab_query
from document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.core_analyte import index
from document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.system import mapper as system_mapper_lib
from document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.scale_type import mapper as scale_mapper_lib
from document_to_fhir.core.medical_coding.loinc.laboratory.axes_kb.property import mapper as property_mapper_lib

# 1. Load the search index and mappers
analyte_index = index.AnalytesIndex.from_csv("/path/to/enriched_analyte_kb.csv")
system_mapper = system_mapper_lib.SpecimenToSystemMapper.from_csv("/path/to/system_kb.csv")
scale_mapper = scale_mapper_lib.ScaleMapper()
property_mapper = property_mapper_lib.UnitToPropertyMapper.from_csv("/path/to/property_kb.csv")
print("Loaded Offline KBs.")

# 2. Initialize the query engine with all filters
engine = lab_query.LaboratoryLoincQueryEngine(
    analyte_index=analyte_index,
    system_mapper=system_mapper,
    scale_mapper=scale_mapper,
    property_mapper=property_mapper
)

# 3. Execute a query
lab_test = resources.LabTest(
    core_analyte="Glucose",
    specimen="urine",
    name="Glucose Random",
    result="100.5",
    unit="mg/dL"
)
results = engine.query(lab_test)

for rec in results:
    print(f"LOINC: {rec.loinc_num} | Name: {rec.long_common_name}")
```

