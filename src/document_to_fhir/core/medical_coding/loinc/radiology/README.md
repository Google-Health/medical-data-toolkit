# Radiology LOINC Coding with RSNA Playbook

This directory contains the offline knowledge base builder and runtime mapper for mapping radiology procedure reports and narrative sections to standardized LOINC codes using the official **RSNA (Radiological Society of North America) / LOINC Radiology Playbook**.

---

## 1. Overview & Architecture

Radiology LOINC mapping uses a structured 6-attribute representation extracted from narrative imaging reports:
1. **Modality Type** (`CT`, `MR`, `XR`, `US`, `MG`, `NM`, `PT`, `RF`)
2. **Modality Subtype** (`Angio`, `Doppler`, `tomosynthesis`, `SPECT`, `Portable`, etc.)
3. **Region Imaged / Imaging Focus** (`Chest`, `Head`, `Abdomen and Pelvis`, `Spine`, `Knee`, etc.)
4. **Contrast Used** (`W contrast`, `WO contrast`, `W and WO contrast`, specific substances)
5. **View Type / Projection & Aggregation** (`PA and Lateral`, `PA`, `AP`, `Lateral`, `1 View`, `2 Views`, etc.)
6. **Laterality** (`Left`, `Right`, `Bilateral`, or `None` when not stated; `"Unspecified"` is ignored)

---

## 2. Candidate Scoring (`query.py`)

`RsnaPlaybookQueryEngine` resolves each study to a procedure LOINC code:

1.  **Candidates**: playbook records with the study's modality that share at
    least one anatomic region term with it, looked up through a
    `(modality, region token)` index. A combined modality such as `PT+CT`
    (`PET/CT`) tries combined records first and falls back to its primary
    modality (`PT`), and any modality in the playbook (e.g. `DXA`) is accepted.
2.  **Scoring**: each attribute (subtype, region, contrast, view, laterality)
    and the exam name add or subtract points. An attribute the study does not
    state prefers records that also lack it; a wrong laterality or a different
    subtype excludes the record.
3.  **Ties**: commonly ordered codes (lower `COMMON_TEST_RANK`) win, then the
    shortest name.
4.  **No guessing**: when no record shares the modality and a region term, no
    code is returned.

The region vocabulary comes from data rather than code:

*   **Synonyms from LOINC related names** (`RELATED_NAMES`, from
    `RELATEDNAMES2`): a related name becomes a synonym of the region words
    shared by at least 60% of the codes that list it, e.g. "Dorsal spine" →
    spine thoracic, "Cranial" → head, "L-spine" → spine lumbar.
*   **Generic body areas** (`REGION_GROUP`): RSNA "Region Imaged" parts that
    the playbook refines with an imaging focus (e.g. "Head" in "Head Brain")
    are not penalized when a study omits them.
*   **Clinical shorthand** (`mappings.REGIONAL_SHORTHAND`): abbreviations from
    Indian radiology reports that LOINC does not list (PNS, KUB, LS/D spine,
    obstetric/NT/anomaly scans, OPG).

Phrases match longest first, and plural words match their playbook form
("knees" → "knee"). An index built without `RELATED_NAMES` and `REGION_GROUP`
still works, with only the shorthand table as synonyms.

### Design notes

- **Ranked candidate scoring vs. sequential tiers:** Earlier tiers returned the
  first CSV match in file order and fell back to the first study sharing the
  modality, which mapped unrelated studies (e.g., sinus CT to abdomen/pelvis CT)
  when a specific region did not match. Scoring every candidate sharing both
  modality and an anatomic region prevents cross-region mismatches.
- **Returning `None` vs. wrong-anatomy fallback:** The matcher returns
  `(None, None)` when no candidate shares both modality and a recognized region,
  rather than emitting an unrelated LOINC code. Downstream in FHIR conversion,
  `abdm_fhir_resource_converter` falls back to generic LOINC `18748-4`
  (`Diagnostic imaging study`) on `DiagnosticReport.code` when
  `procedure_loinc_code` is empty.
- **When to extend `REGIONAL_SHORTHAND` vs. rebuild the index:** Add entries to
  `REGIONAL_SHORTHAND` only for clinical abbreviations or exam shorthands absent
  from `LoincTable.csv` `RELATEDNAMES2` (such as `PNS`, `KUB`, `OPG`, or `NT`
  scan). Rebuilding the index picks up official LOINC and RSNA updates
  automatically without code changes.

---

## 3. How to Build the Offline Knowledge Base Index

The offline builder parses the official multi-row accessory file published by LOINC and RSNA (`LoincRsnaRadiologyPlaybook.csv`), aggregates the concept parts per `LoincNumber`, and writes a single-row indexed CSV.

### Input Files Required
1. **Official RSNA Playbook Accessory CSV**: `LoincRsnaRadiologyPlaybook.csv` (available from [loinc.org/downloads](https://loinc.org/downloads)).
2. **Master LOINC Table**: `LoincTable.csv` (to read `COMMON_TEST_RANK` for prioritization and rank filtering, and `RELATEDNAMES2` for the `RELATED_NAMES` region synonyms).

> **Note:** After updating to this matcher, rebuild `rsna_playbook_index.csv`
> with `--master_loinc_csv` so `RELATED_NAMES` and `REGION_GROUP` are populated.
> Without rebuilding, matching degrades to `REGIONAL_SHORTHAND` only.

### Running the Builder CLI

#### Recommended: Unified KB Builder (`build_all_kbs`)

Use the unified `build_all_kbs` CLI to build `rsna_playbook_index.csv` (alone or
alongside Laboratory LOINC and SNOMED KBs) and emit a verified
`coding_config.yaml`. Radiology LOINC construction is deterministic and requires
no API key (pass `--skip_llm_without_api_key` and ensure neither `API_KEY` nor
`GEMINI_API_KEY` is exported in the environment when supplying `--loinc_csv` or
`--loinc_zip` solely for `COMMON_TEST_RANK` and `RELATEDNAMES2` enrichment;
otherwise `build_all_kbs` will pick up the environment key and also run the
LLM-backed Laboratory builders):

In a standard Python environment:

```bash
pip install -r requirements-kb.txt
python -m src.document_to_fhir.core.medical_coding.build_all_kbs \
    --output_dir="/path/to/coding_kbs" \
    --rsna_playbook_csv="/path/to/LoincRsnaRadiologyPlaybook.csv" \
    --loinc_csv="/path/to/LoincTable.csv" \
    --skip_llm_without_api_key
```

You can also pass `--loinc_zip="/path/to/Loinc_2.81.zip" --skip_llm_without_api_key`
to extract both CSVs from an official LOINC release archive automatically.

#### Single-Domain Builder CLI (`builder_main`)

Use `builder_main` directly when you need a custom output path or
`--max_common_test_rank` filtering:

To run the builder in a standard Python environment (after installing `requirements-kb.txt` as shown above):

```bash
python -m src.document_to_fhir.core.medical_coding.loinc.radiology.builder_main \
    --input_playbook_csv=/path/to/LoincRsnaRadiologyPlaybook.csv \
    --master_loinc_csv=/path/to/LoincTable.csv \
    --max_common_test_rank=20000 \
    --output_csv=/path/to/destination_playbook_index.csv
```

### Command-Line Arguments
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input_playbook_csv` | (Required) | Path to the official `LoincRsnaRadiologyPlaybook.csv` accessory table. |
| `--output_csv` | (Required) | Destination path where the compiled single-row KB index CSV should be written. |
| `--master_loinc_csv` | (Required) | Path to `LoincTable.csv` to attach `COMMON_TEST_RANK` and `RELATEDNAMES2` (written as `RELATED_NAMES`) metadata. |
| `--max_common_test_rank` | `None` | Filter to restrict the index to top-N most frequent procedures (`1 <= COMMON_TEST_RANK <= max_common_test_rank`). Supports ranked LOINC codes up to `20000`; **unranked codes (`COMMON_TEST_RANK` empty/missing) are discarded when this flag is set.** |
