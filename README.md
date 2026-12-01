# Medical Data Toolkit

Medical Data Toolkit converts unstructured medical documents (PDFs, images,
screenshots) into accurately structured electronic medical data in the [HL7® FHIR®](https://www.hl7.org/fhir/)
standard format. The toolkit accomplishes this through the use of an LLM model
(external to the tool), specialized document schemas, advanced extraction
pipelines and medical coding via offline knowledge bases.

## Vision

Enable information encoded in medical documents to be converted into digitally
accessible in the FHIR®, the interoperability standard for electronic medical records.

## Key Features

The system achieves high accuracy using the following core modules:

-   **Medical Document Classification**: Identifies the document type (e.g.,
    lab report, prescription) to route it to the appropriate processor.
-   **Structured Information Extraction**: Extracts clinical data using
    per-document schemas to help stability and correctness.
-   **Advanced Medical Coding**: Accurately maps concepts to standard LOINC and
    SNOMED-CT codes. This currently includes mapping lab tests and radiology
    tests to LOINC codes, prescription medicines to
    [SNOMED CT India Extension drug codes](https://www.nrces.in/services/national-releases/)
    and immunizations to
    [SNOMED CT International Extension vaccination codes](https://nrces.in/ndhm/fhir/r4/ValueSet-ndhm-vaccine-codes.html).
-   **Deterministic FHIR® Conversion**: Rule-based conversion of structured
    JSON into FHIR® R4 resources. This currently supports conversion to
    ABDM-India FHIR profile.

## Terminology & Medical Coding Mapping

Medical Data Toolkit addresses the high-cardinality challenge of medical coding
mapping for laboratory, radiology, prescription and immunization records using
offline multi-stage mapping strategies based on deep domain ontologies.

- LOINC Codes are mapped for tests in laboratory and radiology reports. Refer
[Laboratory LOINC README](src/document_to_fhir/core/medical_coding/loinc/laboratory/README.md)
and
[Radiology LOINC README](src/document_to_fhir/core/medical_coding/loinc/radiology/README.md)
for setting up the knowledge base and more details.

- SNOMED Drug Codes are mapped for medications in Prescriptions. Refer
[SNOMED CT Drug Mapping README](src/document_to_fhir/core/medical_coding/snomed/drug/README.md)
for setting up the knowledge base and more details.

- SNOMED Immunization Codes are mapped for immunizations in Immunization
records. Refer
[SNOMED CT Vaccine Mapping README](src/document_to_fhir/core/medical_coding/snomed/vaccine/README.md)
for setting up the knowledge base and more details.

This helps with working towards high precision and clinical safety without
requiring external API calls, making it suitable for offline, open-source
deployments.

## Usage

The toolkit provides a Docker image which exposes REST API that accepts the raw
bytes of a PDF file or picture of a medical document (i.e., JPEG, PNG) and
returns a completed FHIR® bundle. The docker can be deployed within a serverless
environment (e.g., [Cloud
Run](https://cloud.google.com/run),
[GKE](https://cloud.google.com/kubernetes-engine)), deployed within a [virtual machine](https://cloud.google.com/products/compute),
or executed locally.

### Limitations

- Transformation of hand written medical documents to FHIR® is not supported.
- The toolkit currently supports the following types of medical documents: Diagnostic Report (Laboratory and Radiology Reports), Prescriptions and Immunization Records.
- The toolkit supports FHIR® Implementation Guide for [ABDM](https://nrces.in/ndhm/fhir/r4/profiles.html).

## Toolkit interface Workflow

1.  **Ingest**: Client sends raw bytes of the document.
2.  **Process**: The system classifies the document, extracts data, maps
    terminology, and generates FHIR® resources.
3.  **Respond**: Returns the FHIR® bundle.

The current API is synchronous and optimized for processing small files fast.

## Prerequisites

-   **Models**: Clients can use any LLM model capable of extracting medical data
    from PDF and image files.
-   **Environment**: Serverless container execution environment or Docker.

## Project Structure

-   `src/`: Contains the source code for the server and processing logic.
    -   `rest_server.py`: The Flask entry point.
    -   `document_to_fhir/common/`: SDK-agnostic `LLMClient` / `MediaPart`
        contracts (`llm_client.py`), cloud/HTTP clients (`model_client.py`),
        shared schemas, and PDF/file utilities.
    -   `document_to_fhir/core/`: Core logic for classification, extraction,
        offline medical coding (`medical_coding/build_all_kbs.py`), FHIR
        generation, and orchestration (`CompositeDocumentStandardizer`).
-   `requirements-core.txt`, `requirements-kb.txt`, `requirements.txt`: Hashed
    tiered dependency lockfiles for offline library runtime, KB building / cloud
    LLMs, and the full REST server.
-   `Dockerfile`: For containerizing the application.

## Dependency Tiers

All lockfiles are hash-pinned (no C-extension `stringdist` required):

| Lockfile | Intended Use | Includes | Excludes |
| :--- | :--- | :--- | :--- |
| `requirements-core.txt` | Offline / on-device Python library runtime | Core pipeline (`pydantic`, `pypdfium2`, `pillow`, `protobuf`) + query-time LOINC/SNOMED coding (`numpy`, `pandas`, `pyyaml`) | Flask, Gunicorn, cloud/LLM/HTTP SDKs, `google-fhir-*` |
| `requirements-kb.txt` | Offline KB building & cloud LLM backends | Superset of `requirements-core.txt` + `google-genai`, `litellm`, `google-auth`, `requests`, `tenacity`, `tqdm` | Flask, Gunicorn, `google-fhir-*` |
| `requirements.txt` | Full REST server & Docker image | Complete server runtime (`requirements-kb.txt` + `flask`, `gunicorn`, `google-fhir-*`) | — |

Install commands per tier outside Docker:

```bash
# 1. Offline / on-device Python library runtime (requires google-fhir-* for FHIR/orchestrator):
pip install --require-hashes -r requirements-core.txt
pip install --no-deps --ignore-requires-python google-fhir-core==0.11.0 google-fhir-r4==0.11.0

# 2. Offline KB building & cloud LLM backends (omit google-fhir-* if only building KBs):
pip install --require-hashes -r requirements-kb.txt
pip install --no-deps --ignore-requires-python google-fhir-core==0.11.0 google-fhir-r4==0.11.0

# 3. Full REST server (requirements.txt already pins google-fhir-*):
pip install --no-deps --ignore-requires-python --require-hashes -r requirements.txt
```

## Getting Started Locally

#### 1. Clone the GitHub Repository

```bash

git clone https://github.com/Google-Health/medical-data-toolkit

```

#### 2. Build Offline Knowledge Bases

Use the unified `build_all_kbs` CLI to construct any subset (or all four) of the
LOINC and SNOMED knowledge bases and emit a verified `coding_config.yaml`:

```bash
pip install -r requirements-kb.txt
python -m src.document_to_fhir.core.medical_coding.build_all_kbs \
  --output_dir=./coding_kbs \
  --loinc_zip=/path/to/Loinc_2.81.zip \
  --snomed_drug_dir=/path/to/snomed_drug_masters \
  --snomed_vaccine_csv=/path/to/snomed_vaccine_raw.csv \
  --api_key="$API_KEY"
```

Pass `--skip_llm_without_api_key` to build only the deterministic domains
(Radiology LOINC Playbook and SNOMED-CT Drug) without an API key. For full 20K
Laboratory LOINC builds with high-output cloud models, override the conservative
defaults (`--batch_size=5`, `--max_attempts=4`) for faster throughput and retry
resilience—for example,
`--max_rank=20000 --batch_size=50 --max_attempts=100 --workers=10`. For details
on acquiring licensed terminology inputs and per-domain configuration, see:

1. **LOINC (Analyte, System, Property, Radiology)**: [Laboratory LOINC README](src/document_to_fhir/core/medical_coding/loinc/laboratory/README.md) and [Radiology LOINC README](src/document_to_fhir/core/medical_coding/loinc/radiology/README.md).
2. **SNOMED CT (Drugs and Vaccines)**: [SNOMED CT Drug Mapping README](src/document_to_fhir/core/medical_coding/snomed/drug/README.md) and [SNOMED CT Vaccine Mapping README](src/document_to_fhir/core/medical_coding/snomed/vaccine/README.md).

#### 3. Use Directly as a Python Library (Optional, No Server Required)

To embed the pipeline directly with any `LLMClient` backend (cloud or custom
on-device runtime) without running Flask/Docker, install the runtime lockfile
and the `google-fhir-*` packages (required by `composite_document_standardizer`
and the FHIR generators):

```bash
# For a custom / on-device LLMClient backend:
pip install --require-hashes -r requirements-core.txt
# Or, to use cloud LLM backends via model_client.create_llm_client(...), install requirements-kb.txt instead:
# pip install --require-hashes -r requirements-kb.txt
pip install --no-deps --ignore-requires-python google-fhir-core==0.11.0 google-fhir-r4==0.11.0
```

```python
from src.document_to_fhir.common import llm_client
from src.document_to_fhir.core.classification import classifier
from src.document_to_fhir.core.medical_coding.mapper import mapper_factory
from src.document_to_fhir.core.orchestrator import (
    composite_document_standardizer,
    medical_document_standardizer,
    schema_factory,
)

# Implement llm_client.LLMClient, or import src.document_to_fhir.common.model_client
# and call model_client.create_llm_client(...) (requires requirements-kb.txt).
client: llm_client.LLMClient = ...
mappers = mapper_factory.get_medical_coding_mapper_registry_from_yaml(
    "./coding_kbs/coding_config.yaml", allow_partial=True
)
standardizers = {
    doc_type: medical_document_standardizer.MedicalDocumentStandardizer(
        extractor=cfg.instantiate_extractor(client),
        mapper_registry=mappers,
        fhir_generator=cfg.instantiate_fhir_generator(),
    )
    for doc_type, cfg in schema_factory.ABDM_DOCUMENT_TYPE_MAPPING.items()
}
pipeline = composite_document_standardizer.CompositeDocumentStandardizer(
    classifier=classifier.MultiDocumentClassifier(client),
    standardizers=standardizers,
    config=composite_document_standardizer.CompositeStandardizerConfig(
        max_workers=1,
    ),
)
with open("sample_report.pdf", "rb") as f:
  result = pipeline.standardize(f.read(), mime_type="application/pdf")
```

#### 4. Build the Medical Data Toolkit Container

Execute from the directory containing the toolkit's Dockerfile.

```bash

docker build -t medical-data-toolkit-image .

```

#### 5. Run the Container

```bash

docker run --name medical-data-toolkit-container -p 8080:8080 -d medical-data-toolkit-image

```

#### 6. Call the Running Container

**Example Client Usage (Console)**

```bash

curl -X POST \
     --data-binary @medical_document.pdf \
     "http://127.0.0.1:8080/document_to_fhir"

```

**Example Client Usage (Python)**

```python
import requests

# Assuming the server is running locally or at a specific address
url = "http://127.0.0.1:8080/document_to_fhir"  # Replace with actual endpoint when available

with open("sample_report.pdf", "rb") as f:
  pdf_bytes = f.read()

with requests.post(url, data=pdf_bytes) as response:
  if response.ok:
    print("FHIR Bundle:", response.json())
  else:
    print("Error:", response.text)
```

#### 7. Stop the Container and Cleanup (Optional)

```bash

docker kill medical-data-toolkit-container && \
docker system prune --all --force

```

## Citation

If you use any part of this library, please cite or acknowledge it on your page
or in your work:

**For Web Pages & READMEs (Markdown):**

```markdown
This project uses the [Medical Data Toolkit](https://github.com/Google-Health/medical-data-toolkit) open-source library by Google Health.
```

**For Papers & Technical Reports (APA / BibTeX):**

> Medical Data Toolkit Authors (2026). *Medical Data Toolkit*. Google Health.
> https://github.com/Google-Health/medical-data-toolkit

```bibtex
@software{medical_data_toolkit_2026,
  author = {{Medical Data Toolkit Authors}},
  title = {{Medical Data Toolkit}},
  url = {https://github.com/Google-Health/medical-data-toolkit},
  publisher = {Google Health},
  year = {2026}
}
```

## License

This project is licensed under the Apache 2.0 license, see [LICENSE](LICENSE).
