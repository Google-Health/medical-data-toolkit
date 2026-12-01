# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Normalization regular expressions and mappings for RSNA radiology attributes."""

import immutabledict

# Normalization patterns for free-text runtime Modality Type. Patterns are
# tried in order and the first match wins, so PET/CT precedes CT and PT.
MODALITY_PATTERNS: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        r"\b(pet\s*\/\s*ct|pet-ct|petct|pet\s+ct|pt\s*\+\s*ct)\b": "PT+CT",
        r"\b(cta|ct|computed tomography|cat scan|ct scan)\b": "CT",
        r"\b(mra|mrv|fmri|mrs|mr|mri|magnetic resonance|magnetic resonance imaging|magnetic resonance img)\b": (
            "MR"
        ),
        r"\b(xr|x-ray|xray|cr|dx|cxr|radiograph|radiography|plain film|roentgenogram)\b": (
            "XR"
        ),
        r"\b(us|usg|ultrasound|ultrasonography|echography|sonogram)\b": "US",
        r"\b(nm|nuclear|scintigraphy)\b": "NM",
        r"\b(pt|pet)\b": "PT",
        r"\b(rf|fluoroscopy|fluoro)\b": "RF",
        r"\b(dbt|mg|mammogram|mammography)\b": "MG",
    })
)

# Normalization patterns for Modality Subtype
MODALITY_SUBTYPE_PATTERNS: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        r"\b(cta|mra|mrv|a|angio|angiography|venography)\b": "Angio",
        r"\b(doppler|color doppler|duplex)\b": "Doppler",
        r"\b(dbt|tomosynthesis|3d mammogram|3d mammography)\b": "tomosynthesis",
        r"\b(spect|single photon)\b": "SPECT",
        r"\b(portable|bedside)\b": "Portable",
        r"\b(fmri|functional)\b": "Functional",
        r"\b(perfusion)\b": "Perfusion",
        r"\b(mrs|spectroscopy)\b": "Spectroscopy",
        r"\b(elastography)\b": "Elastography",
    })
)

# Clinical shorthand from Indian radiology reports that LOINC related names do
# not cover. Each phrase adds the listed RSNA Playbook terms to a study's
# region; terms absent from the loaded playbook are ignored.
REGIONAL_SHORTHAND: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        "pns": "head sinuses",  # Paranasal sinuses.
        "kub": "abdomen",  # Kidneys, ureters and bladder.
        "ls spine": "spine lumbar",
        "lumbosacral spine": "spine lumbar",
        "d spine": "spine thoracic",  # Dorsal spine.
        "dl spine": "spine thoracic lumbar",
        "dorsolumbar spine": "spine thoracic lumbar",
        "whole spine": "spine",
        "obstetric": "pelvis pregnancy",
        "antenatal": "pelvis pregnancy",
        "fetus": "pelvis pregnancy",
        "fetal": "pelvis pregnancy",
        "gravid": "pelvis pregnancy",
        "nt scan": "pelvis pregnancy",  # Nuchal translucency scan.
        "nuchal translucency": "pelvis pregnancy",
        "anomaly scan": "pelvis pregnancy",
        "tiffa": "pelvis pregnancy",  # Targeted imaging for fetal anomalies.
        "scrotum": "pelvis testicle",
        "opg": "head mandible",  # Orthopantomogram.
        "orthopantomogram": "head mandible",
        "lower abdomen": "pelvis",
        "adenoid": "neck",
    })
)

# Normalization patterns for Contrast and Timing
CONTRAST_PATTERNS: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        r"\b(w and wo contrast|w & wo contrast|with & without contrast|with and without contrast|wo and w contrast|wo & w contrast)\b": (
            "W and WO contrast"
        ),
        r"\b(wo contrast|without contrast|without iv contrast|wo\/ contrast|non-contrast|noncontrast|non contrast|ncct)\b": (
            "WO contrast"
        ),
        r"\b(w contrast|with contrast|with iv contrast|w\/ contrast|contrast enhanced|cect|cemr)\b": (
            "W contrast"
        ),
    })
)

# Normalization patterns for View Projection and Aggregation
VIEW_PATTERNS: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        r"\b(pa and lateral|pa & lateral|2 views|2 view|two views|two view|2v|ap and lateral|ap & lateral|views 2)\b": (
            "PA and Lateral"
        ),
        r"\b(pa view|pa)\b": "PA",
        r"\b(ap view|ap)\b": "AP",
        r"\b(lateral view|lateral|lat)\b": "Lateral",
        r"\b(1 view|single view|one view|1v)\b": "1 View",
        r"\b(3 views|3 view|three views|3v|views 3)\b": "3 Views",
        r"\b(4 views|4 view|four views|4v|views 4)\b": "4 Views",
    })
)

# Normalization patterns for Laterality. "Unspecified" is intentionally absent:
# it carries no laterality and normalizes to empty.
LATERALITY_PATTERNS: immutabledict.immutabledict[str, str] = (
    immutabledict.immutabledict({
        r"\b(bilateral|bilat|both)\b": "Bilateral",
        r"\b(left|lt)\b": "Left",
        r"\b(right|rt)\b": "Right",
    })
)
