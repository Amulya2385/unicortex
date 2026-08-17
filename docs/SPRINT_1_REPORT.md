# UniCortex — Sprint 1 Research Report

## Sprint Status

**Status:** COMPLETE  
**Sprint:** 1 — AMBF Behavioural Foundation  
**Dataset:** Paderborn Bearing Dataset — K001  
**Primary Intelligence Concept:** AMBF — Adaptive Multimodal Behavioural Fingerprinting

---

# 1. Sprint Objective

Sprint 1 established the data and behavioural-intelligence foundation of UniCortex.

The objective was to transform raw industrial machine measurements into a validated multimodal behavioural representation that can serve as the healthy reference foundation for subsequent UniCortex intelligence.

The sprint focused on:

- Native-rate industrial signal ingestion
- Dataset manifest construction
- Data-quality validation
- Temporal windowing
- Behavioural feature extraction
- Thermal context alignment
- Multimodal AMBF representation
- Healthy-reference modelling
- Measurement-aware validation

No fault probability, failure probability, or RUL estimate was introduced during this sprint.

---

# 2. Dataset Foundation

The current UniCortex research dataset consists of the K001 machine from the Paderborn Bearing Dataset.

The downloaded K001 dataset contains:

- 80 MATLAB measurement files
- 4 operating conditions
- 20 measurements per operating condition

Operating conditions:

| Operating Condition | Measurements |
|---|---:|
| N09_M07_F10 | 20 |
| N15_M01_F10 | 20 |
| N15_M07_F04 | 20 |
| N15_M07_F10 | 20 |
| **Total** | **80** |

The current K001 manifest identifies all 80 MATLAB measurements successfully.

---

# 3. MATLAB Measurement Structure

Each MATLAB measurement contains a structured representation with:

- Info metadata
- X time axes
- Y signal channels
- Description metadata

The inspected measurements contain the following behavioural signals:

### Mechanical

- force
- speed
- torque

### Electrical

- phase_current_1
- phase_current_2

### Vibration

- vibration_1

### Thermal Context

- temp_2_bearing_module

The dataset contains multiple native sampling-rate domains.

Observed native rasters include:

- Mech_4kHz
- HostService
- Temp_1Hz

The implementation preserves these native sampling rates rather than resampling all signals into a common artificial rate.

---

# 4. Data Loader

A dedicated Paderborn loader was implemented to provide structured access to MATLAB measurements.

The loader extracts:

- machine ID
- measurement ID
- speed code
- torque code
- force code
- operating condition
- revision metadata
- native time axes
- signal values
- signal raster
- device
- X-axis relationship
- downsampling metadata
- native sampling rate

The loader was tested successfully against a representative K001 measurement.

---

# 5. Data-Quality Audit

A complete audit was performed across all 80 MATLAB files.

Results:

| Check | Result |
|---|---|
| MATLAB files found | 80 |
| Manifest records | 80 |
| Missing signals | 0 |
| NaN/Inf records | 0 |
| Invalid time axes | 0 |
| Structural problems | 0 |

### Verdict

**PASS**

No structural, NaN/Inf, or time-axis problems were detected in the current K001 dataset.

---

# 6. Native Sampling-Rate Analysis

The dataset contains multiple signal sampling domains.

Observed values include approximately:

- Mechanical signals: 4003.35 Hz
- Electrical/vibration signals: approximately 63.2–64.9 kHz
- Thermal signal: approximately 1 Hz

The implementation therefore avoids global resampling.

This preserves the original measurement characteristics and prevents high-frequency vibration/current information from being unnecessarily degraded.

---

# 7. Temporal Windowing

A native-rate temporal windowing engine was implemented.

Configuration:

- Window duration: 1.0 second
- Step duration: 0.5 second
- 50% overlap

The windowing engine operates using the native time axis of each signal.

Signals are therefore windowed independently while preserving their native sampling rates.

Example vibration windows:

| Window | Time | Samples |
|---|---|---:|
| 0 | 0.000–1.000 s | 64001 |
| 1 | 0.500–1.500 s | 64000 |
| 2 | 1.000–2.000 s | 64000 |
| 3 | 1.500–2.500 s | 64000 |
| 4 | 2.000–3.000 s | 64000 |
| 5 | 2.500–3.500 s | 64000 |

The windowing engine was independently tested and passed.

---

# 8. Behavioural Feature Extraction

A 32-dimensional behavioural feature representation was implemented.

## Mechanical Features

Features include:

- force mean
- force standard deviation
- force minimum
- force maximum
- speed mean
- speed standard deviation
- speed minimum
- speed maximum
- torque mean
- torque standard deviation
- torque minimum
- torque maximum

Total:

**12 mechanical features**

## Electrical Features

Features include statistical and amplitude characteristics of both phase-current signals.

Total:

**8 electrical features**

## Vibration Features

Features include:

- RMS
- standard deviation
- peak absolute value
- peak-to-peak value
- crest factor
- kurtosis
- skewness
- dominant frequency
- spectral centroid
- spectral bandwidth
- spectral entropy
- spectral energy

Total:

**12 vibration features**

### Total behavioural feature dimensionality

**32 features**

---

# 9. Thermal Context Alignment

The temperature signal operates at a much lower sampling rate than the behavioural signals.

Rather than treating temperature as another high-frequency behavioural modality, thermal observations were aligned to behavioural-window centres.

For each behavioural window, the nearest valid native temperature observation is associated with the window.

The implementation preserves:

- source temperature timestamp
- selected temperature observation
- temporal offset

This allows temperature to remain a contextual variable without incorrectly treating it as equivalent to vibration, electrical current, or mechanical behaviour.

---

# 10. Behavioural Dataset

The complete K001 behavioural dataset was generated.

Output:

`k001_behavioural_features.parquet`

and

`k001_behavioural_features.csv`

Dataset size:

**482 behavioural windows × 51 columns**

Of these:

**32 columns are behavioural features.**

The remaining columns contain metadata, temporal information, operating context, and thermal alignment information.

---

# 11. Behavioural Dataset Audit

The generated behavioural dataset was audited.

Results:

| Validation | Result |
|---|---|
| Missing required columns | 0 |
| Duplicate window IDs | 0 |
| Missing feature values | 0 |
| Non-finite numerical values | 0 |
| Window-duration errors | 0 |
| Invalid window boundaries | 0 |

### Verdict

**PASS**

---

# 12. AMBF Representation Study

The 32 behavioural features were analysed to determine the structure of the multimodal behavioural space.

The three AMBF modality groups are:

| Modality | Features |
|---|---:|
| Mechanical | 12 |
| Electrical | 8 |
| Vibration | 12 |
| **Total** | **32** |

The analysis identified substantial feature correlation within and across modalities.

Examples include:

- phase-current RMS and standard deviation
- speed minimum, mean, and maximum
- vibration RMS and standard deviation
- vibration RMS and spectral energy
- electrical and torque-related features

This demonstrated that a raw 32-dimensional representation contains significant redundancy.

---

# 13. PCA Representation Analysis

Global PCA analysis showed:

- 6 components required for approximately 90% variance
- 8 components required for approximately 95% variance

A modality-specific representation was also evaluated.

| Modality | Original Features | Components for 90% | Components for 95% |
|---|---:|---:|---:|
| Mechanical | 12 | 4 | 4 |
| Electrical | 8 | 2 | 3 |
| Vibration | 12 | 5 | 5 |

For the healthy AMBF baseline, the selected modality-specific representation uses:

- Mechanical → 4 components
- Electrical → 3 components
- Vibration → 5 components

Resulting AMBF representation:

**12 dimensions**

---

# 14. Bearing-State Audit

The current K001 manifest was mapped to the available bearing-state information.

Result:

| Machine | Bearing State | Measurements |
|---|---|---:|
| K001 | healthy | 80 |

All current manifest records have a known health-state mapping.

No damaged-bearing records are included in the current K001 reference population.

Therefore, the K001 dataset is used strictly as a healthy reference population.

---

# 15. Measurement-Aware AMBF Baseline

A healthy AMBF baseline was implemented using measurement-level separation.

The split was:

| Population | Measurements | Windows |
|---|---:|---:|
| Training | 60 | 362 |
| Validation | 20 | 120 |

Each operating condition contributes:

- 15 training measurements
- 5 validation measurements

This prevents overlapping windows from the same physical measurement from appearing in both training and validation populations.

---

# 16. Context-Conditioned Healthy Baseline

The healthy AMBF representation is conditioned on operating condition.

Separate healthy reference distributions are constructed for:

- N09_M07_F10
- N15_M01_F10
- N15_M07_F04
- N15_M07_F10

This is important because different operating conditions naturally produce different behavioural signatures.

The current baseline uses a covariance-aware distance model with Ledoit-Wolf covariance shrinkage.

The resulting metric is:

**AMBF raw behavioural deviation**

This measures how far a behavioural window lies from the learned healthy behavioural distribution for its operating context.

---

# 17. AMBF Validation

The healthy AMBF baseline was validated using the held-out measurements.

### Measurement separation

- Training measurements: 60
- Validation measurements: 20
- Overlapping measurements: 0

### Validation window integrity

- Duplicate validation windows: 0
- Minimum windows per measurement: 6
- Maximum windows per measurement: 6
- Mean windows per measurement: 6

---

# 18. Healthy Reference Generalization

Training AMBF deviation statistics:

- Mean: 7.931409
- Median: 7.218554
- Standard deviation: 3.795254
- P95: 14.998639
- P99: 17.971971
- Maximum: 27.381105

Validation AMBF deviation statistics:

- Mean: 11.814508
- Median: 8.324059
- Standard deviation: 19.973756
- P95: 20.080747
- P99: 98.252219
- Maximum: 193.512242

Despite the presence of extreme healthy deviations, the majority of validation windows remain within the learned healthy reference range.

Only:

**11.67%**

of validation windows exceeded the training P95.

And:

**7.50%**

exceeded the training P99.

Therefore, the healthy reference demonstrates meaningful generalization while also revealing a small population of strong behavioural outliers.

---

# 19. AMBF Modality Contribution

The validation analysis decomposed behavioural deviation across the three modalities.

Across the 120 validation windows, the dominant modality was:

| Modality | Dominant Windows | Fraction |
|---|---:|---:|
| Vibration | 61 | 50.83% |
| Mechanical | 47 | 39.17% |
| Electrical | 12 | 10.00% |

This demonstrates an important property of the AMBF representation:

The system can identify not only that a behavioural deviation exists, but also which physical modality contributes most strongly to the observed deviation.

This will later support interpretable UniCortex intelligence.

---

# 20. Healthy Behavioural Outlier Finding

The most significant validation finding occurred in:

**Operating condition:** N09_M07_F10  
**Measurement:** 29

Observed values:

- Mean AMBF deviation: 63.553220
- Maximum AMBF deviation: 193.512242
- Mean reference percentile: 0.977901
- Maximum reference percentile: 1.000000

Approximate modality contributions:

- Mechanical: 27.94%
- Electrical: 6.46%
- Vibration: 65.60%

The deviation is therefore predominantly vibration-driven.

However, the bearing-state audit identifies the current K001 population as healthy.

Therefore this observation is **not classified as a fault**.

It is recorded as:

> **Healthy-reference behavioural outlier requiring further investigation.**

This distinction is intentionally preserved to avoid converting behavioural deviation into an unsupported fault claim.

---

# 21. Scientific Interpretation

Sprint 1 establishes the first research-defendable AMBF foundation for UniCortex.

The current system can:

1. Ingest native-rate industrial signals.
2. Preserve different sampling domains.
3. Generate temporally aligned behavioural windows.
4. Extract multimodal behavioural features.
5. Represent mechanical, electrical, and vibration behaviour separately.
6. Compress redundant feature spaces using modality-specific PCA.
7. Construct context-conditioned healthy behavioural references.
8. Calculate AMBF behavioural deviation.
9. Identify dominant physical modalities contributing to deviation.
10. Validate the representation using measurement-level separation.

---

# 22. What AMBF Does NOT Claim Yet

Sprint 1 does not claim:

- fault probability
- failure probability
- remaining useful life
- causal diagnosis
- degradation forecasting
- autonomous maintenance decisions

These capabilities require additional evidence, modelling, and validation.

The current AMBF score should therefore be interpreted strictly as:

> **A context-conditioned deviation from a learned healthy multimodal behavioural reference.**

---

# 23. Current Limitations

The current Sprint 1 foundation has several known limitations.

### 23.1 Healthy reference scope

The current reference population is K001.

Additional machines and bearing states are required for broader validation.

### 23.2 Operating-condition representation

The current baseline uses discrete operating-condition identifiers.

Future UniCortex intelligence can investigate more continuous context representations.

### 23.3 Healthy outliers

Some healthy measurements produce unusually high AMBF deviations.

These must be investigated before any universal anomaly threshold is established.

### 23.4 Fault-state validation

No damaged-bearing classification is performed in Sprint 1.

Fault-aware intelligence must be introduced only after appropriate damaged-state data and validation methodology are established.

### 23.5 Adaptive behaviour

The current implementation establishes the foundation of AMBF.

The full adaptive component will evolve in later UniCortex intelligence stages.

---

# 24. Sprint 1 Deliverables

Sprint 1 produced the following major components:

- Paderborn MATLAB loader
- K001 manifest builder
- K001 data-quality audit
- Signal-profile inspection pipeline
- Native-rate temporal windowing engine
- Behavioural feature extraction engine
- Thermal context alignment
- Behavioural dataset builder
- Behavioural dataset audit
- AMBF representation analysis
- Bearing-state audit
- Healthy AMBF baseline
- Measurement-aware validation
- AMBF modality contribution analysis
- Healthy-reference outlier analysis

---

# 25. Research Conclusion

Sprint 1 successfully establishes the behavioural intelligence foundation of UniCortex.

The system has progressed from raw industrial measurements to a structured multimodal behavioural representation and a validated context-conditioned healthy reference.

The key research observation is that machine behaviour cannot be represented reliably by a single undifferentiated signal or global threshold.

Instead, UniCortex models:

**Mechanical + Electrical + Vibration behaviour**

within the context of:

**Operating condition**

to produce:

**AMBF behavioural deviation**

with modality-level interpretability.

This establishes the foundation required for subsequent UniCortex intelligence.

---

# 26. Sprint 1 Final Status

**SPRINT 1 — COMPLETE**

The repository now contains a validated research foundation suitable for continuation into the next UniCortex intelligence stage.

No architectural shortcuts were introduced to artificially complete the sprint.

The healthy reference and its limitations have been explicitly documented for future research and evaluation.