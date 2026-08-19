# UniCortex — Sprint 2 Report
## AMBF Engine

**Sprint:** 2 — AMBF Engine  
**Machine:** K001  
**Health State:** Healthy Reference  
**Status:** COMPLETE

---

## 1. Objective

Sprint 2 builds the core **AMBF (Adaptive Machine Behavioural Fingerprint)** engine of UniCortex.

The objective is to transform heterogeneous machine measurements into a compact, structured behavioural representation that can be compared against a machine-specific healthy reference.

```text
Behavioural Features
        ↓
Modality-Specific AMBF Representation
        ↓
Machine-Specific Healthy Baseline
        ↓
Behavioural Fingerprint
        ↓
AMBF Evaluation
```

---

## 2. Sprint Deliverables

Sprint 2 implements:

- Modality-specific AMBF representation
- Machine-specific healthy baseline
- Context-conditioned baseline modelling
- Controlled baseline adaptation
- Behavioural fingerprint generation
- Canonical stratified measurement-level splitting
- AMBF representation evaluation
- Operating-condition structure analysis
- Measurement leakage validation
- Determinism validation

---

## 3. AMBF Representation

The behavioural dataset contains 32 engineered features across three sensing modalities.

| Modality | Input Features | AMBF Dimensions |
|---|---:|---:|
| Mechanical | 12 | 4 |
| Electrical | 8 | 3 |
| Vibration | 12 | 5 |
| **Total** | **32** | **12** |

The AMBF representation therefore provides:

**32 → 12 dimensions**

This corresponds to a **62.5% dimensional reduction**.

### Variance Retention

| Modality | Variance Retained |
|---|---:|
| Mechanical | 96.442% |
| Electrical | 99.895% |
| Vibration | 95.030% |

The representation retains substantial modality-specific behavioural information while producing a compact representation for downstream intelligence.

---

## 4. Machine-Specific Healthy Baseline

A machine-specific healthy baseline was implemented for:

```text
Machine: K001
Health State: Healthy
```

The baseline is conditioned on operating context:

```text
N09_M07_F10
N15_M01_F10
N15_M07_F04
N15_M07_F10
```

Each operating condition maintains modality-specific reference statistics.

This allows legitimate operating-condition-dependent behaviour to be represented separately from subsequent behavioural deviation.

---

## 5. Controlled Baseline Adaptation

A controlled baseline adaptation mechanism was implemented to allow the healthy reference to evolve only when observations satisfy explicit eligibility conditions.

The adaptation mechanism includes:

- Reference-distance eligibility
- Observation trust validation
- Minimum reference observations
- Bounded update rate
- Modality-specific reference updates
- Auditable adaptation history

The reference centre uses a bounded exponential moving update:

```text
new_center =
    (1 - α) × old_center
    + α × observation
```

Adaptation is treated as **healthy-reference maintenance**.

It is not an anomaly threshold or anomaly-classification mechanism.

---

## 6. Behavioural Fingerprint

The AMBF fingerprint provides a compact representation of machine behaviour.

Each fingerprint preserves:

- Machine identity
- Measurement identity
- Source-file provenance
- Operating condition
- Temporal window information
- AMBF behavioural vector
- Representation metadata

Conceptually:

```text
Machine
   ↓
Measurement
   ↓
Operating Condition
   ↓
Temporal Window
   ↓
12-Dimensional AMBF Fingerprint
```

This fingerprint becomes the behavioural representation used by the subsequent behavioural-deviation layer.

---

## 7. Canonical Measurement-Level Split

A reusable stratified measurement-level split was implemented to ensure research-valid train/validation separation.

### Training Measurements

| Operating Condition | Measurements |
|---|---:|
| N09_M07_F10 | 15 |
| N15_M01_F10 | 15 |
| N15_M07_F04 | 15 |
| N15_M07_F10 | 15 |
| **Total** | **60** |

### Validation Measurements

| Operating Condition | Measurements |
|---|---:|
| N09_M07_F10 | 5 |
| N15_M01_F10 | 5 |
| N15_M07_F04 | 5 |
| N15_M07_F10 | 5 |
| **Total** | **20** |

### Resulting Data

```text
Training windows:           361
Validation windows:         121
Overlapping measurements:     0
```

The split is performed at the **measurement level**, rather than randomly splitting individual windows.

This prevents windows originating from the same physical measurement from appearing in both training and validation populations.

---

## 8. AMBF Representation Evaluation

The AMBF representation was fitted only on training measurements and evaluated on held-out validation measurements.

All four operating conditions were represented in the validation population.

### Within-Condition Structure

| Operating Condition | Windows | Mean Distance | Median Distance | P95 Distance |
|---|---:|---:|---:|---:|
| N09_M07_F10 | 30 | 4.7363 | 4.0793 | 10.4137 |
| N15_M01_F10 | 30 | 3.2168 | 3.0805 | 5.3861 |
| N15_M07_F04 | 31 | 3.3228 | 3.2609 | 5.1800 |
| N15_M07_F10 | 30 | 2.7805 | 2.8077 | 4.1449 |

### Between-Condition Structure

| Condition Pair | Mean Distance |
|---|---:|
| N09_M07_F10 ↔ N15_M01_F10 | 10.3465 |
| N09_M07_F10 ↔ N15_M07_F04 | 9.1408 |
| N09_M07_F10 ↔ N15_M07_F10 | 8.3555 |
| N15_M01_F10 ↔ N15_M07_F04 | 9.6722 |
| N15_M01_F10 ↔ N15_M07_F10 | 8.1130 |
| N15_M07_F04 ↔ N15_M07_F10 | 6.8751 |

The results show meaningful operating-condition-dependent structure in the AMBF space.

Between-condition distances are generally greater than within-condition distances.

---

## 9. Operating-Condition Separation

The descriptive operating-condition silhouette score was:

```text
0.539526
```

This provides evidence that the four operating-condition populations have meaningful structure in the AMBF representation.

This score is interpreted strictly as a **representation-structure metric**.

It is not treated as:

- Fault-detection accuracy
- Anomaly-classification accuracy
- Anomaly threshold
- Predictive-maintenance performance

---

## 10. Modality Structure

The validation AMBF representation produced the following modality-level magnitude statistics:

| Modality | Dimensions | Mean L2 Magnitude | Median L2 Magnitude | P95 L2 Magnitude |
|---|---:|---:|---:|---:|
| Mechanical | 4 | 3.3101 | 3.5433 | 4.2858 |
| Electrical | 3 | 2.5851 | 2.3359 | 4.2944 |
| Vibration | 5 | 3.1684 | 2.8907 | 5.2035 |

These statistics describe the structure of the modality-specific AMBF subspaces.

They are not treated as fixed anomaly weights or hardcoded decision thresholds.

---

## 11. Determinism Validation

The AMBF transformation was executed repeatedly on the same validation dataset.

Results:

```text
Maximum absolute difference: 0.000000000000
Mean absolute difference:    0.000000000000
```

The evaluated AMBF transformation is deterministic.

---

## 12. Measurement Leakage Audit

The final evaluation confirmed:

```text
Training measurements:        60
Validation measurements:      20
Overlapping measurements:      0
```

This confirms that no measurement-level overlap exists between training and validation populations.

This is important because one physical measurement generates multiple temporal windows.

---

## 13. Research Interpretation

Sprint 2 demonstrates that:

1. Heterogeneous machine behavioural features can be compressed from **32 to 12 dimensions**.
2. The modality-specific representations retain approximately **95–100% of their variance**.
3. Held-out healthy measurements preserve meaningful operating-condition structure.
4. Between-condition distances are generally higher than within-condition distances.
5. The AMBF transformation is deterministic.
6. The evaluation contains zero measurement-level leakage.
7. A context-conditioned machine-specific healthy baseline can be constructed.
8. Controlled reference adaptation can be performed under explicit eligibility conditions.

These results validate the AMBF representation as the behavioural foundation for Sprint 3.

---

## 14. Scope and Limitations

Sprint 2 evaluates the AMBF representation using healthy K001 data.

Sprint 2 does **not** claim:

- Fault-detection accuracy
- Anomaly-classification accuracy
- Maintenance prediction accuracy
- Remaining useful life prediction
- Generalisation across all machines
- Superiority over competing anomaly-detection methods

The current results validate the **behavioural representation foundation**, not the complete predictive-maintenance system.

Fault and anomaly evaluation is explicitly reserved for Sprint 3.

---

## 15. Sprint 2 Verdict

**STATUS: COMPLETE**

The AMBF Engine has reached a research-defensible state for the intended Sprint 2 scope.

### Key Validated Results

```text
32 → 12 dimensions
62.5% dimensional reduction

Mechanical variance retained: 96.442%
Electrical variance retained: 99.895%
Vibration variance retained: 95.030%

Operating-condition silhouette: 0.539526

Measurement overlap: 0
```

The locked UniCortex behavioural pipeline is:

```text
Machine
   ↓
Behavioural Features
   ↓
AMBF Representation
   ↓
Healthy Baseline
   ↓
Behavioural Fingerprint
   ↓
Behavioural Deviation
```

---

## 16. Transition to Sprint 3

Sprint 3 will extend the locked AMBF foundation into:

**Behavioural Anomaly Intelligence**

The next-stage pipeline is:

```text
Machine
   ↓
Behavioural Features
   ↓
AMBF Fingerprint
   ↓
Context-Conditioned Healthy Baseline
   ↓
Behavioural Deviation
   ↓
Normal / Drift / Anomaly State
   ↓
Temporal Anomaly Intelligence
```

Sprint 3 will answer:

> **Has the machine's behaviour deviated meaningfully from its expected healthy behaviour?**

The AMBF representation, machine-specific baseline, fingerprint structure, provenance model, and canonical measurement-level evaluation methodology established in Sprint 2 remain locked foundations for Sprint 3.

---

## 17. Final Statement

Sprint 2 establishes the core behavioural intelligence foundation of UniCortex.

AMBF is not treated as a generic dimensionality-reduction step. It provides a structured behavioural space in which machine-specific healthy behaviour can be represented, compared, and subsequently analysed for meaningful deviation.

The Sprint 2 implementation is research-defensible within its defined healthy-reference evaluation scope.

**Sprint 2 is complete.**

**Next: Sprint 3 — Behavioural Anomaly Intelligence.**
