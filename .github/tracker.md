# MILGRAU — Scientific and operational work tracker

This tracker prioritizes **scientific validity, user operation and complete documentation** of MILGRAU. Items are checked when the stated task has actually been reviewed and completed; a passing automated test or a finished prose page is not proof of independent scientific validation.

## Codex handoff

**Resume here · 17 December 2026 · main · Phase 1**

**Next task:** inventory historical LIBIDS turbulence rejections in read-only mode. The tracker has no recorded acceptance of the historical recovery. Start with the [Level 0 validation workbook](../docs/level0_validation_workbook.md) and the [Phase 1 checklist](#phase-1-data-integrity).

**First deliverable.** For each session, report accepted and rejected counts, rejection reasons, header duration, shot count, effective laser frequency, inferred duration and discrepancies. Distinguish plausible timestamp rounding from inconsistent records. List candidate sessions for recovery and affected downstream products. Record input and product hashes before any reprocessing.

**If observations are unavailable**, check the inventory and QA code against synthetic cases, record missing inputs and leave observational acceptance open. Keep raw files, existing NetCDFs and private reports outside Git.

### Instructions for the next Codex session

1. Read this handoff and the relevant phase. Check the current branch, working tree, applicable repository instructions and recent changes. Verify the evidence before assuming an item is still open.
2. Work within the user's requested scope. For historical checks, preserve previous evidence and write comparison candidates separately. A checklist entry grants no permission for remote SCC mutations, CDS downloads or bulk reprocessing.
3. Isolate scientific changes by method. Record the revision, configuration, inputs, commands, tests and differences in values, masks and metadata. Use the frozen baseline when available. Distinguish synthetic results from observations.
4. At handoff, update the resume point with the date, phase, task or audit ID, evidence, unresolved questions and next action. Move completed checks to the final section. Keep each audit row once, preserve its ID and links, and retain outstanding acceptance work even after implementation.

**Reusable prompt**

> Read .github/tracker.md in spulidar/milgrau. Resume the first open task under Codex handoff within the scope of my request. Check existing evidence, report what you verified and record the next reproducible step. Leave real-data checks open if only synthetic evidence is available.

## Roadmap

| Phase | Focus | Evidence needed to advance |
| --- | --- | --- |
| [1](#phase-1-data-integrity) | Historical integrity and recovery | Exposure inventory, reproducible failure cases and a safe recovery plan |
| [2](#phase-2-golden-baseline) | Frozen observations and regression tests | Reproducible L0–L2 comparisons with traceable inputs |
| [3](#phase-3-scientific-methods) | Geometry, signal corrections and molecular physics | Separate comparison and review for each method change |
| [4](#phase-4-cloud-mask) | Cloud diagnostics and integration decision | Reviewed masks and measured effects on L2 selection |
| [5](#phase-5-scientific-validation) | Independent scientific and SCC checks | Matched real cases, uncertainty and documented limitations |
| [6](#phase-6-performance-and-documentation) | Performance, compatibility and documentation | Benchmarks, reproducible environment and reviewed guides |

This is a suggested sequence. Review cloud algorithms and prepare documentation in parallel. Establish the baseline before changing scientific outputs. See [completed work](#completed-work-and-evidence) for prior implementations and follow-up checks.

No remotely destructive SCC action or new CDS download is implied by any unchecked gate. An SCC upload acknowledgement alone does not complete the ELPP/ELDA validation.

## Technical and scientific audit of 17 November 2026

This review compares MILGRAU 2026.10 with `main` on 17 December 2026 ([bad0365](https://github.com/spulidar/milgrau/commit/bad0365bc4f41da7e52cfa1a8b2b1f6434e01a04)). All 42 IDs and severity ratings follow the original audit. Earlier tasks remain active, including the investigation of historical turbulence acquisitions.

**Implemented** means the main change is in place or an existing safeguard gained regression coverage. **Partial** means some work remains on the proposed change. **Pending** means the proposed evaluation or change is still open. A dash in the commits column means the review found no specific implementation commit.

The commits document engineering work. For scientific acceptance, record sessions, input hashes, method versions, criteria and observed differences. Preserve previous products. [CI for the reviewed revision](https://github.com/spulidar/milgrau/actions/runs/50062598606) passed. Real-data validation and authorization for remote SCC operations remain separate requirements.

Audit key: O = operations and safety, C = science, P = provenance and contracts, A = architecture, L = CLI and logs, D = performance, T = tests and documentation. The tables below group open findings by phase. Implemented findings appear at the end.

## Phase 1. Data integrity

Start with the inventory above. Trace **O01** profile identity through dark current and SCC derivatives, then check solar partitions. Test **P02** reuse before planning incremental recovery. Verify **O02**, **O04** and **O05** against failures before replacing any previous product.

### B. LIBIDS — Level 0

- [ ] **Investigate possible false rejections of historical turbulence acquisitions in LIBIDS (L0) QA and validate safe recovery.** During archive reprocessing, some turbulence sessions lost all measurements to `invalid_or_inconsistent_duration`, sometimes alongside `shot_count_outlier`. Plausible short acquisitions included 10 shots at 20 Hz (0.5 s physically, 1 s in the Licel header). Logs also showed zero header durations and larger discrepancies, including 601 shots at 20 Hz (about 30.05 s physically versus about 60 s in the header). Per-file comparisons now use fractional durations without integer rounding. **Historical data still require scientific validation.** Check timestamp semantics and resolution, historical settings and effective laser frequency against original files. Assess duration and shot tolerances by acquisition regime, including mixed groups, zeros and systematic discrepancies, while retaining rejection of genuinely invalid files. Check SCC time normalization and provenance. Test accepted and rejected real cases from different years. Define incremental recovery for fully and partially rejected sessions **while preserving existing NetCDF files and prior evidence**. Record results, acceptance criteria and regression tests before closing.
- [ ] Check any classification ambiguity caused by raw paths containing
  the string `dark` before changing the observed data-selection behavior.

### Numerical-science regression discovered during documentation

- [ ] Audit historical L0/L1/L2 and SCC-derived partitions to identify
  whether previous microsecond-backed processing affected published results;
  preserve source and product hashes before any reprocessing.
- [ ] Validate solar thresholds with actual SPU observation midpoints and an
  independent ephemeris on a representative transition night.

### Recovery and publication

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **P02** · Reuse and invalidation | High | Partial | Code and configuration identities are stage-specific. L0 reuse still relies on raw file name, size and modification time. | [89e451d](https://github.com/spulidar/milgrau/commit/89e451d385b67a251fea411aca3743d0f88bd127), [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1), [fd6208e](https://github.com/spulidar/milgrau/commit/fd6208e69378a080f0bf97d376805c87b31b6b82) | Detect byte changes that preserve size and modification time. Measure cost and confirm that visualization edits preserve reuse. |
| **O02** · NetCDF publication | High | Partial | L0, L1 and L2 write temporary files before replacement. L2 also validates the product contract. | [fd6208e](https://github.com/spulidar/milgrau/commit/fd6208e69378a080f0bf97d376805c87b31b6b82), [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1), [89e451d](https://github.com/spulidar/milgrau/commit/89e451d385b67a251fea411aca3743d0f88bd127) | Reopen and validate L0/L1 consistently before publication. Test interruptions, close and rename failures and concurrent reads on the operational volume. Verify the previous hash. |
| **O04** · Partial products and alerts | Medium | Partial | The summary and CLI report partial products, including reused ones. The freshness check accepts `retry_partial`. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Connect retry policy to recoverable causes in the operational workflow. Test one failed wavelength and promote a replacement only after validation. |
| **O05** · Corrupt inputs and quarantine | Medium | Partial | An entirely unreadable batch fails with a rejection manifest. Quarantine records intent before moving files and attempts rollback on failure. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Test recovery between the move and confirmation. Verify hashes and inventory rejected inputs by stage. |

## Phase 2. Golden baseline

Select representative clean-air, aerosol, low-cloud, cirrus, opaque, twilight and turbulence sessions across instrument periods and atmospheric sources. Start with unaffected cases from Phase 1. Label uncertain historical outputs as comparison candidates.

Freeze raw and dark inputs, accepted/rejected identities, configuration and calibration snapshots, atmospheric files, method versions, seeds and original L0/L1/L2 products. Verify **P01** lineage. Use the [NetCDF comparator](../tests/validation_helpers/golden_compare.py) to check coordinates, flags, NaN locations and numeric differences with documented tolerances. Record skipped comparisons explicitly. Reserve independent scientific acceptance for Phase 5.

- [ ] Run representative **real-data** Level 0/1/2 scientific comparisons under identical source settings.
- [ ] Provide a reproducible, scientifically annotated real Level 0 processing example.
- [ ] Compare Level 0 output and runtime performance against a validated historical baseline.
- [ ] Provide a reproducible, scientifically annotated real Level 1 example.

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **T01** · Test coverage and runtime | Medium | Partial | An L0→L1 integration test covers a corrupt input and injected failure. A NetCDF comparator is available. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29), [1db95eb](https://github.com/spulidar/milgrau/commit/1db95ebf81d00368c21916ba1c6f381c21d149eb) | Extend the case through L2, test process termination and mark slow tests while retaining the full CI suite. |

## Phase 3. Scientific methods

Resolve units and geometry first. Review the photon background, molecular ratio and receiver response before interpreting inversion differences. Compare each candidate against Phase 2 under identical source settings. Preserve the previous method and record the decision for each candidate.

### C. LIPANCORA — Level 1

- [ ] Assess instrumental edge cases and scientific differences across historical station profiles.

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **C06** · Meter/kilometer heuristic | Medium | Pending | LEBEAR and KFS still infer kilometers when the grid maximum is at most 100. | — | Use declared units and explicit legacy conversion. Test short meter grids, kilometers, missing units and a 30 km profile. |
| **C05** · Pointing angle and distance units | High | Pending | L0 records the angle. L1 treats range bin centers as height above the station. | — | Reject or flag tilted observations until range and height are separate. Test vertical and 30° geometries, range-corrected signal and transmission. |
| **C01** · Photon-counting background | High | Pending | Median and MAD can both reach zero at low counts. | — | Compare exposure-based rates with the current estimator on Poisson series with dark counts and contamination. Measure bias, coverage and effects on molecular reference selection. |
| **C02** · Molecular lidar ratio | High | Pending | Nominal and Monte Carlo KFS paths use 8π/3 sr. | — | Derive the ratio by band from the approved molecular model. Test both branches at 355 and 532 nm against an independent simulation. |
| **C03** · Filters, Cabannes scattering and Raman wings | High | Pending | The receiver spectral response still needs characterization. | — | Obtain curves by channel, polarization and temperature. Compare narrow and broad passbands to distinguish total extinction from detected backscatter. |
| **C07** · Dark current and dead time | High | Pending | Dark subtraction precedes nonlinear dead-time correction. | — | Characterize the detector on the bench. Compare both correction orders, saturation and the uncertainty derivative across count rates. |
| **C08** · Analog and photon-counting gluing | Medium | Pending | Gluing uses ordinary least squares and inverts the fitted line. | — | Compare with a fit that accounts for errors on both axes. Measure gain, intercept and discontinuity on synthetic and observed pairs using identical masks. |
| **C11** · Atmospheric transitions and dry air | Medium | Partial | Provenance identifies hourly atmospheric files. Continuity at the USSA76 transition remains open. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab) | Record quality by height. Measure temperature, pressure and density jumps in truncated profiles and assess humidity separately. |

## Phase 4. Cloud mask

The reference scripts can be reviewed immediately. Compare the optional L1 diagnostic with Phase 2 cases before considering changes to L2 eligibility. Record whether the reference scripts are available and which revisions were evaluated.

### Cloud mask review

- [ ] Determine whether preliminary `level2.cloud_screening` should remain
  an explicitly disabled research API, be integrated or be retired. See the [cloud mask review](#cloud-mask-review).
- [ ] **Evaluate how to integrate the two supplied reference scripts into MILGRAU.** Compare Giovanni Souza’s `mascara_nuvens.py` (v1, 5 November 2026) and `figura_nuvens.py` with the existing [cloud screening functions](../milgrau/level2/cloud_screening.py) and [quicklooks](../milgrau/viz/quicklooks.py). Record the source versions and recommend whether to extend, replace or retain the experimental API.
  - **Detection.** Reproduce the L1 `532.PC` case. Check the pressure/temperature proxy, vertical rebinning, local percentile baseline, MAD noise estimate, adjacent bins and persistence across profiles. Test the tropopause fallback, missing channels and invalid values. Prevent temporal gaps from joining separate clouds.
  - **Profile selection.** Separate the time–height cloud mask from profile exclusion. Evaluate the prototype’s 9 km high-cloud threshold, opacity test (15.5–18.5 km signal below 30% of the local reference) and one-profile padding. Check when low clouds are retained and how nighttime selection affects coverage. Treat thresholds as candidates for validation.
  - **Data and plots.** Map the prototype’s `.npz` fields to a proposed diagnostic product with UTC times, heights, cloud base, opacity, exclusion reasons, missing-data flags and method provenance. Verify that the mask aligns with the RCS quicklook after subsampling and gap insertion. Replace machine-specific paths with MILGRAU configuration.
  - **Acceptance.** Compare manually reviewed clear, aerosol-rich, low-cloud, cirrus and opaque cases across day/night transitions. Report false detections, missed clouds, retained profiles and changes to L2 reference selection and retrievals. Keep screening opt-in during evaluation and verify unchanged outputs when disabled.

## Phase 5. Scientific validation

Use the frozen cases to evaluate overlap, negative aerosol bias, uncertainty and inversion boundaries. Compare atmospheric sources using matched observations and verify **O06** archives. Check **O03** replacement safeguards and **O07** transport protections in simulation before any separately authorized remote work.

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **C04** · Geometric overlap | Medium | Pending | The geometry model is diagnostic. The 600 m cutoff does not establish full overlap. | — | Document the uncertain range and measure overlap and uncertainty by channel and configuration before changing masks or inversion. |
| **C09** · Negative aerosol values | Medium | Pending | The operational product can clip negative values to zero. | — | Document the policy and compare a signed diagnostic in clean air and weak aerosol. Quantify bias, integral and coverage by day and night. |
| **C10** · Uncertainty budget | High | Pending | Monte Carlo runs hold the molecular profile fixed. | — | List uncertainty sources and test correlated temperature and pressure perturbations. Measure coverage by source and segment. |
| **C12** · Extinction and boundary conditions | High | Pending | Extinction depends on backscatter and the assumed lidar ratio. | — | State this dependence in products. Vary lidar ratio, reference contamination and path interruptions in both branches. Compare with Raman observations where available. |
| **C13** · Retrieval and external validation | High | Partial | The comparator detects numerical drift, flag changes and NaN differences. The local manifest test skips when the baseline is absent. | [1db95eb](https://github.com/spulidar/milgrau/commit/1db95ebf81d00368c21916ba1c6f381c21d149eb) | Freeze real clear-air and aerosol-layer sessions. Match time, height, resolution, atmosphere and lidar ratio to an independent reference. Record residuals and acceptance decisions. |

### Atmospheric and SCC acceptance

- [ ] Validate the source-specific atmosphere and timestamp/vertical-coverage provenance in real observations.
- [ ] Verify SCC packages, local checksums and non-destructive scientific source retention.
- [ ] Obtain separately authorized remote SCC validation on a suitable ID with completed ELPP/ELDA and downloaded outputs.
- [ ] Perform final real-data scientific and remote SCC acceptance before claiming validated production use.

### D. Molecular atmosphere and meteorological sources

- [ ] Explain the relationship of pressure/temperature to molecular density and Rayleigh terms.
- [ ] Document ERA5 fields, temporal/vertical mapping, coverage and reanalysis limitations.
- [ ] Explain University of Wyoming observed-sounding selection and station representativeness.
- [ ] Explain local historical NOAA IGRA2 use, archive preparation and observed launch identity.
- [ ] Explain USSA76 as a modeled whole-hour fallback or an explicit vertical extension.
- [ ] Verify source preference and per-hour fallback behavior under realistic missing-data conditions.
- [ ] Document global CDS queue observation, its non-guaranteed nature and threshold calibration.
- [ ] Validate the practical `--radiosonde-only` workflow including 12-hour launch selection.
- [ ] Demonstrate the atmospheric time/height interpolation with an actual observation.
- [ ] Verify per-hour source labels, radiosonde cache/provider identity, source offset and USSA76 fraction.
- [ ] Compare ERA5, Wyoming, IGRA2 and USSA76 in real cases and discuss resulting molecular differences.
- [ ] Demonstrate how a change in atmosphere source affects Level 1 and Level 2 scientific outputs.

### F. SCC — scientific interoperability

- [ ] Explain the SCC purpose and differences between its processing and MILGRAU scientific products.
- [ ] Document SCC inputs produced from long continuous sessions and day/night partitions.
- [ ] Explain lidar-ratio and observed-sounding ancillary inputs with actual scientific source identity.
- [ ] Validate Wyoming/IGRA2 sounding selection, station/time/provenance and retained hash evidence.
- [ ] Demonstrate safe local SCC input validation and dry-run.
- [ ] Document intentional uploads, remote status and finished-result download with one approved ID.
- [ ] Explain ELPP/ELDA outputs and success/incomplete/failure states using actual remote examples.
- [ ] Document historical data retention and no-silent-replacement rules for operators.
- [ ] Prepare a real MILGRAU-versus-SCC scientific comparison, with matched input/method assumptions.

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **O10** · SCC recovery and locking | Medium | Partial | The journal associates events with `run_id`. Tests block ambiguous restarts in `deleting`, `remote_deleted` and `uploading`. | [8092d2e](https://github.com/spulidar/milgrau/commit/8092d2e168aa87bf78eab1dbee653e54b2de385a), [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29) | Interrupt a real process and test two hosts. Check reconciliation with the previous archive without repeating DELETE or POST. |

## Phase 6. Performance and documentation

Profile the validated workflow before optimizing it. Compare cold and warm runs with the same inputs and seed. Confirm output equivalence and estimate throughput across instrument periods before proposing archive-wide processing.

### Runtime and resource use

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **D01** · Numba cold starts and scaling | Medium | Pending | Both KFS Numba kernels still lack explicit caching. | — | Benchmark `cache=True` in cold and warm LEBEAR runs. Record environment and threads and compare arrays and masks before adoption. |
| **D02** · Retrieval bottleneck | High | Pending | Monte Carlo dominated the audited synthetic session runtime. | — | Reprofile catalog and candidate selection. Precompute only invariant indices, windows and weights. Reassess eligibility on each draw and compare with a fixed seed. |
| **D03** · I/O, memory and historical processing | Medium | Partial | L1 streams corrections. | [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1) | Measure bytes, profiles, bins, cached hours, stage timings and peak memory by instrument era. Estimate throughput before reprocessing the archive. |

### Data contracts, environment and access

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **P03** · NetCDF and CF | Medium | Partial | L1 diagnostic flags have numeric values matching the variable type. | [0ee0343](https://github.com/spulidar/milgrau/commit/0ee034333f2b0568218ce0d46cf51dc8a7fa01da) | Choose a CF version and review coordinates, units and uncertainty links. Run a CF checker, xarray and netCDF4 while preserving the SCC contract. |
| **P04** · Repeated catalogs and documents | Medium | Partial | Loading captures YAML so mid-run edits cannot change provenance. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab) | Evaluate product-specific subsets with full catalogs retrievable by hash. Verify offline reading and compatibility before reducing embedded copies. |
| **P05** · Versions and migration | High | Partial | Schema and method versions, legacy handling and rejection of unknown versions are in place. | [0ee0343](https://github.com/spulidar/milgrau/commit/0ee034333f2b0568218ce0d46cf51dc8a7fa01da) | Complete the L0/L1/L2 and SCC reader matrix. Test migration to new paths while preserving originals. |
| **P06** · Environment and CI | Medium | Partial | Provenance records the runtime environment. CI installs the SCC extra, runs `pip check` and tests wheel installation. | [0ee0343](https://github.com/spulidar/milgrau/commit/0ee034333f2b0568218ce0d46cf51dc8a7fa01da) | Pin scientific dependencies with hashes, test minimum and current versions and compare the baseline on two systems. |
| **O08** · Recipe and diagnostic disclosure | High | Partial | YAML checks reject sensitive patterns. Errors and SCC journal events redact secrets. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab) | Define publishable fields, protect the complete recipe and check NetCDF, stdout, stderr and SQLite for dummy secrets. |
| **O09** · Explorer paths and access | Medium | Partial | Tests cover symlinks, directory traversal, absolute paths, file swaps and POST requests. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Validate proxy authentication on shared deployments, exposed metadata and concurrent read limits. |

### Maintenance and operator interfaces

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **A01** · Long functions and parameter lists | Medium | Partial | Selected L2 functions were split and have a 150-line regression guard. | [d6bb8f2](https://github.com/spulidar/milgrau/commit/d6bb8f2738f152bb7d5fc27b26f7597f649db4d4) | Recount long functions and parameters across the package. Reduce Monte Carlo context arguments and compare variables, metadata and public APIs. |
| **A04** · Exceptions and sentinels | High | Partial | Internal tropopause errors and invalid photon-counting flag dimensions now surface. Missing channels retain conservative handling. | [88e7aa4](https://github.com/spulidar/milgrau/commit/88e7aa468200c6edd7af411976cf0ccf51eeefaa) | Review remaining broad catches, name sentinel values and distinguish missing inputs, invalid data and internal errors through validity states. |
| **L01** · CLI and SCC contracts | Medium | Partial | The SCC CLI and journal correlate operations through `run_id`. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29), [8092d2e](https://github.com/spulidar/milgrau/commit/8092d2e168aa87bf78eab1dbee653e54b2de385a) | Align summaries and exit codes while preserving automation. Test success, partial results, recoverable errors, invalid configuration and fatal failures. |
| **T02** · Documentation and CLI help | Low | Partial | Tests check SCC subcommand help and L0 documentation against provenance fields. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29) | Generate fixtures for all three levels. Check metadata, examples, default options and exit codes against documentation. |

### Cleanup and deprecation review (non-destructive)

The [cleanup review register](../docs/cleanup_review.md) is maintained alongside
documentation. Do **not** delete code merely because a module is unused by
the current CLI: it may be a supported scientific API or retained method.

- [ ] Review `Processing_level` attribute wording for canonical L0 versus SCC
  interoperability while preserving product-reader compatibility.
- [ ] Confirm no credentials, private datasets, generated NetCDF files, caches, logs or operational journals were committed.

### Extensive scientific documentation checklist

**Goal:** create a complete, independently reviewed user and scientific reference for MILGRAU, from the Licel acquisition to interpretation of aerosol optical products. Documentation must reflect the **implemented** methods and their limits; it must not imply a parameter, observational evidence or scientific comparison that has not been established.

**Documentation format:** each guide should progressively cover scientific objective, input and conditions, physical foundations, operator commands, outputs/units, important settings, QA diagnostics, assumptions/limits, a reproducible real observation and literature. The initial guide pages are available. The detailed evidence and example reviews remain open across the phases above and below.

**Unfinished acceptance evidence:** a clean user-workstation installation,
real-data session/file/date selection examples, side-by-side incremental/reprocess
cases, cross-era directory/SCC product validation, manual accessibility review,
a real Level 0 example and independently approved historical equivalence/runtime
measurements. These tasks remain unchecked; synthetic CI is not proof of
historical scientific equivalence.

### A. General documentation and operation

- [ ] Verify installation and first-run instructions on a clean environment and representative workstation.
- [ ] Review complete-session, single-session, local-date and file-selection examples against real data.
- [ ] Document incremental reuse, forced reprocessing and figure-only operation with before/after evidence.
- [ ] Verify output folder layout and NetCDF file naming across instrument periods and SCC modes.
- [ ] Review accessibility, cross-links and examples across all main guides.

### E. LEBEAR — Level 2

- [ ] Define physical backscatter, extinction and scattering ratio with units and interpretation.
- [ ] Explain time-block reduction, segment rules, support and progressive vertical resolution.
- [ ] Document analog/photon-counting gluing and allowed single-channel fallback.
- [ ] Derive molecular backscatter/extinction calculations from saved Level 1 conditions.
- [ ] Document molecular Rayleigh reference search and scientific acceptance diagnostics.
- [ ] Explain the physical/mathematical basis of two-sided Klett–Fernald–Sasano inversion.
- [ ] Explain backward/forward valid paths, endpoints, gaps and fixed-height limitations.
- [ ] Document monthly aerosol lidar-ratio assumptions and their unresolved original derivation.
- [ ] Explain the effect of lidar-ratio/reference assumptions on retrieved extinction/backscatter.
- [ ] Document selection-aware Monte Carlo and interpretation of random versus systematic limitations.
- [ ] Explain finite signals versus valid optical retrievals, complete/partial/failed products.
- [ ] Produce a full Level 2 dictionary of variable/coordinate/attribute units and quality semantics.
- [ ] Provide an annotated real example of retrieved profiles and uncertainty interpretation.
- [ ] Compare selected real observations with supported independent or external-chain evidence.

### G. Results, visualization and reproducibility

- [ ] Document the available L0/L1/L2 figures and how to read axes, units and support.
- [ ] Validate Explorer operation and its interpretation limits using real products.
- [ ] Explain all quality flags, absent values, incomplete products and `NaN` semantics.
- [ ] Describe scientific provenance fields and procedures for inspecting source identity.
- [ ] Summarize physical and methodological limitations of each reported product.
- [ ] Provide reproducible examples covering different historical station configurations.
- [ ] Verify every published example command against the integrated branch.
- [ ] Check references, equations, physical symbols, units and DOI provenance.
- [ ] Perform a complete independent scientific review of the documentation.
- [ ] Mark each documentation guide "reviewed" only after real-case validation and reference checking.

### Required structure and completion criteria

A section should be marked complete only after it provides, where appropriate:

- Scientific objective and physical basis.
- Necessary observations, instrument context and configuration.
- Operator commands that were tested.
- Outputs, units and interpretation.
- QA criteria, assumptions and limitations.
- At least one representative real observation and reproducible result.
- Supporting scientific references and review date.

**Status:** first-pass guides and revised README written; extensive validation, detailed variable dictionaries and real-data worked examples remain pending.

## Completed work and evidence

This section records completed engineering and documentation work. The remaining checks in the last column belong to the relevant phases above. Recheck **A02**, **A03**, **A05**, **A06** and **L02** during Phase 6 maintenance.

### Implemented audit findings

| ID and finding | Severity | Status | Current evidence | Commits | Next action or check |
| --- | --- | --- | --- | --- | --- |
| **O01** · Signal–time alignment in L0 | Critical | Implemented | The parser tracks accepted profiles. Tests cover reversed filenames, a truncated middle file, duplicate names, dark current and SCC derivatives. | [fd6208e](https://github.com/spulidar/milgrau/commit/fd6208e69378a080f0bf97d376805c87b31b6b82) | Identify exposed historical sessions. Compare timestamps, shots and signals with raw records and preserve earlier products. |
| **O03** · SCC replacement | High | Implemented | Replacement requires a verified backup by default. A waiver requires one explicit ID and confirmation. Batch waivers are blocked. | [fbc37fa](https://github.com/spulidar/milgrau/commit/fbc37fa5a5ff80077b3d78b2c830bdb4b1ca8a43) | Check the plan, archive and journal per ID in a simulation. Obtain separate authorization for remote validation. |
| **O06** · Atmospheric modes | High | Implemented | Switching modes protects the previous L1 and archives the revision by hash. | [763a08d](https://github.com/spulidar/milgrau/commit/763a08dfc702d828b6f2f2af86c309eb286e0186) | Run default → radiosonde → default with frozen inputs. Check revisions, hourly sources and the L1 hash in each L2. |
| **O07** · SCC credentials and transport | Low | Implemented | The client enforces TLS and origin restrictions. Tests use dummy credentials to detect disclosure. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Repeat the tests when changing the HTTPS origin or transport and inspect the resulting logs. |
| **P01** · Hash chain | High | Implemented | L0 records an ordered measurement and dark manifest. L1 and L2 record upstream hashes. Hourly atmospheric hashes are available. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab), [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1), [89e451d](https://github.com/spulidar/milgrau/commit/89e451d385b67a251fea411aca3743d0f88bd127) | Check the chain on real sessions, including calibrations and sources without local files. Test incremental invalidation separately under P02. |
| **A02** · Dependencies and SCC | Medium | Implemented | The refactor removed detected cyclic import pairs and added a static check. | [8092d2e](https://github.com/spulidar/milgrau/commit/8092d2e168aa87bf78eab1dbee653e54b2de385a) | Maintain the check. Test imports with and without the SCC extra and verify equivalent exported packages. |
| **A03** · Inverted dependencies | Medium | Implemented | Explorer no longer depends on the CLI. I/O contracts are separate from the L2 implementation. A test guards these boundaries. | [763a08d](https://github.com/spulidar/milgrau/commit/763a08dfc702d828b6f2f2af86c309eb286e0186) | Compare JSON, CLI and HTML for the same input and preserve public names. |
| **A05** · Configuration | Medium | Implemented | Tests cover shared validators, strictness and effective recipe resolution by stage. | [d6bb8f2](https://github.com/spulidar/milgrau/commit/d6bb8f2738f152bb7d5fc27b26f7597f649db4d4) | Maintain the mapping from options to consumers. Check API and configuration defaults after each change. |
| **A06** · Packaged validation code | Low | Implemented | Background, two-sided inversion and weighted Rayleigh helpers moved to `tests/validation_helpers`. | [763a08d](https://github.com/spulidar/milgrau/commit/763a08dfc702d828b6f2f2af86c309eb286e0186) | Document how to reproduce experiments and check external users of former import paths. |
| **L02** · Processing stages and formatting | Medium | Implemented | Regression tests cover rotating JSONL logs, `run_id` and multiline tracebacks. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29) | Standardize stage names and messages at their source. Test simultaneous runs and retrieve alerts by ID. |

**Current branch:** `main`. The SCC/atmosphere integration was fast-forward merged on 11 November 2026 at commit `1bfec134e8a0246d733dbe0ec31bd120383f2559`. Future documentation improvements and real-data scientific validation continue on `main`.

### Current processing state

| Area | Current operational state | Still to validate |
| --- | --- | --- |
| **LIBIDS / Level 0** | Continuous Licel sessions, historical instrument context, acquisition QA and reconstructible header cache | Equivalence and performance on representative real historical acquisitions |
| **LIPANCORA / Level 1** | Corrected signals, RCS, uncertainty and hourly thermodynamic atmosphere | Instrument-sensitive cases, real ERA5/Wyoming/IGRA2 comparisons and fallback behavior |
| **Atmospheric source selection** | ERA5 → Wyoming → local IGRA2 → USSA76, including explicit no-CDS mode and public queue heuristic | Field operation, queue-threshold suitability and scientific effects of source changes |
| **LEBEAR / Level 2** | Elastic KFS optical retrieval with molecular reference, uncertainty and validity diagnostics | Representative cross-era optical comparisons and instrument-limit evidence |
| **SCC interoperability** | Opt-in local staging/status/download tools; observed sounding only, with provider/hash verification | Authorized real-data SCC input/output comparison and completed ELPP/ELDA case |
| **Documentation** | Reorganized README and initial user/scientific guides | Extensive method-by-method technical/scientific confirmation and examples |

For the current processing behavior, read [MILGRAU documentation](../docs/README.md). For the original SCC development log and the superseded experimental GRIB/CDS planning, see the [archived development tracker](../docs/history/scc_integration_development_tracker.md).

### Integration and CI

- [x] Create temporary integration branch and preserve the production `main`.
- [x] Integrate current atmosphere selection and the SCC/LIBIDS work without the superseded experimental monthly GRIB planner.
- [x] Verify automated CI on the integration candidate after scientific integration changes (Linux/Windows, Python 3.12/3.14, Ruff, Explorer).
- [x] Validate the exact integrated commit in cross-platform CI (6/6 checks, 780 Linux tests).
- [x] Merge integrated code and documentation by fast-forward into `main`, preserving commit history.

### General documentation and operation

- [x] Reorganize the README around scientific use and processing workflow.
- [x] Create a documentation index and a first-run guide.
- [x] Publish a code-reviewed operational command/selection guide for the current main branch.
- [x] Publish a first-pass scientific configuration reference with current distributed values and cautions.
- [x] Verify editable package installation and six console-script `--help` commands in clean Linux/Windows development CI; retain the test contract.
- [x] Document all operator-relevant configuration choices with scientific meanings and valid settings.
- [x] Standardize scientific terms, symbols, units, times (UTC/local) and missing-value terminology.
- [x] Check local relative links across 32 main Markdown documentation files, with no missing targets.

### LIBIDS documentation and checks

- [x] Fully describe Licel input measurements, structure and acquisition fields.
- [x] Explain channel identification, detector modes and standardized channel mapping.
- [x] Document continuous-session construction, actual gap thresholds and date-boundary cases.
- [x] Explain dark-current association, time tolerance, rejected cases and propagation of source identity.
- [x] Describe all acquisition-quality tests, rejection criteria, and quarantined-input handling.
- [x] Explain dated instrument configuration and historical channel/calibration provenance.
- [x] Verify solar elevation, day/night classification and contiguous segment interpretation.
- [x] Document surface-weather data sources, available measurements and missing-data semantics.
- [x] Produce the full Level 0 NetCDF dictionary: coordinates, variables, units, flags and global attributes.
- [x] Document a reproducible **synthetic** Licel analog/PC sample and its expected physical conversion; provide offline fixture commands.
- [x] Provide a read-only historical Level 0 solar audit and a real-data evidence/sign-off template.

**A/B documentation and verification batch (11 November 2026):** Published
[operating commands](../docs/operating_milgrau.md),
[scientific configuration](../docs/configuration_reference.md),
[terminology/units](../docs/terminology_units.md),
[expanded LIBIDS](../docs/libids.md),
[Level 0 dictionary](../docs/level0_schema.md),
[independently checked solar geometry](../docs/solar_regimes.md) and the
[synthetic + historical verification workbook](../docs/level0_validation_workbook.md).
Automated tests include clean CI installation/CLI help, a NOAA approximation,
datetime microsecond/nanosecond equivalence and SCC-weather nearest-hour
selection. **A timestamp unit error affecting solar geometry was corrected
without changing the solar equations.** It may alter historical L0 solar
labels and downstream selected L2/SCC partitions; inspect affected products
without silently rewriting them.

### LIPANCORA documentation and checks

- [x] Explain scientific objectives and required input quality.
- [x] Document each applicable instrumental correction and where historical parameters come from.
- [x] Explain analog and photon-counting treatment and channel alignment.
- [x] Describe dead-time assumptions, bin shifts and the limits of saturation characterization.
- [x] Explain robust background estimation (range, MAD, outliers, count and uncertainty diagnostics).
- [x] Document propagation of corrected-signal/RCS uncertainty and unsupported cases.
- [x] Provide the range-corrected-signal derivation, definitions and unit conventions.
- [x] Document PBL/tropopause diagnostics and their failure/availability semantics.
- [x] Explain hourly molecular atmosphere materialization and altitude/time reference.
- [x] Document and interpret every Level 1 figure and diagnostic.
- [x] Produce the full Level 1 NetCDF dictionary with units, flags and relevant provenance.

**Block C documentation (11 November 2026):** The [expanded LIPANCORA
scientific guide](../docs/lipancora.md) now documents productive correction
order, per-channel native grid, dark-current statistics, analog/PC uncertainty,
numerical dead-time clipping versus characterized physical saturation, robust
background, RCS, PBL/tropopause, atmospheric provenance and interpretation of
figure outputs. The [Level 1 variable dictionary](../docs/level1_schema.md)
covers field dimensions, units, quality flags and optional source data. The
[Level 1 real-data validation workbook](../docs/level1_validation_workbook.md)
states the required input files, comparison method and acceptance worksheet.

The checked items are **code-reviewed documentation**, not empirical
certification of the SPU detector, dark-current correction sequence or
historical instrument performance. A real-data annotated session and instrument
edge-case comparisons remain **unchecked**. Do not present uncharacterized PC
saturation as measured detector behavior.

### Solar regression fixes

- [x] Identify pandas datetime-unit dependence in `milgrau.physics.solar`
  and correct Julian-day conversion by explicit nanosecond normalization.
- [x] Add independent NOAA-approximation checks, plus pandas-us/ns invariance
  and a regression test for nearest SCC surface-weather hour selection.

### Completed cleanup

- [x] Check all repository references and retire unused `milgrau/level0/solar.py`;
  keep `milgrau.physics.solar` and productive midpoint-based segment logic.
- [x] Archive superseded SCC phase-5/merge planning in `docs/history/`,
  preserve historical records, remove duplicate configuration guide and fix active links.
- [x] Apply explicitly approved CI/unused-solar/documentation cleanup with automated checks;
  no SCC remote records, raw data or provenance archives removed.

### Historical development evidence

The October SCC refactor chronology and superseded GRIB/CDS experiments have been retained **unchanged** in the [archived tracker](../docs/history/scc_integration_development_tracker.md). They are historical records, not the current user runbook or active atmospheric policy.

The [historical integration merge plan](../docs/history/scc_integration_merge_plan.md) records the former merge gates. Remaining **real-data scientific and SCC validation** gates stay active here even though the code is now on `main`.
