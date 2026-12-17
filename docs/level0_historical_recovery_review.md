# Historical L0 recovery review — candidate evidence, 17 December 2026

This review continues [L0-HIST-20261217](level0_validation_workbook.md#f-read-only-inventory-of-historical-acquisition-rejections). It compares the preserved 2015 raw bytes with current header QA and an independent standard Licel byte decoder. It does **not** accept historical recovery, change processing thresholds, publish a NetCDF, or establish absolute UTC time.

## Reproduce the private worksheet

From the original repository root with the development environment, using a new report directory:

~~~bash
python -m tests.validation_helpers.level0_case_review \
  --audit .state/validation/20261217-l0-audit-v3 \
  --session spu_20151218-0946Z_20151218-1222Z \
  --session spu_20151002-2037Z_20151002-2040Z \
  --output .state/validation/UNIQUE-CASE-REVIEW
~~~

The completed report is `.state/validation/20261217-l0-candidates-v1/` (outside Git). Its `source_manifest.json` checks every selected raw file, configuration and all 326 NetCDFs from the frozen audit against their earlier hashes before and after the review. `file_checks.json` holds per-file results, channel metadata, source SHA-256 and maximum absolute signal differences; `sessions.json` holds session counts, group identity and SCC time diagnostics. `provenance.json` records method hashes and the command. The helper refuses a reused report path or changed input bytes.

The reference reader separately decodes all active channel blocks, verifies the CRLF framing and exact payload byte count, reads channel `LaserUsed`, rate, `NShots`, bin width and analog conversion fields, then compares each array with MILGRAU. Tolerance: relative `1e-13`, absolute `1e-12` in parser output units. It checks metadata and raw SHA-256 against the inventory. The productive group parser was exercised in bounded batches anchored to the first compatible file; its accepted order, tensor rows, shots, times and manifest hashes were compared by filepath with the writer's alignment routine. `parsed_paths` in the worksheet means structurally decoded paths, **including dark files rejected by acquisition QA**. It does not grant QA eligibility.

| Candidate | Historical QA | Current QA | Independent byte and identity evidence | Decision still needed |
| --- | --- | --- | --- | --- |
| `spu_20151218-0946Z_20151218-1222Z` | 0/6,067 accepted | 5,956/6,064 measurements accepted; 108 measurements and 3/3 associated dark files rejected | 6,067/6,067 files matched the reference decoder, 5,956/5,956 selected measurement tensor identities matched; no parser group rejection or mismatch; maximum absolute array difference `2.84e-14`. All file payloads used CRLF blocks. | See duration, timezone, dark and SCC checks below. |
| `spu_20151002-2037Z_20151002-2040Z` | 0/2 accepted | 1/2 measurements accepted; the 53-shot file remains an outlier against 45 shots | 2/2 files matched, 1/1 selected tensor identities matched; maximum absolute array difference `8.88e-16`. | One accepted profile ends at 20:37:54 under the current UTC assumption; check whether the canonical session ID changes and whether a one-profile product is meaningful. No dark associated. |

The experiment's preserved `info_turbulence_experiment.txt` says **10 shots**, Q-switch delay 280 microseconds, all PMTs at 800 V and dark current collected only at the end. These are operator notes, not calibrated frequency or timestamp measurements. The preserved channel lines show `0000` in the HV field, so the 800 V note is not confirmed by that header field. Every candidate file's standard header declares `LaserUsed=2`; both global laser rates are 20 Hz for December and 10 Hz for October. This confirms the parser selected the header's active-laser rate. It does not independently measure pulse frequency.

For December, accepted 10-shot files imply 0.5 s, while positive one-second header intervals and 134 zero-second intervals are compatible with one-second timestamp quantization. The 112 accepted 11-shot files imply 0.55 s. The 107 files with two-second headers remain rejected as discrepant. One one-shot file remains a shot outlier. The three dark files declare 2,000 shots at 20 Hz (100 s inferred) but their headers span 200 or 201 s; no one-second rounding explains this. The dark files' `532.AN` and `532.PC` bins are 15 m while the corresponding measurement bins are 7.5 m. Other channels retain 7.5 m. Review their actual setting and physical suitability independently; do not bypass QA to include them. L1 otherwise lacks a valid associated dark-current profile for this candidate.

## Time and SCC blockers

Both sets of Licel headers carry a `Sao_Paul`/`Sao Paul` location label and naive date-time fields. The current inventory interprets those date-time values as UTC, which produces the session IDs above. A separate archive note states Brazilian daylight saving began on 18 October 2015 and ended on 22 February 2016. Thus a São Paulo local-time interpretation would shift the October candidate by three hours and the December candidate by two hours relative to the current IDs. The header location label and archive note alone cannot establish the instrument clock's actual time basis. Correlate an independent dated event or contemporary acquisition log before using solar regime, dark association, weather, SCC ID or session ID as scientific truth. Preserve both time hypotheses in the comparison worksheet; do not rewrite raw headers.

For the 5,956 December profiles now passing QA, current SCC time normalization leaves the original whole-second headers when nominal physical duration is 0.5 s. **134 accepted profiles still have zero header duration**, so the SCC exporter rejects the candidate's raw time axis. The group has no duplicate start timestamps or header overlaps under the current interpretation. No SCC derivative should be staged until a scientifically justified positive time policy and provenance are defined. The October candidate has one QA-accepted profile; its full historical session end comes from the rejected file, so identity must be recomputed on the accepted subset.

## Separate-output recovery plan

1. Freeze this report, original archive notes and source/product hashes. Confirm historical parser revision, QA settings, active-laser configuration and absolute clock basis from independent records. Recheck candidate source hashes immediately before any comparison run.
2. Review each rejected file's cause and the December dark records separately. Record a signed scientific decision on whether 0/1-second acquisition intervals represent the same physical short-shot regime. Keep two-second measurement and 100/101-second dark discrepancies rejected unless independent instrument evidence explains them. Do not widen a global tolerance based on this case.
3. Recompute the canonical session bounds and station profile from **only** accepted paths under the selected time hypothesis. Check whether 30-minute gaps, solar regime and monthly/SCC partitions change. Compare the new path list with the frozen audit and historical log; retain every excluded path and reason.
4. Evaluate P02 reuse against byte changes with unchanged size/mtime, then test O02 publication failures and O04/O05 partial/corrupt cases on isolated fixtures. Recovery outputs must go to a new private root; keep previous NetCDFs and source products immutable. Separate candidate L0 from L1/L2 and SCC comparisons.
5. For each candidate output, compare file identity/order, exact times, shots, channel grids, raw tensor, dark availability, masks, solar labels, weather, provenance and hashes with the frozen baseline. Record numerical tolerances and skipped comparisons. Do not promote to operational output until independent scientific review signs the observational cases.

The available result supports a **candidate shortlist and specific rejection barriers**. Scientific acceptance, physical calibration, the timestamp basis and any optical effect remain open in the tracker.
