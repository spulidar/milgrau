# MILGRAU — Scientific and operational work tracker

This tracker prioritizes **scientific validity, user operation and complete documentation** of MILGRAU. Items are checked when the stated task has actually been reviewed and completed; a passing automated test or a finished prose page is not proof of independent scientific validation.

**Current branch:** `main`. The SCC/atmosphere integration was fast-forward merged on 11 November 2026 at commit `1bfec134e8a0246d733dbe0ec31bd120383f2559`. Future documentation improvements and real-data scientific validation continue on `main`.

## Current processing state

| Area | Current operational state | Still to validate |
| --- | --- | --- |
| **LIBIDS / Level 0** | Continuous Licel sessions, historical instrument context, acquisition QA and reconstructible header cache | Equivalence and performance on representative real historical acquisitions |
| **LIPANCORA / Level 1** | Corrected signals, RCS, uncertainty and hourly thermodynamic atmosphere | Instrument-sensitive cases, real ERA5/Wyoming/IGRA2 comparisons and fallback behavior |
| **Atmospheric source selection** | ERA5 → Wyoming → local IGRA2 → USSA76, including explicit no-CDS mode and public queue heuristic | Field operation, queue-threshold suitability and scientific effects of source changes |
| **LEBEAR / Level 2** | Elastic KFS optical retrieval with molecular reference, uncertainty and validity diagnostics | Representative cross-era optical comparisons and instrument-limit evidence |
| **SCC interoperability** | Opt-in local staging/status/download tools; observed sounding only, with provider/hash verification | Authorized real-data SCC input/output comparison and completed ELPP/ELDA case |
| **Documentation** | Reorganized README and initial user/scientific guides | Extensive method-by-method technical/scientific confirmation and examples |

For the current processing behavior, read [MILGRAU documentation](../docs/README.md). For the original SCC development log and the superseded experimental GRIB/CDS planning, see the [archived development tracker](../docs/history/scc_integration_development_tracker.md).

## Integration completed; outstanding scientific validation gates

- [x] Create temporary integration branch and preserve the production `main`.
- [x] Integrate current atmosphere selection and the SCC/LIBIDS work without the superseded experimental monthly GRIB planner.
- [x] Verify automated CI on the integration candidate after scientific integration changes (Linux/Windows, Python 3.12/3.14, Ruff, Explorer).
- [x] Validate the exact integrated commit in cross-platform CI (6/6 checks, 780 Linux tests).
- [ ] Run representative **real-data** Level 0/1/2 scientific comparisons under identical source settings.
- [ ] Validate the source-specific atmosphere and timestamp/vertical-coverage provenance in real observations.
- [ ] Verify SCC packages, local checksums and non-destructive scientific source retention.
- [ ] Obtain separately authorized remote SCC validation on a suitable ID with completed ELPP/ELDA and downloaded outputs.
- [ ] Confirm no credentials, private datasets, generated NetCDF files, caches, logs or operational journals were committed.
- [x] Merge integrated code and documentation by fast-forward into `main`, preserving commit history.
- [ ] Perform final real-data scientific and remote SCC acceptance before claiming validated production use.

No remotely destructive SCC action or new CDS download is implied by any unchecked gate. An SCC upload acknowledgement alone does not complete the ELPP/ELDA validation.

---

# Extensive scientific documentation checklist

**Goal:** create a complete, independently reviewed user and scientific reference for MILGRAU, from the Licel acquisition to interpretation of aerosol optical products. Documentation must reflect the **implemented** methods and their limits; it must not imply a parameter, observational evidence or scientific comparison that has not been established.

**Documentation format:** each guide should progressively cover scientific objective, input and conditions, physical foundations, operator commands, outputs/units, important settings, QA diagnostics, assumptions/limits, a reproducible real observation and literature. The initial guide pages are now present, but the deeper evidence and example review below remain future work.

## A. General documentation and operation

- [x] Reorganize the README around scientific use and processing workflow.
- [x] Create a documentation index and a first-run guide.
- [x] Publish a code-reviewed operational command/selection guide for the current main branch.
- [x] Publish a first-pass scientific configuration reference with current distributed values and cautions.
- [x] Verify editable package installation and six console-script `--help` commands in clean Linux/Windows development CI; retain the test contract.
- [ ] Verify installation and first-run instructions on a clean environment and representative workstation.
- [x] Document all operator-relevant configuration choices with scientific meanings and valid settings.
- [ ] Review complete-session, single-session, local-date and file-selection examples against real data.
- [ ] Document incremental reuse, forced reprocessing and figure-only operation with before/after evidence.
- [ ] Verify output folder layout and NetCDF file naming across instrument periods and SCC modes.
- [x] Standardize scientific terms, symbols, units, times (UTC/local) and missing-value terminology.
- [x] Check local relative links across 32 main Markdown documentation files, with no missing targets.
- [ ] Review accessibility, cross-links and examples across all main guides.

## B. LIBIDS — Level 0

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
- [ ] Provide a reproducible, scientifically annotated real Level 0 processing example.
- [ ] Compare Level 0 output and runtime performance against a validated historical baseline.
- [ ] **Investigar rejeições indevidas de aquisições históricas de turbulência no QA do LIBIDS (L0) e validar uma recuperação segura.** No reprocessamento do acervo, sessões de turbulência tiveram todas as medições rejeitadas por `invalid_or_inconsistent_duration` (por vezes junto de `shot_count_outlier`), apesar de incluírem aquisições curtas plausíveis, como 10 disparos a 20 Hz com duração física de 0,5 s e cabeçalho Licel de 1 s; o log também revelou aquisições com duração de cabeçalho zero e inconsistências maiores (ex.: 601 disparos a 20 Hz, ~30,05 s físicos versus ~60 s no cabeçalho). A alteração para comparar durações decimais por arquivo, sem exigir arredondamento inteiro, já foi implementada, mas **não equivale a validação científica dos dados históricos**. Verificar nos arquivos originais a semântica/resolução dos timestamps Licel, configurações históricas e frequência efetiva do laser; avaliar tolerâncias de duração e disparos apropriadas por regime de aquisição, grupos heterogêneos, valores zero e discrepâncias sistemáticas sem mascarar arquivos realmente inválidos; conferir efeitos na normalização temporal SCC e na proveniência; testar com casos reais aceitos/rejeitados de diferentes anos; e definir reprocessamento incremental das sessões totalmente ou parcialmente rejeitadas **preservando os NetCDFs existentes e a evidência anterior**. Registrar resultados, critérios de aceitação e regressões antes de encerrar a tarefa.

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

**Unfinished acceptance evidence:** a clean user-workstation installation,
real-data session/file/date selection examples, side-by-side incremental/reprocess
cases, cross-era directory/SCC product validation, manual accessibility review,
a real Level 0 example and independently approved historical equivalence/runtime
measurements. These tasks remain unchecked; synthetic CI is not proof of
historical scientific equivalence.

## C. LIPANCORA — Level 1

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
- [ ] Provide a reproducible, scientifically annotated real Level 1 example.
- [ ] Assess instrumental edge cases and scientific differences across historical station profiles.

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

## D. Molecular atmosphere and meteorological sources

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

## E. LEBEAR — Level 2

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

## F. SCC — scientific interoperability

- [ ] Explain the SCC purpose and differences between its processing and MILGRAU scientific products.
- [ ] Document SCC inputs produced from long continuous sessions and day/night partitions.
- [ ] Explain lidar-ratio and observed-sounding ancillary inputs with actual scientific source identity.
- [ ] Validate Wyoming/IGRA2 sounding selection, station/time/provenance and retained hash evidence.
- [ ] Demonstrate safe local SCC input validation and dry-run.
- [ ] Document intentional uploads, remote status and finished-result download with one approved ID.
- [ ] Explain ELPP/ELDA outputs and success/incomplete/failure states using actual remote examples.
- [ ] Document historical data retention and no-silent-replacement rules for operators.
- [ ] Prepare a real MILGRAU-versus-SCC scientific comparison, with matched input/method assumptions.

## G. Results, visualization and reproducibility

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

## Required structure and completion criteria

A section should be marked complete only after it provides, where appropriate:

- Scientific objective and physical basis.
- Necessary observations, instrument context and configuration.
- Operator commands that were tested.
- Outputs, units and interpretation.
- QA criteria, assumptions and limitations.
- At least one representative real observation and reproducible result.
- Supporting scientific references and review date.

**Status:** first-pass guides and revised README written; extensive validation, detailed variable dictionaries and real-data worked examples remain pending.

---

## Numerical-science regression discovered during documentation

- [x] Identify pandas datetime-unit dependence in `milgrau.physics.solar`
  and correct Julian-day conversion by explicit nanosecond normalization.
- [x] Add independent NOAA-approximation checks, plus pandas-us/ns invariance
  and a regression test for nearest SCC surface-weather hour selection.
- [ ] Audit historical L0/L1/L2 and SCC-derived partitions to identify
  whether previous microsecond-backed processing affected published results;
  preserve source and product hashes before any reprocessing.
- [ ] Validate solar thresholds with actual SPU observation midpoints and an
  independent ephemeris on a representative transition night.

## Cleanup and deprecation review (non-destructive)

The [cleanup review register](../docs/cleanup_review.md) is maintained alongside
documentation. Do **not** delete code merely because a module is unused by
the current CLI: it may be a supported scientific API or retained method.

- [x] Check all repository references and retire unused `milgrau/level0/solar.py`;
  keep `milgrau.physics.solar` and productive midpoint-based segment logic.
- [ ] Determine whether preliminary `level2.cloud_screening` should remain
  an explicitly disabled research API, be integrated or be retired.
- [x] Archive superseded SCC phase-5/merge planning in `docs/history/`,
  preserve historical records, remove duplicate configuration guide and fix active links.
- [ ] Review `Processing_level` attribute wording for canonical L0 versus SCC
  interoperability while preserving product-reader compatibility.
- [ ] Check any classification ambiguity caused by raw paths containing
  the string `dark` before changing the observed data-selection behavior.
- [x] Apply explicitly approved CI/unused-solar/documentation cleanup with automated checks;
  no SCC remote records, raw data or provenance archives removed.

## Historical development evidence

The October SCC refactor chronology and superseded GRIB/CDS experiments have been retained **unchanged** in the [archived tracker](../docs/history/scc_integration_development_tracker.md). They are historical records, not the current user runbook or active atmospheric policy.

The [historical integration merge plan](../docs/history/scc_integration_merge_plan.md) records the former merge gates. Remaining **real-data scientific and SCC validation** gates stay active here even though the code is now on `main`.


## Auditoria técnica e científica de 17/11/2026

Comparação do pacote MILGRAU 2026.10 com a `main` em 17/12/2026 ([bad0365](https://github.com/spulidar/milgrau/commit/bad0365bc4f41da7e52cfa1a8b2b1f6434e01a04)). Os 42 IDs e as severidades seguem a auditoria original. As tarefas anteriores continuam válidas, inclusive a investigação das aquisições históricas de turbulência.

**Implementado** indica que a medida principal está no código ou que a proteção existente ganhou teste de regressão. **Parcial** indica que parte da proposta foi atendida. **Pendente** indica que a avaliação ou mudança proposta continua em aberto. O traço na coluna de commits indica que esta revisão não identificou uma implementação específica.

Os commits documentam o trabalho realizado. Para o aceite científico, registrar as sessões, os hashes dos insumos, as versões dos métodos, os critérios e as diferenças observadas. Preservar os produtos anteriores. A [CI da revisão consultada](https://github.com/spulidar/milgrau/actions/runs/50062598606) passou. A validação com observações reais e a autorização de operações remotas SCC continuam separadas.

### Integridade, operação e segurança

| ID e achado | Severidade | Situação | O que já existe | Commits | Próxima ação ou verificação |
| --- | --- | --- | --- | --- | --- |
| **O01** · Identidade sinal–tempo no L0 | Crítica | Implementado | O parser mantém a identidade dos perfis aceitos. Testes cobrem nomes invertidos, arquivo truncado, nomes repetidos, dark e SCC. | [fd6208e](https://github.com/spulidar/milgrau/commit/fd6208e69378a080f0bf97d376805c87b31b6b82) | Identificar sessões históricas expostas, comparar horários, disparos e sinais com os brutos e preservar as versões anteriores. |
| **O02** · Publicação NetCDF | Alta | Parcial | L0, L1 e L2 gravam em temporário antes da troca. L2 também valida o contrato antes da publicação. | [fd6208e](https://github.com/spulidar/milgrau/commit/fd6208e69378a080f0bf97d376805c87b31b6b82), [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1), [89e451d](https://github.com/spulidar/milgrau/commit/89e451d385b67a251fea411aca3743d0f88bd127) | Uniformizar reabertura e validação final em L0/L1. Simular interrupção, falha de fechamento e renomeação e leitura concorrente no volume operacional. Conferir o hash anterior. |
| **O03** · Substituição SCC | Alta | Implementado | A substituição exige backup verificado por padrão. A dispensa exige um ID explícito e confirmação. O lote proíbe a dispensa. | [fbc37fa](https://github.com/spulidar/milgrau/commit/fbc37fa5a5ff80077b3d78b2c830bdb4b1ca8a43) | Conferir plano por ID, cópia e diário em ensaio simulado. Manter a validação remota sob autorização separada. |
| **O04** · Produtos parciais e alertas | Média | Parcial | O resumo e a CLI identificam produtos parciais, inclusive no reuso. A função de verificação aceita retry_partial. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Ligar a política de nova tentativa ao fluxo operacional por causa recuperável. Testar uma onda com falha e promover o candidato apenas após validação. |
| **O05** · Entrada corrompida e quarentena | Média | Parcial | Lote inteiramente ilegível gera falha e manifesto. A quarentena registra a intenção antes de mover e tenta desfazer falhas. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Verificar recuperação após interrupção entre movimentação e confirmação, com hash e inventário de rejeições por etapa. |
| **O06** · Modos atmosféricos | Alta | Implementado | A troca de modo protege o L1 anterior e arquiva a revisão com identificação por hash. | [763a08d](https://github.com/spulidar/milgrau/commit/763a08dfc702d828b6f2f2af86c309eb286e0186) | Executar padrão → radiossonda → padrão com insumos congelados. Conferir as revisões, fontes horárias e o hash do L1 em cada L2. |
| **O07** · Credenciais e transporte SCC | Baixa | Implementado | O cliente mantém TLS e restrição de origem. Testes usam credenciais fictícias para detectar exposição. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Repetir os testes ao mudar a origem HTTPS ou o transporte e revisar os registros gerados. |
| **O08** · Exposição por receita e diagnóstico | Alta | Parcial | O código rejeita padrões sensíveis no YAML e oculta segredos em erros e eventos do diário SCC. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab) | Definir os campos publicáveis, preservar a receita integral em local protegido e procurar marcadores fictícios em NetCDF, stdout, stderr e SQLite. |
| **O09** · Explorer e caminhos | Média | Parcial | Testes cobrem links simbólicos, saída do diretório, caminhos absolutos, troca do arquivo e POST. | [5c5b1b0](https://github.com/spulidar/milgrau/commit/5c5b1b0d8ccd3c3a695635d32a229b791c0e02e2) | Validar autenticação no proxy de instalações compartilhadas, metadados expostos e limites de leituras simultâneas. |
| **O10** · Retomada SCC e bloqueio | Média | Parcial | O diário associa eventos ao run_id. Testes bloqueiam retomadas ambíguas em deleting, remote_deleted e uploading. | [8092d2e](https://github.com/spulidar/milgrau/commit/8092d2e168aa87bf78eab1dbee653e54b2de385a), [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29) | Exercitar interrupção real e dois hosts. Confirmar reconciliação com a cópia anterior sem repetir DELETE ou POST. |

### Ciência e qualidade dos produtos

| ID e achado | Severidade | Situação | O que já existe | Commits | Próxima ação ou verificação |
| --- | --- | --- | --- | --- | --- |
| **C01** · Fundo de fótons | Alta | Pendente | O fundo continua baseado em mediana e MAD, que podem zerar em baixa contagem. | — | Comparar taxas por exposição com o estimador atual em séries Poisson com dark e contaminação. Medir viés, cobertura e efeito na referência molecular. |
| **C02** · Lidar ratio molecular | Alta | Pendente | O KFS nominal e o Monte Carlo usam a constante 8π/3 sr. | — | Derivar a razão do modelo molecular aprovado por banda. Comparar ambos os braços em 355 e 532 nm com simulação independente. |
| **C03** · Filtro, Cabannes e asas Raman | Alta | Pendente | A resposta espectral do receptor ainda precisa de caracterização instrumental. | — | Obter curvas por canal, polarização e temperatura. Comparar limites de banda estreita e larga para separar extinção total e retroespalhamento detectado. |
| **C04** · Overlap geométrico | Média | Pendente | O modelo geométrico é diagnóstico. O limite de 600 m não certifica overlap total. | — | Documentar o domínio incerto e medir overlap e incerteza por canal e configuração antes de alterar máscaras ou inversão. |
| **C05** · Ângulo e unidades de distância | Alta | Pendente | O L0 registra o ângulo. O L1 interpreta os centros de distância como altura sobre a estação. | — | Bloquear ou qualificar observações inclinadas até separar distância e altura. Testar geometria vertical e a 30°, RCS e transmissão. |
| **C06** · Heurística metro/quilômetro | Média | Pendente | LEBEAR e KFS ainda inferem quilômetros quando o máximo da grade é de até 100. | — | Usar unidades declaradas e adaptação explícita para legados. Testar grade curta em metros, quilômetros, unidade ausente e perfil de 30 km. |
| **C07** · Dark e tempo morto | Alta | Pendente | A subtração do dark precede a correção não linear de tempo morto. | — | Caracterizar o detector em bancada. Comparar as duas ordens de correção, saturação e derivada da incerteza em várias taxas. |
| **C08** · Colagem analógico–PC | Média | Pendente | A colagem usa mínimos quadrados ordinários e inversão da reta. | — | Comparar com ajuste que trate erros nos dois eixos. Medir ganho, intercepto e descontinuidade em pares sintéticos e observados com a mesma máscara. |
| **C09** · Aerossol negativo | Média | Pendente | O produto operacional pode truncar valores negativos em zero. | — | Preservar a política explícita e comparar um diagnóstico com sinal em ar limpo e aerossol fraco. Quantificar viés, integral e cobertura de dia e à noite. |
| **C10** · Orçamento de incerteza | Alta | Pendente | O Monte Carlo mantém fixo o perfil molecular. | — | Declarar fontes de incerteza e testar perturbações correlacionadas de temperatura e pressão. Medir cobertura por fonte e segmento. |
| **C11** · Emenda atmosférica e ar seco | Média | Parcial | A proveniência identifica arquivos atmosféricos por hora. A continuidade na emenda com USSA76 continua em aberto. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab) | Registrar qualidade por altura. Medir saltos de temperatura, pressão e densidade em perfis cortados e avaliar umidade separadamente. |
| **C12** · Extinção e condição de contorno | Alta | Pendente | A extinção depende do retroespalhamento e da razão lidar assumida. | — | Explicitar essa dependência nos produtos. Variar razão lidar, contaminação da referência e interrupções do caminho em ambos os braços. Comparar com Raman quando disponível. |
| **C13** · Ajuste e validação externa | Alta | Parcial | O comparador detecta mudanças numéricas, flags e NaN. O teste do manifesto local é pulado quando falta a referência. | [1db95eb](https://github.com/spulidar/milgrau/commit/1db95ebf81d00368c21916ba1c6f381c21d149eb) | Congelar sessões reais de ar limpo e de camada de aerossol. Comparar com referência independente alinhando tempo, altura, resolução, atmosfera e razão lidar. Registrar resíduos e aceite. |

### Proveniência e contratos de dados

| ID e achado | Severidade | Situação | O que já existe | Commits | Próxima ação ou verificação |
| --- | --- | --- | --- | --- | --- |
| **P01** · Cadeia de hashes | Alta | Implementado | O L0 registra manifesto ordenado de medições e dark. L1 e L2 registram o hash da entrada anterior. Há hashes atmosféricos por hora. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab), [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1), [89e451d](https://github.com/spulidar/milgrau/commit/89e451d385b67a251fea411aca3743d0f88bd127) | Conferir a cadeia em sessões reais, incluindo calibrações e fontes sem arquivo local. Testar a invalidação incremental separadamente em P02. |
| **P02** · Reuso e invalidação | Alta | Parcial | Código e configuração têm identidade por etapa. O reuso do L0 ainda usa nome, tamanho e mtime dos brutos. | [89e451d](https://github.com/spulidar/milgrau/commit/89e451d385b67a251fea411aca3743d0f88bd127), [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1), [fd6208e](https://github.com/spulidar/milgrau/commit/fd6208e69378a080f0bf97d376805c87b31b6b82) | Testar alteração de bytes sem mudar tamanho ou mtime e detectar a mudança por conteúdo. Medir custo e confirmar que alterações visuais preservam o reuso. |
| **P03** · NetCDF e CF | Média | Parcial | As flags diagnósticas do L1 usam valores numéricos compatíveis com o tipo da variável. | [0ee0343](https://github.com/spulidar/milgrau/commit/0ee034333f2b0568218ce0d46cf51dc8a7fa01da) | Definir versão CF, revisar coordenadas, unidades e vínculos de incerteza. Executar verificador CF e leitores xarray e netCDF4, preservando o contrato SCC. |
| **P04** · Catálogo e documentos repetidos | Média | Parcial | O carregamento captura o YAML e protege a proveniência contra edições durante a sessão. | [5cab8e6](https://github.com/spulidar/milgrau/commit/5cab8e6d17fe35d086fde8e118805c2657091cab) | Avaliar recorte por produto com catálogo integral recuperável por hash. Verificar leitura offline e compatibilidade antes de reduzir a cópia embutida. |
| **P05** · Versões e migração | Alta | Parcial | Há versões de esquema e método, tratamento de legados e rejeição de versões desconhecidas. | [0ee0343](https://github.com/spulidar/milgrau/commit/0ee034333f2b0568218ce0d46cf51dc8a7fa01da) | Completar matriz de leitura L0/L1/L2 e SCC. Testar migração em novos caminhos sem modificar originais. |
| **P06** · Ambiente e CI | Média | Parcial | A proveniência registra o ambiente. A CI instala o extra SCC, executa pip check e testa a instalação do wheel. | [0ee0343](https://github.com/spulidar/milgrau/commit/0ee034333f2b0568218ce0d46cf51dc8a7fa01da) | Fixar dependências científicas com hashes, manter testes com versões mínimas e atuais e comparar a referência em dois sistemas. |

### Arquitetura e configuração

| ID e achado | Severidade | Situação | O que já existe | Commits | Próxima ação ou verificação |
| --- | --- | --- | --- | --- | --- |
| **A01** · Funções extensas e parâmetros | Média | Parcial | Funções selecionadas do L2 foram divididas e têm teste de limite de 150 linhas. | [d6bb8f2](https://github.com/spulidar/milgrau/commit/d6bb8f2738f152bb7d5fc27b26f7597f649db4d4) | Recontar funções extensas e parâmetros no pacote, reduzir o repasse de contexto do Monte Carlo e comparar variáveis, metadados e APIs públicas. |
| **A02** · Dependências e SCC | Média | Implementado | A refatoração eliminou os pares de importação cíclica detectados e adicionou teste estático. | [8092d2e](https://github.com/spulidar/milgrau/commit/8092d2e168aa87bf78eab1dbee653e54b2de385a) | Manter o teste e verificar importações com e sem o extra SCC e equivalência dos pacotes exportados. |
| **A03** · Camadas invertidas | Média | Implementado | O Explorer deixou de depender da CLI e os contratos de E/S foram separados da implementação do L2. Há teste de dependências. | [763a08d](https://github.com/spulidar/milgrau/commit/763a08dfc702d828b6f2f2af86c309eb286e0186) | Comparar JSON, CLI e HTML com a mesma entrada e preservar a compatibilidade dos nomes públicos. |
| **A04** · Exceções e sentinelas | Alta | Parcial | Erros internos na tropopausa e dimensões inválidas da flag PC ficam visíveis. A ausência de canal mantém a proteção conservadora. | [88e7aa4](https://github.com/spulidar/milgrau/commit/88e7aa468200c6edd7af411976cf0ccf51eeefaa) | Revisar as demais capturas amplas, nomear sentinelas e distinguir dado ausente, inválido e erro interno com estado de validade. |
| **A05** · Configuração | Média | Implementado | Validadores compartilhados e receita efetiva por etapa têm testes de resolução e rigor. | [d6bb8f2](https://github.com/spulidar/milgrau/commit/d6bb8f2738f152bb7d5fc27b26f7597f649db4d4) | Manter o mapa de opções e consumidores e verificar diferenças entre padrões da API e da configuração a cada mudança. |
| **A06** · Código de validação empacotado | Baixa | Implementado | Os auxiliares de validação de fundo, inversão bilateral e Rayleigh ponderado passaram para tests/validation_helpers. | [763a08d](https://github.com/spulidar/milgrau/commit/763a08dfc702d828b6f2f2af86c309eb286e0186) | Documentar como reproduzir os experimentos e verificar eventuais consumidores externos dos caminhos antigos. |

### CLIs e registros de execução

| ID e achado | Severidade | Situação | O que já existe | Commits | Próxima ação ou verificação |
| --- | --- | --- | --- | --- | --- |
| **L01** · Contrato das CLIs e SCC | Média | Parcial | A CLI SCC e o diário permitem correlacionar operações por run_id. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29), [8092d2e](https://github.com/spulidar/milgrau/commit/8092d2e168aa87bf78eab1dbee653e54b2de385a) | Uniformizar resumos e códigos de saída sem quebrar scripts. Testar sucesso, parcial, erro recuperável, configuração inválida e falha fatal. |
| **L02** · Etapas e formatação | Média | Implementado | Logs JSONL com rotação, run_id e rastreamento de exceções multilinha têm teste de regressão. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29) | Consolidar nomes de etapas e mensagens na origem. Verificar duas execuções simultâneas e a recuperação dos alertas por ID. |

### Desempenho e escala

| ID e achado | Severidade | Situação | O que já existe | Commits | Próxima ação ou verificação |
| --- | --- | --- | --- | --- | --- |
| **D01** · Numba, execução fria e escala | Média | Pendente | Os dois kernels Numba do KFS continuam sem cache explícito. | — | Medir cache=True em execução fria e quente do LEBEAR. Registrar ambiente e threads e comparar arrays e máscaras antes de adotar. |
| **D02** · Gargalo de recuperação | Alta | Pendente | O Monte Carlo dominou o tempo da sessão sintética auditada. | — | Medir novamente o catálogo e os candidatos. Pré-calcular apenas índices, janelas e pesos invariantes, reavaliando elegibilidade a cada realização. Comparar com a mesma semente. |
| **D03** · E/S, memória e reprocessamento histórico | Média | Parcial | O L1 processa correções em fluxo. | [c4fd0d4](https://github.com/spulidar/milgrau/commit/c4fd0d4a2600852d14095747b431ed3a003d42f1) | Medir bytes, perfis, bins, horas em cache, tempo por etapa e pico de memória por era instrumental. Estimar a vazão antes de reprocessar o acervo. |

### Testes e documentação

| ID e achado | Severidade | Situação | O que já existe | Commits | Próxima ação ou verificação |
| --- | --- | --- | --- | --- | --- |
| **T01** · Cobertura e tempo de testes | Média | Parcial | Há teste integrado L0→L1 com arquivo corrompido e falha injetada, além do comparador NetCDF. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29), [1db95eb](https://github.com/spulidar/milgrau/commit/1db95ebf81d00368c21916ba1c6f381c21d149eb) | Estender o cenário até o L2, testar interrupção de processo e separar testes lentos mantendo a suíte completa na CI. |
| **T02** · Docs e help | Baixa | Parcial | Testes confrontam a ajuda dos subcomandos SCC e a documentação do L0 com os campos de proveniência. | [a5facf1](https://github.com/spulidar/milgrau/commit/a5facf1a054fd230f1d1a8016b0b0fc2d4bafe29) | Gerar produtos de teste dos três níveis e conferir metadados, exemplos, opções padrão e códigos de saída contra a documentação. |
