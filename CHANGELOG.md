# Changelog

All notable changes to this project are documented in this file.

## Unreleased

- Upgrade the locked msgpack (1.2.4) and opentelemetry-api (1.45.2) past
  CVE-2026-114613 and CVE-2026-126360, and regenerate the bundled exact
  dependency manifests. Declared dependency ranges are unchanged, and there is
  no new Hub release.

## 0.7.2 - 2026-11-29

- Train Predict's legacy adapter on the `train` split. `get_dataset()`
  previously returned the rows selected by `split` or `data_path`, so Prime
  trainers trained on the eval set by default. Callers that chose training
  rows that way should now pass `train_data_path` or set
  `COMMONGROUND_TRAIN_DATA_PATH`, as in Elicit. Eval rows, prompts, answers,
  and scoring are unchanged.
- Align all four distributions and exact family pins at 0.7.2. Elicit, the
  shared packages, corpora, prompts, raw-JSON scoring, and third-party
  dependency versions are unchanged from 0.7.1; no new model evaluation is
  claimed.
- Withdraw Hub versions 0.3.0–0.5.0, 0.6.1, 0.7.0, and 0.7.1 by the owner's
  decision, keeping 0.6.0 for the cited study and 0.7.2. Deleting those
  versions also deleted their public evaluation records, so the 36 records
  cited in the 0.3.0–0.5.0 reports no longer resolve.

## 0.7.1 - 2026-10-25

- Supersede 0.7.0 after its Prime Hub source archives omitted root-level
  `LICENSE` and `NOTICE` files referenced by the build metadata. The published
  0.7.0 wheels contain their complete legal files and remain available.
- Declare the environments' complete legal files under `LICENSES/`, which
  Prime includes in source archives. Keep the root copies in the repository.
- Verify that every declared legal file survives Hub source collection and
  that the resulting pulled-source layout builds a valid wheel.
- Align all four distributions and exact family pins at 0.7.1. Task code,
  corpora, prompts, scoring, and third-party dependency versions are unchanged
  from 0.7.0; no new model evaluation is claimed.

## 0.7.0 - 2026-10-24

- Align all four distributions at 0.7.0. Corpora, prompts, and answer keys
  are unchanged from 0.6, raw JSON replies score as before, and the 0.6.0
  study remains 0.6.0 evidence rather than being relabeled.
- Detect human-snapshot identifiers that end a sentence or touch CJK and
  other non-Latin text, and keep the identifier scan linear on long runs.
- Flag `http(s)://` and `www.` URLs, @-handles, and international phone
  numbers written with a leading `+` in human snapshots.
- Require explicit human-intake destinations, refuse any destination inside
  a checkout of this repository, ignore `eval_real*` outputs, and make
  release checks reject shipped non-Python files that are not allowlisted.
- Correct the Predict `ce-demo` NOTICE: pin the Context Engine exporter
  revision that reproduces the import byte for byte and the two later edits,
  and state which fields the exporter derived rather than copied.
- Drop exported comment `stats` and blank PCA cluster centers in Predict task
  snapshots; both come from the unmasked matrix and reveal masked votes.
- Split JSONL rows only at line ends in human intake, both environment
  loaders, and the analysis scripts, so strings containing U+2028, U+2029,
  or U+0085 (left raw by `JSON.stringify` and pydantic) load.
- Run Predict's human-data checks on any row whose source is
  `context-engine-session` (ignoring case, surrounding spaces, and `_` versus
  `-`) or that carries a human governance field (`consent_scope`,
  `redistribution_rights_approved`, `schema_version`, `exporter_version`,
  `source_commit`, or `privacy_review`), not only on rows marked
  `synthetic: false`, and reject repeated JSON keys in the Predict and
  Elicit loaders.
- Reject human-intake rows with duplicate JSON keys or integers too long to
  parse, instead of keeping the last value or crashing.
- Raise the human-intake row limit to 16 MiB so the largest vote matrix the
  validator accepts is not rejected as too long first.
- Make the packaged schema agree with the validator on exporter versions,
  ASCII digits, and trailing newlines, revise the schema id to
  `urn:commonground:schema:scenario:6`, and document that the validator is
  authoritative.
- Document that the `ce-demo` split needs `masked_vote_count` and that a
  human snapshot's `source_commit` names the Context Engine exporter commit.
- Resolve the release check's `--output-dir`, so a relative path no longer
  breaks the fresh-install step.
- Refuse a directory, pipe, or other special file as a human-intake
  destination, remove intake's temporary files whenever a backup copy or
  write fails, and roll back a half-finished publish even when interrupted.
- Write intake's backup of a previous output through the open file it was
  created with, instead of reopening it by name, so another user who can
  rename files in the output directory cannot redirect the copy. Backups no
  longer copy the old file's permissions, so after a failed publish the
  previous output and manifest come back owner-only, like new ones.
- Accept a Predict or Elicit JSON reply wrapped in one fence that opens with
  three backticks, optionally tagged `json`. Prompts still ask for bare JSON,
  raw replies score exactly as before, and prose, a second fence, or other
  fence styles still fail.
- Upgrade the locked aiohttp, anyio, certifi, filelock, fsspec, mcp,
  multidict, opentelemetry-api, pyjwt, and urllib3 versions past the
  security advisories published since 0.6.1 (yarl moves with aiohttp), and
  regenerate the bundled exact dependency manifests. Declared dependency
  ranges are unchanged.

## 0.6.1 - 2026-09-04

- Correct the Hub-facing Predict and Elicit READMEs so they no longer describe
  the published 0.6 release as an unpublished candidate or claim that 0.5.0 is
  current.
- Align all four distributions at 0.6.1 while leaving task implementations,
  corpora, prompts, and scorers behavior-identical to 0.6.0.
- Attribute the existing exact-artifact study and public evaluation records to
  immutable 0.6.0 artifacts rather than relabeling them as 0.6.1 evidence.
- Add a release regression that rejects stale candidate-status language in the
  READMEs packaged for Prime Hub.

## 0.6.0 - 2026-09-04

- Align all four distributions at version 0.6.0; publish the exact artifacts
  after the clean local artifact gate, the complete exact-artifact model
  study, and the release checklist passed.
- Keep Predict's exact masked-cell response contract and proper
  `1 - normalized Brier` reward; reject malformed/non-finite probabilities and
  retain accuracy, Brier, and named-reference Brier skill as diagnostics.
- Remove the obsolete 128-object parser ceiling so every size-legal exact
  masked-cell response remains answerable, including 127 or more cells.
- Add deterministic full, matrix-only, text-only, and shuffled-text Predict
  prompt views, plus a compact probability-native baseline suite.
- Replace inferred contradiction relationships with explicit authored opposing
  passages that survive deterministic document-ID remapping.
- Make the Find contract evidence-first: remove its five-slot decision object
  and hidden alias tables, score diagnosis only for valid yes/no form, and
  accept a contradiction's authored passage pair in either direction.
- Keep authored policy sentences intact instead of blending generated clauses
  into scored anchors. Remove actor-support filler, balance neutral context
  separately, and use every procedural predicate at most once per scenario.
- Generate faction descriptions from general issue-independent value vectors;
  render their numeric inputs with round-trip precision, and compose stances
  from those values and explicit issue trade-offs.
- Represent Ask decisions with five structured slots and explicit yes-side
  orientation. Ask copies one prompt-visible canonical profile; Find does not
  submit those fields.
- Treat Ask question and Find diagnosis prose as yes/no presentation fields,
  removing the fuzzy lexical semantic scorer, canonical question aliases, and
  orientation markers from the answer contract.
- State the enforced raw-JSON envelope, auxiliary-first yes/no grammar, and
  no-ellipsis Ask evidence rule directly in the generated task prompts.
- Keep opaque IDs and schema keys exact. Normalize decision strings and Ask
  evidence only by Unicode compatibility, case, and whitespace; retain Find's
  bounded visible-source span contract.
- Make shaped Find reward the mean of four cumulative stage F1 scores,
  including final strict relation F1, so exact-plus-spam scores below a concise
  exact answer.
- Name the model-free Ask oracle truthfully as the exact answer ceiling rather
  than implying that it independently derives the answer from public profiles.
- Focus split auditing on exact instance identity, one policy-semantic identity,
  and one word-ngram TF-IDF near-neighbor check.
- Replace the historical Elicit attack framework with two prompt-only Find
  probes, three Ask references, exact ceilings, and compact corpus diagnostics.
- Consolidate release verification into `bash scripts/local_smoke.sh`, which
  regenerates splits and summaries, runs local gates, builds fresh artifacts,
  loads packaged tasksets, and records concise hashes without calling Prime.
- Remove obsolete fuzzy-contract tests, retired exploit fixtures, structural
  holdout schedules, attempt-ledger machinery, and documentation for deleted
  release paths.
- Document the remaining scientific limits: one public synthetic generator,
  public answers, one public trade-off vector winning Ask in 90 of 100
  evaluation rows, no demonstrated training transfer, and no live-human export.
- Correct the Elicit dataset card to state that scenarios contain three to five
  documents, and stage a small optional usefulness pilot before any complete
  exact-artifact model study.

## 0.5.0 - 2026-08-30

- Replace heuristic contradiction-passage discovery with explicit authored
  document/quote relationships for all 24 Elicit template families. Regenerate
  both corpora and add corpus-wide validation that opposing evidence cannot be
  another planted issue or distractor. This corrects the five affected
  `regional-archives-access` evaluation rows in 0.4.1.
- Replace the finite `(issue type, target stance) -> phrase` renderer with
  issue-independent faction value descriptions. Compose issue stances from
  general latent values and explicit alternatives, record question polarity,
  and add polarity-reversal and summary-invariance regressions.
- Make shaped Find training precision-sensitive by averaging stage F1 scores
  instead of stage recalls. Unmatched and overlapping hedge candidates now
  lower reward; concise exact answers strictly beat exact-plus-spam answers.
- Replace Ask's hidden canonical-token gate with a structured target containing
  evidence, type, yes-side polarity, contradiction relationship, and faction
  stances. Add separate format, grounding, stance, diagnosis, and relationship
  diagnostics so semantic failures are distinguishable from formatting errors.
- Add uniform, empirical-prior, visible-frequency, smoothed neighbor-frequency,
  distance-weighted k-NN, and train-split text-only probability comparators for
  Predict. Report normalized Brier and Brier skill relative to uniform alongside
  probability reward and accuracy.
- Align both Hub environments and both shared packages at 0.5.0, and bump the
  scenario schema to `urn:commonground:schema:scenario:3`.
- Complete the exact-artifact four-model study: 6,000 rollouts over three task
  modes, probability-native Predict comparators, component diagnostics, and
  paired task/template-clustered intervals. Disclose one Qwen Ask provider 502
  followed by a successful internal retry (1/6,000); the failure reproduced
  under serial execution and the original run was retained without score-based
  substitution.
- Publish and read back 12 version-pinned Prime evaluation records, each with
  500 samples and exact artifact provenance; the Qwen Ask record reports the
  single disclosed recovery.

## 0.4.1 - 2026-08-30

- Include byte-identical legal files under each environment's nested
  `LICENSES/` directory so Prime CLI source archives retain Apache-2.0 text and
  Predict's provenance notice. Add a regression model of the Prime 0.6.28 and
  0.6.29 archive collector. Task code, corpora, and scoring are unchanged from
  the private 0.4.0 candidate.
- Complete the exact-private-artifact study across four model families and
  three task modes: 6,000 clean rollouts, zero recovered/error history, and
  paired task or template-hierarchical bootstrap intervals. Document the
  sparse Elicit rewards and model-free comparator boundary without claiming
  demonstrated training value.

## 0.4.0 - 2026-08-29 (private candidate)

- Remove Elicit's public issue-signature and exact-stance clauses. Faction
  summaries now expose indirect policy principles, and the prompt-only 0.3
  summary-codebook baseline falls from 0.787 on the historical corpus to 0.000.
- Separate exact-instance, canonical-prompt, and policy-issue fingerprints;
  block cross-split semantic overlap and add token-Jaccard and word-ngram
  TF-IDF nearest-neighbor audits. Rename Elicit split provenance as
  template/layout profiles rather than independent generator families.
- Replace the hidden Ask keyword-value table with simulated answer coverage
  combined with faction disagreement. Add optional staged Find training reward
  while retaining strict end-to-end F1 as the default evaluation objective.
- Make Predict's primary reward `1 - normalized Brier`, retain argmax accuracy
  and Brier as diagnostics, and reject missing, extra, duplicate-normalized, or
  malformed prediction maps.
- Add hierarchical Elicit uncertainty analysis that resamples 20 base
  templates and then their five variants; record corrected historical 0.3
  intervals and the measured 0.3 leakage baseline.
- Bump both Hub environments to 0.4.0 and both shared packages to 0.3.0. A new
  exact-artifact model study is required before the candidate is published.

## 0.3.0 - 2026-08-28

- Replace both public evaluation corpora with 100-row, breaking benchmark
  revisions and expand their synthetic training splits to 200 Predict rows and
  100 Elicit rows.
- Make Predict votes depend on explicit statement dimensions and use disjoint
  training/evaluation profile-generator families; require three-class
  probabilities, normalize multiclass Brier to `[0,1]`, and publish 1-NN/5-NN
  alongside clearly labeled held-out and generator diagnostics.
- Remove Elicit's fixed document/faction codebook with opaque identifiers,
  randomized visible structure, varying faction counts, and varied stance
  patterns; add prompt, answer, structural, and cross-split integrity audits.
- Redesign Find around precise evidence, semantic diagnosis, paired
  contradiction evidence, duplicate-span rejection, and separate localization
  and type metrics.
- Redesign Ask as normalized top-two selection from three candidate issues,
  strengthen the semantic decision-term gate, and make an exact response attain
  1.0 under every polarization setting.
- Bump `commonground-score` and `commonground-scenarios` to 0.2.0 for the
  breaking score and scenario-schema contracts.
- Complete the exact-private-artifact 100-task/five-rollout study across four
  model families and three task modes (6,000 clean rollouts); add deterministic
  paired task-cluster bootstrap intervals and preserve complete run provenance.

## 0.2.3 - 2026-08-27

- Reissue both Hub environments with closure-scoped dependency provenance so
  an unrelated workspace member's version bump cannot mutate an already
  published sibling artifact.
- Align the inspectable Predict source README and dependency manifest with the
  audited repository state before public visibility.

## 0.2.2 - 2026-08-26

- Replace Elicit-ask's unreachable hidden canonical-sentence gate with a
  prompt-visible contract: exact document/quote grounding, strict yes/no
  form, and at least one informative word shared with the quoted passage.
- Split each matched question's utility evenly between issue grounding and
  per-faction stance accuracy, retain disagreement/polarization scaling, and
  use global one-to-one assignment so duplicates earn no second match.
- Add the observed baseline regression: a valid grounded paraphrase with
  partially correct stances now receives partial credit, while changing hidden
  canonical wording cannot change its score.

## 0.2.1 - 2026-08-26

- Restore real legacy `SingleTurnEnv` adapters from `load_environment()` so
  the current Prime Hosted Evaluation runner can execute both packages, while
  preserving the exported native-v1 tasksets used by local evaluation and
  Hosted Training.
- Add `load_taskset()` as the explicit direct-construction helper and bundle a
  pure-chat `NullHarness` with Predict so native-v1 runs do not fall back to the
  bash/code-agent harness.
- Extend source and clean-wheel regression gates across both runner contracts,
  including exact legacy loader calls, taskset/harness plugin resolution, and
  Predict hidden-label non-leakage.

## 0.2.0 - 2026-08-26

- Migrate both environments from deprecated Verifiers v0 to native v1 tasksets,
  rewards, metrics, harnesses, and trace scoring on `verifiers==0.3.0`.
- Redesign the elicit held-out corpus as twenty unique authored semantic tasks
  and require every submitted finding quote to be an ordered contiguous span of
  its claimed visible document with substantial planted-anchor coverage and no
  normalization of meaning-changing symbolic operators.
- Add bounded, fail-closed completion parsing and adversarial reward regressions
  for oversized, deeply nested, fabricated, reordered, and meaning-changing
  output.
- Separate predict training and evaluation policy-text banks, strictly validate
  all snapshot dimensions, masks, labels, votes, clusters, and metadata, and
  remove hidden labels from auxiliary task state.
- Centralize a strict human-snapshot contract with positional pseudonyms,
  k-anonymous cluster partitions, recomputed counts, identifier screening, and
  consent, rights, source, schema, exporter, and privacy-review attestations;
  apply it to every non-synthetic Predict input path before masking. Bound
  snapshot sizes and reject unverified PCA-derived centers and comment metrics.
- Prepare corrected shared packages as 0.1.1 and exactly pin them from the
  0.2.0 environments.
- Include complete license files in every artifact and preserve the Context
  Engine demo fixture's MPL-2.0 notice, immutable source, and hashes.
- Remove colliding top-level project files from wheels, update the lock to
  patched dependencies, ignore local Prime/output trees, and strengthen archive
  and release verification.
- Mark public evaluation answers and the synthetic/human-validity boundary
  explicitly. Historical elicit baselines are not comparable to 0.2.0 and must
  be rerun before a public performance claim.

## 0.1.2 - 2026-08-25

- Make env packages standalone-installable for Hub actions by moving workspace
  sources to the root; add Hub tags metadata.

## 0.1.1 - 2026-08-25

- Add a `split` env-arg for bundled data selection.

## 0.1.0 - 2026-08-16

- Release `commonground-predict`, a deterministic masked-vote prediction
  environment for fictional enterprise AI-deployment policies, and
  `commonground-elicit`, a document-grounded policy-problem finding and
  question-raising environment.
- Include reproducible model-free floor tooling, synthetic train/eval splits,
  shared scoring utilities, and seeded planted-scenario generation.
- Label every bundled data split as synthetic; v0 contains no verified
  real-human data.
- Known limit: `commonground-elicit` question raising uses bounded-recall
  matching against generator-authored questions and stance vectors. Sensible
  unlisted paraphrases can receive zero utility, so the find task remains the
  v0 headline.
