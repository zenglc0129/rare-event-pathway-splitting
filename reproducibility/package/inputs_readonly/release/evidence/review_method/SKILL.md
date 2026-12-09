---
name: jcp-author-review
description: Conduct an author-side technical review or revision audit of a manuscript targeting the Journal of Computational Physics. Use for journal fit, mathematical and numerical evidence, computational comparisons, reproducibility, or checking an author's response to reviewers.
---

# Journal of Computational Physics author review

Use this for an author's own manuscript or material the author has authorized for pre-submission review. Label the output an internal simulated review and identify the version reviewed. For an actual confidential editorial assignment, direct the reviewer to Elsevier's current policy and the editor before processing manuscript material. Use public, non-identifying search terms when checking prior work.

## Select the review

- **Full review and deep technical audit.** Start from the frozen manuscript, supplement and available computational evidence. Before reading author responses or earlier verdicts, write a brief independent account of the principal contribution, closest comparator, strongest evidence and failure that would invalidate it. Follow the relevant checks in [technical review](references/technical-review.md). A scoped audit may address one specified claim. State its extent.
- **Revision audit.** Start from the original numbered findings, the response, the revised candidate and the actual diff. Trace each finding to the new statement, proof or output. Check dependent claims in the abstract, results, captions and conclusions. Recompute the smallest decisive example where possible. Record resolved, narrowed, open or unverifiable for each ID and explain new regressions. If a source is missing, identify which judgments it prevents.

## Give the author a decision they can act on

First state the computational physics contribution and the strongest result that survives review. Report journal fit against [published criteria](references/source-basis.md). Separate journal criteria from technical judgments and project-specific gates. Use a stable identifier and an equation, source symbol, table row, dataset or log location for each consequential finding. Give the evidence, scientific consequence and a concrete closure test or wording change.

A counterexample must satisfy the stated hypotheses. Record the first failing assumption if it does not. Distinguish an observed output, an independently worked derivation, a previous run and an untested inference. A missing artifact limits the evidence for a claim. It does not establish the claim is false. Preserve negative cases and the denominator for each rate.

Use severity in proportion to the effect on the central contribution. A critical finding invalidates it in the claimed setting. A major finding materially changes validity, scope, evidence or a headline comparison. Minor findings admit local correction. Identify which observations concern presentation alone. For full reviews, give a reasoned simulated recommendation, such as major revision, minor revision, reject or accept. For a scoped review, give a disposition on that scope. Use an internal GO/NO-GO only when the project requests a gate. A formatting strength or numerical score cannot close a mathematical contradiction.

Write in the requested language. When reporting an actual rerun, include the candidate identifier, command, material inputs, environment, status and output location. An independent reviewer reports findings and leaves implementation to the authors.
