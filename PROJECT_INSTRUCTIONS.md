# Geometric Data Analysis Project Instructions

The report should show that the project team can explain a research contribution, identify the assumptions that make it work, and substantiate a specific judgment about where it applies. This brief is for private planning. The instructor’s current course page prohibits LLM use for the class and requires students to write their code, report, and slides by hand. Consult the course guidance directly when doing the project. [Instructor’s course page](https://www.jeanfeydy.com/Teaching/)

## Deliverables and deadline

- Submit a 4–8 page PDF in the two-column SIGGRAPH LaTeX format. The supplied example uses `\documentclass[sigconf]{acmart}`. Write the report and slides in English. The oral presentation may be in French. [SIGGRAPH author instructions](https://www.siggraph.org/preparing-your-content/author-instructions/) · [Example PDF](https://www.siggraph.org/sites/default/files/template-sigconf.pdf) · [ACM LaTeX template](https://portalparts.acm.org/hippo/latex_templates/acmart-primary.zip)
- The instructor’s course page lists **Wednesday, 9 December 2026 at 23:59 Paris time**. The assignment excerpt gives 23 November 2026, which falls on a Monday. Confirm the applicable deadline against the latest course announcement and plan around the earlier date until the discrepancy is resolved. [Instructor’s course page](https://www.jeanfeydy.com/Teaching/)
- The same page lists a 30-minute quiz on 11 December and presentations on 15–17 December, with 10 minutes plus questions. [Instructor’s course page](https://www.jeanfeydy.com/Teaching/)

## Scope and grading goals

The annotated PDF in this folder, *Modeling the Shape of the Brain Connectome via Deep Neural Networks*, is the working candidate. Confirm the assigned topic and check whether the course groups it with follow-up papers. If it does, study the group as a whole and choose a main paper or result for the detailed analysis.

| Criterion | Points | What the work should demonstrate |
| --- | ---: | --- |
| Context | 5 | State the problem, why its geometry matters for the target application, and what plausible alternatives offer. |
| Main contribution | 5 | Explain a central theorem, proof idea, or algorithm in your own words. Define the objects and assumptions, and explain how an important design choice leads to the claimed result. |
| Limitations and extensions | 5 | Formulate a precise limitation or hypothesis and support it with a derivation, counterexample, or controlled experiment. Explain its consequence for the intended use. |
| Lecture quiz | 5 | Prepare independently from the lectures and course exercises. |

## Suggested workflow

1. Read the assigned papers and record the exact claims, their assumptions, the evidence behind them, and the alternatives the authors considered.
2. Choose one claim to investigate. For a theoretical result, trace where a key assumption enters the argument and look for a case at its boundary. For an empirical method, design a small example that isolates one property and use a simple baseline where it helps explain the outcome. Favor a tractable example or derivation over large-scale training.
3. Write down the expected outcome and the conditions for interpreting the result before testing it. Record what actually happens and qualify the conclusion to match the evidence. Use [Lecture 4](https://www.jeanfeydy.com/Teaching/geometric_data_analysis/MVA_deep_learning.pdf) as the course reference for qualitative analysis.
4. Draft the report around the question, the original contribution, and your investigation. Make every figure original and give it a caption that explains what varies and what the reader should observe.
5. Review the compiled PDF at normal reading size. Check the page count, two-column layout, English prose, readable figure labels, consistent notation, and complete references. Check that each main claim is supported and that the team can explain the central result and critique aloud.
