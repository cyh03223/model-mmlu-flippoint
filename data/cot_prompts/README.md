# Few-shot chain-of-thought exemplars

`mmlu_cot.json` holds, for each subject used in the FlipPoint study, a header line and five worked
exemplars in this format:

```
The following are multiple choice questions (with answers) about high school chemistry.

Q: <question>
(A) ... (B) ... (C) ... (D) ...
A: Let's think step by step. <reasoning> The answer is (C).
```

Source: Chain-of-Thought Hub (Yao Fu et al., 2023), `MMLU/lib_prompt/mmlu-cot.json`,
https://github.com/FranxYao/chain-of-thought-hub, commit 461e2d5, MIT License.
The exemplar questions are MMLU dev-split questions; none of the 15 appears in the MMLU test split
(checked against the biology, chemistry and US history test sets).

Only the three subjects in use are copied here. To add a subject, copy its entry from the source file.
