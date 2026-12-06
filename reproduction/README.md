# Paper reproduction

The [VLDB 2027 submission artifact](https://github.com/ZW-SIYUAN/TabCD/releases/tag/vldb2027-artifact-v1) covers 17 datasets and 20 evaluated rule configurations. It accompanies the submission of *From Rules to Rows: Exact Constrained Decoding for LLM-Based Tabular Synthesis*.

1. Download `TabCD-VLDB2027-artifact-v1.zip` from the release, extract it, and run `python verify.py` from the extracted directory.
2. Use the [configuration index](configurations.csv) to find data origins, exact split counts, the requested generation counts, and rule categories. The archive contains corresponding typed domains, rules, input hashes, and synthetic input files.
3. Follow the archive README for the original experiment entry points, the figure and table inputs, and the instructions to redraw Figs. 4 and 11. The [reported summary](reported_summary.json) lists the submission's principal aggregate values.

The archive includes scientific source snapshots for six host generators and two constraint baselines. Full neural reruns require restoring external data and selected checkpoints, or retraining with the recorded settings. The repository [Quick Start](../README.md#quick-start) provides two small runnable examples.

Archive SHA-256: `4abeba9801b111b4a8f6e5859ec99992bd852c50d7e639e8fe89d5fb2b9799b3`
