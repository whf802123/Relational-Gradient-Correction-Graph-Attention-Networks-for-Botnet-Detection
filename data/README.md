# Dataset preparation

Prepare the following CSV files and place them in this directory. The original raw-to-CSV conversion pipeline and data files are not distributed in this repository.

## CTU-13

Expected filename: `CTU13.csv`.

- `Label`: integer binary labels, 0 = Normal, 1 = Botnet.
- `num`: optional row identifier, excluded from input features.
- Remaining columns: prepared numerical features. The main script converts values to numeric and fills missing values using training-set medians before scaling.

## IoT-23

Expected filename: `iot23_combined_new.csv`.

- `label`: class label as text.
- IP fields (when present): `id.orig_h`, `id.resp_h`.
- Numerical fields (when present): `ts`, `id.orig_p`, `id.resp_p`, `duration`, `orig_bytes`, `resp_bytes`, `missed_bytes`, `orig_pkts`, `orig_ip_bytes`, `resp_pkts`, `resp_ip_bytes`.
- Categorical fields (when present): `proto`, `service`, `conn_state`, `history`, `local_orig`, `local_resp`.

The main RGC-GAT script selects available fields, filters specified rare classes, retains C&C and C&C-HeartBeat, and samples 5% of other retained classes. It performs its own encoding and scaling. Supply the original consolidated CSV used for the experiment to reproduce the original experimental setup; raw dataset sources alone do not guarantee identical prepared records.

The programs resolve the dataset location relative to this repository. Keep the CSV filenames unchanged.
