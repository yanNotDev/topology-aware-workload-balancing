# Topology-aware workload balancing

Code, derived benchmark data, and results for *Topology-Aware Workload
Balancing for Tail-Risk Reduction in Simulated Searches of Synthetic and Real
Building Layouts*. The study compares coordinate K-means, topology-aware
workload balancing, and graph-distance K-medoids on synthetic graphs and 30
residential floor-plan graphs. Completion times are simulation outputs, not
observed emergency-response times.

## Setup

Python 3.12 is recommended.

```text
python -m venv .venv
python -m pip install -r requirements.txt
```

## Reproduction

```text
python src/run_synthetic.py --output reproduced/synthetic
python src/run_real_layout.py --input-dir data/real_layouts --output reproduced/real
python src/run_sensitivities.py --input-dir data/real_layouts --output reproduced/sensitivities
python src/run_graph_pam.py --output reproduced/graph_pam
python src/generate_diagnostics.py --source results/real_primary --output reproduced/diagnostics
python src/benchmark_runtime.py --output reproduced/runtime
```

Full simulation and runtime runs may take some time.

## Tests

```text
python -m unittest discover -s tests -v
```

## Data and licensing

Recreating the 30-layout derivative from the upstream dataset requires a
separate download of the Modified Swiss Dwellings JSON corpus. Its sources,
licences, and the transformations applied here are documented in
`data/real_layouts/LICENSE_AND_ATTRIBUTION.txt`.

Software is licensed under the MIT License in `LICENSE`. Derived real-layout
data are separately distributed under CC BY-SA 4.0 as described in the data
attribution notice. Third-party source data are not included.
