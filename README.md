# ReRAM-CIM-LGC
### Differential 2T2R ReRAM Compute-in-Memory Accelerator with Loading-Gain Compensation

FP2-CIM-LGC is a circuit-aware hardware project exploring a low-precision CNN compute-in-memory architecture built around **FP2-E1M0 block-floating-point weights** and **differential 2T2R ReRAM crossbars**. The repository brings together Python-based inference and circuit modeling, SPICE validation, device-level modeling, and a SystemVerilog digital processing architecture.

The central engineering problem is the deterministic loading error introduced by a passive shared-sense-resistor readout. The project models that resistive-divider behavior and evaluates a branch-specific loading-gain correction that compensates for the modeled shared-resistor term before the two differential branch currents are subtracted.

---

## Project details

| Field | Details |
|---|---|
| Project author | Pallavi Behura |
| Institution | Bhoj Reddy Engineering College for Women (BRECW) |
| Project work dates | December 14 and December 17, 2026 |
| Focus | Analog Compute-in-Memory, ReRAM, digital hardware integration |
| Network evaluated | ResNet-18 |
| Dataset | CIFAR-10 |
| Main implementation | Python, Verilog/SystemVerilog, SPICE, Verilog-A |

The dates above identify the stated project work period. Experiment logs and result files retain their original execution timestamps.

## At a glance

- **Numerical format:** FP2-E1M0 signed levels with a shared E8M0 block scale.
- **Memory cell:** one differential 2T2R pair per logical weight.
- **Compute:** analog matrix-vector multiplication through crossbar conductances and resistive-divider equations.
- **Readout:** separate sensing of positive and negative branches before digital subtraction.
- **Compensation:** a per-bitline gain factor derived from the programmed conductances and shared sense resistance.
- **Digital architecture:** FP2 packing/unpacking, processing-element tile, streaming, accumulation, and post-processing RTL.
- **Validation:** ngspice reference comparisons, closed-form nodal analysis, and vectorized numerical evaluation.

## Evaluation results

The following table reports the stored CIFAR-10 Top-1 evaluation for ResNet-18 over the full 10,000-image test set. The evaluated configurations use the corresponding block size and tile height, B = M.

| B = M | FP2 digital | Crossbar, raw | Crossbar, calibrated |
|---:|---:|---:|---:|
| 32 | 92.42% | 77.66% | **92.42%** |
| 64 | 92.47% | 57.54% | **92.47%** |
| 128 | 92.81% | 11.60% | **92.81%** |
| 256 | 92.43% | 10.00% | **92.43%** |

The raw analog results show the accuracy loss associated with loading in the shared-sense-resistor readout. Applying the branch-specific compensation restores the corresponding FP2 digital accuracy in the reported shared-resistor model and evaluated configurations.

**Interpretation:** these are simulation and model-evaluation results. They do not represent measurements from fabricated silicon. The calibrated column should be read as compensation within the modeled circuit path, not as proof that all device, interconnect, converter, or time-dependent errors have been eliminated.

---

## Architecture

### 1. FP2-E1M0 representation

The weight representation uses the signed levels:

`{0, +0.5, -0.5, +1, -1}`

A shared E8M0 scale is associated with each weight block. The block dimension is mapped to the crossbar tile height in the evaluated B = M configurations. The design-space evaluation sweeps B = M across 32, 64, 128, and 256.

### 2. Differential 2T2R storage

Each logical weight is represented by a positive and a negative ReRAM branch. Its signed value is proportional to the conductance difference:

`w ∝ G_p - G_n`

The modeled cell uses three resistance states:

| State | Resistance |
|---|---:|
| LRS | 542.8 Ω |
| MID | 1,099.8 Ω |
| HRS | 218.6 kΩ |

The differential pair represents the sign through the polarity of the conductance difference. This is a two-cell differential representation, rather than a multi-cell bit-sliced weight implementation.

### 3. Weight-stationary crossbar

The array is organized as an M-row by K-column tile. Weights remain stored in the array while activation values are applied to the wordlines. The crossbar produces branch currents on the bitlines, implementing the matrix-vector operation through the electrical network.

The project evaluates the relationship between block size and tile height because the shared block scale and the accumulation performed along a column must remain compatible.

### 4. Readout and conversion

The nominal low-resistance readout configuration uses a passive shared sense resistor of 20 Ω and a read voltage of 0.1 V. Other operating points are evaluated in the sweep scripts; consult the corresponding CSV/JSON outputs for each configuration.

The positive and negative branches are sensed separately. The architecture models 6-bit SAR conversion with two conversion paths per differential column so that each branch can be corrected before subtraction.

### 5. Shared-sense-resistor loading correction

For a branch bitline j, the loading factor is:

`α_j = 1 + R_s · Σ_i G_ij`

The positive and negative branches have their own conductance sums and therefore their own factors. Applying the factors before subtraction gives, within the shared-sense-resistor model:

`α_p I_p - α_n I_n = (G_p - G_n)^T V`

The correction targets deterministic gain attenuation due to the modeled shared sense resistor. Its coefficients are computed from the programmed conductance values and circuit parameters. The nominal correction path does not require a conductance read-back or neural-network retraining. Drift and other changing device conditions require separate evaluation and may motivate refreshing the coefficients.

---

## Modeling and validation

The evaluation flow connects circuit behavior to network-level accuracy in four stages.

| Stage | Method | Reported comparison |
|---|---|---|
| Circuit reference | ngspice DC operating-point solution | Reference circuit result |
| Analytical circuit model | Closed-form nodal equations | Worst disagreement of 3.41 × 10⁻⁷% across 87,168 evaluated tiles |
| Accelerated solver | Vectorized GPU computation | Less than 10⁻¹² relative disagreement against the nodal model |
| Network evaluation | ResNet-18 inference using the crossbar computation path | 357 million MAC reads in the reported full evaluation flow |

The analytical model evaluates the resistive network without relying on an additive-noise substitute for the shared-resistor loading effect. The vectorized solver uses the same circuit equations to make large tile sweeps practical.

### Nonideality and design-space studies

The repository includes evaluation code and stored outputs for:

- **Device variability:** variation in programmed conductance and its effect on differential weights and inference accuracy.
- **Conductance drift:** changes in device conductance over time, including stale and refreshed correction cases.
- **ADC resolution:** the effect of converter precision and full-scale configuration.
- **Wire parasitics:** distributed wordline and bitline resistance beyond the lumped shared-sense-resistor model.
- **Readout topology:** comparison of single- and split-sensing configurations and multiple resistance operating points.
- **Hardware estimates:** configurable area, energy, and delay analysis for array and peripheral components.

---

## RTL and digital processing architecture

The `rtl/` directory contains the Verilog and SystemVerilog modules for the digital processing and interface logic surrounding the modeled analog array.

| RTL file | Function |
|---|---|
| `fp2_packer.v` | FP2 weight packing |
| `fp2_packer_dsp.v` | DSP-oriented FP2 packing |
| `fp2_unpacker.v` | FP2 weight unpacking |
| `im2col_stream_engine.sv` | Feature-map patch generation and streaming |
| `pe_tile.sv` | Processing-element tile organization |
| `residual_post_proc.sv` | Residual and post-processing operations |
| `resnet18_reram_top.sv` | Top-level ResNet/ReRAM integration interface |
| `tb_accum.v`, `tb_unpacker.v` | RTL testbenches |

The digital subsystem includes weight formatting, activation streaming, accumulation, configuration/control, and neural-network post-processing.

**Implementation boundary:** the RTL describes digital processing and integration logic. The analog ReRAM cell behavior, resistive crossbar network, and analog sensing are modeled separately using the Python, SPICE, and Verilog-A components. The repository does not claim that the complete analog macro is implemented as synthesizable RTL or fabricated silicon.

---

## Repository structure

```text
.
├── README.md
├── ARCHITECTURE.md
├── LICENSE
├── requirements.txt
├── Python modeling and evaluation scripts
├── RTL modules and testbenches
├── SPICE decks and ReRAM device model
└── results/
    ├── csv/       Evaluation sweeps and accuracy results
    ├── figures/   Generated PNG and PDF figures
    ├── json/      Hardware and model reports
    └── logs/      Execution and validation logs

rtl/
    FP2 packing/unpacking, processing-element, streaming,
    top-level integration, post-processing, and testbench files

spice/
    ReRAM programming/read decks, crossbar decks,
    PWL stimuli, and the Verilog-A device model
```

### Key Python and utility files

| File | Purpose |
|---|---|
| `analog_eval.py` | Network inference using the analog crossbar model, including loading correction and nonideality options |
| `crossbar_array_test.py` | Crossbar equations and ngspice netlist generation |
| `column_mac_test.py` | Single-column MAC and sensing experiments |
| `crossbar_cli.py` | Command-line crossbar evaluation |
| `ngspice_bridge.py` | Python-to-ngspice interface |
| `ngspice_full_sweep.py` | Circuit-level tile sweeps |
| `qat_finetune_fp2.py` | FP2 quantization-aware training |
| `benchmark_resnet18.py` | ResNet-18 layer and inference benchmarking |
| `hw_model.py` | Area, energy, and delay estimation |
| `wordline_ir.py` and `wire_mesh.py` | Distributed interconnect analysis |
| `generate_project_figures.py` | Generation of project plots from stored result files |
| `index.html` and `server.py` | Local crossbar exploration interface |

### Validation and experiment scripts

The root-level shell scripts organize the existing evaluation workflows:

| Script | Workflow |
|---|---|
| `run_final_validation.sh` | Final accuracy and hardware-model validation |
| `run_followup_validation.sh` | Follow-up wire, drift, and hardware-model sweeps |
| `run_activation_gate.sh` | Activation quantization checks |
| `run_extended_validation.sh` | Extended accuracy, ADC, and hardware studies |
| `run_readback_refresh.sh` | Read-back refresh and drift evaluation |
| `run_readout_comparison.sh` | Readout configuration comparison |
| `run_sense_comparison.sh` | Sensing topology and ADC full-scale comparison |
| `run_multiseed_qat.sh` | Multi-seed quantization-aware training and evaluation |
| `run_device_variability.sh` | Device variability sweep |
| `rerun_neurosim.sh` | NeuroSim comparison workflow |
| `sync_results.sh` | Result-file synchronization utility |

Some workflows expect CIFAR-10 data and pretrained or QAT checkpoints in the paths configured by the scripts. Those datasets and checkpoints are not installed by the requirements file. Review the script arguments and expected input paths before launching a long sweep.

---

## Setup and basic checks

### Requirements

- Python 3.10 or newer
- PyTorch 2.0 or newer
- torchvision 0.15 or newer
- NumPy 1.24 or newer
- Matplotlib 3.6 or newer
- ngspice for circuit-level validation
- CUDA GPU is optional; CPU execution is supported but can take longer

Install the Python packages:

~~~bash
python3 -m pip install -r requirements.txt
~~~

Run the available self-tests:

~~~bash
python3 analog_eval.py --self-test
python3 hw_model.py --self-test
python3 ngspice_full_sweep.py --self-test
python3 generate_project_figures.py --self-test
~~~

For command options, inspect the relevant script's help output, for example:

~~~bash
python3 analog_eval.py --help
python3 crossbar_cli.py --help
python3 ngspice_full_sweep.py --help
~~~

The experiment scripts are resumable in several workflows and may skip outputs that already exist. Before rerunning a workflow, check its input data, checkpoint paths, selected operating point, output CSV names, and log destinations. Do not assume that a script will download missing datasets or checkpoints.

---

## Scope and limitations

- **Model-based evaluation:** the reported device parameters are used in SPICE-calibrated Verilog-A and circuit models. They are not measurements from a fabricated accelerator.
- **Shared-resistor correction:** the algebraic correction compensates for the modeled shared-sense-resistor loading term. It does not remove every analog nonideality.
- **Wire parasitics:** distributed interconnect resistance introduces spatial voltage drops that a single scalar gain cannot fully compensate. A 49.1% residual is reported for the evaluated wire-parasitic case.
- **Conductance drift:** drift can make coefficients computed from the original programmed conductances stale. Refresh behavior is evaluated separately.
- **Area interpretation:** ReRAM array area and a complete chip floorplan are different quantities. Peripheral circuits, converters, drivers, buffers, and control logic must be included in a system-level area estimate.
- **RTL versus analog implementation:** the RTL covers the digital processing architecture; the analog array is represented by separate circuit and device models.

---

## References

1. **Reconfigurable 2T2R ReRAM Architecture for Versatile Data Storage and Computing In-Memory.**  
   [ResearchGate publication](https://www.researchgate.net/publication/346358781_Reconfigurable_2T2R_ReRAM_Architecture_for_Versatile_Data_Storage_and_Computing_In-Memory)

This publication is included as related background on 2T2R ReRAM architectures and compute-in-memory. It is a separate reference from the Stanford compact-model terms noted below.

---

## Third-party model notice

The file `spice/rram_v_1_0_0_openvaf.va` contains a Stanford ReRAM Verilog-A compact model and retains its embedded terms of use. Those terms require acknowledgement of the **Stanford Nanoelectronics Research Group of Prof. H.-S. Philip Wong** and citation of the model publication identified in the source file:

Jane Zizhen Jiang, Shimeng Yu, Yi Wu, Jesse H. Engel, Ximeng Guan, and H.-S. Philip Wong, **“Verilog-A Compact Model for Oxide-based Resistive Random Access Memory.”**

This acknowledgement is included to comply with the notice embedded in that third-party model. The embedded notice and the current terms governing that model apply to that file; the top-level project licence does not replace them.

## License

The top-level `LICENSE` file states the MIT License for the project. Third-party components, including the ReRAM compact model identified above, remain subject to their own embedded licence terms.
