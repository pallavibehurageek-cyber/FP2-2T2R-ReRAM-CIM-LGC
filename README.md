# FP2 on a 2T2R ReRAM Crossbar

## Project Overview

This project investigates the circuit-level modeling and hardware architecture of a **2-bit Block Floating-Point (FP2-E1M0) Convolutional Neural Network (CNN) accelerator using a 2T2R differential Resistive Random-Access Memory (ReRAM) crossbar architecture**.

The central objective is to explore how neural-network computation can be performed directly within resistive memory arrays through analog Compute-in-Memory (CIM), reducing dependence on conventional digital multiplication and data movement between memory and processing units.

The implementation integrates low-precision neural-network quantization, differential conductance-based weight representation, analog crossbar computation, circuit-exact resistive-divider modeling, and hardware-level performance analysis.

A key engineering contribution is the investigation and compensation of deterministic loading errors introduced by passive shared-sense-resistor readout. Rather than approximating these effects using additive noise, the computational framework models the actual resistive-divider behavior and derives a per-bitline gain correction to recover the ideal differential matrix-vector product.

The project connects multiple layers of hardware design:

- **Numerical representation:** FP2-E1M0 block-floating-point quantization.
- **Memory architecture:** Differential 2T2R ReRAM crossbar arrays.
- **Analog computation:** Matrix-vector multiplication through Ohm's Law and Kirchhoff's Current Law.
- **Circuit analysis:** Resistive-divider equations and nodal analysis.
- **Readout architecture:** Passive sensing, separate differential branches and SAR ADC modeling.
- **Digital hardware:** Verilog/SystemVerilog peripheral and accelerator architecture.
- **Performance evaluation:** Inference accuracy, device variability, energy, area and delay analysis.


**Project author:** Pallavi Behura  
**Institution:** BRECW  
**Project work dates:** 2026-12-14 and 2026-12-17

---

# FP2 on a 2T2R ReRAM Crossbar

Circuit-exact simulation of a 2-bit block-floating-point (FP2-E1M0) CNN
accelerator on a 2T2R resistive-RAM crossbar, with per-column loading-gain
calibration. Every convolution is executed through the resistive-divider
equations; no additive-noise surrogate is used anywhere.

## Experimental Results

CIFAR-10 Top-1, ResNet-18, full 10,000-image test set:

| B = M | FP2 digital | crossbar, raw | crossbar, calibrated |
|------:|------------:|--------------:|---------------------:|
| 32    | 92.42%      | 77.66%        | **92.42%** |
| 64    | 92.47%      | 57.54%        | **92.47%** |
| 128   | 92.81%      | 11.60%        | **92.81%** |
| 256   | 92.43%      | 10.00%        | **92.43%** |

### Results Analysis

The experimental results compare ideal FP2 digital inference against raw and calibrated analog crossbar computation.

The raw crossbar configuration demonstrates the impact of shared-sense-resistor loading on the numerical output as the block and tile dimensions increase.

The calibrated configuration compensates for this deterministic gain distortion and recovers the corresponding FP2 digital inference accuracy across the reported configurations.

The significance of these results is that the correction operates at the circuit-model level rather than modifying the neural-network architecture or relying on retraining to compensate for analog errors.

The results establish the effectiveness of the proposed loading-gain correction within the modeled resistive-divider computation path.

---

## The Problem

A block-floating-point format shares one scale across `B` weights. A crossbar
column produces one current, which can carry one scale. **The block size and
the tile height are therefore the same physical parameter.** FP2 is used with
`B = 32`; amortising the ADC wants `M ≥ 128`.

Built naively, the collision is fatal: accuracy falls to chance by `M = 128`.

### Architectural Significance

This creates a fundamental interaction between the numerical representation of neural-network weights and the physical organization of the memory array.

In conventional digital computation, weight representation and processing hardware can be designed relatively independently. In analog crossbar computation, however, the organization of the weights directly determines the physical arrangement of the conductance cells.

The shared scaling factor must remain compatible with the accumulation performed along each crossbar column.

The tile dimension also influences the loading behavior of the shared sensing network. Increasing the number of cells connected to a bitline changes the total conductance and consequently affects the sensed current.

Therefore, the design must address both numerical scaling constraints and circuit-level sensing limitations.

---

## The Cause

A shared sense resistor holds the bitline slightly above ground, reducing the
drive across every cell on it:

```text
I_actual = I_ideal / (1 + R_s · G_col)
```

The denominator contains no activation term. It is a **deterministic gain set
by the programmed conductances**, not noise — which is why an additive-noise
model cannot see it, and why it grows with `M` instead of averaging away.

### Circuit-Level Interpretation

The shared sense resistor introduces a voltage drop associated with the accumulated conductance of the bitline.

As a result, the voltage across the individual memory cells differs from the ideal read voltage.

This changes the effective current generated by the crossbar and introduces a gain distortion into the analog MAC computation.

The error is dependent on the programmed conductance configuration and is therefore fundamentally different from random additive noise.

This distinction is important because an additive-noise model cannot accurately represent a conductance-dependent voltage-divider effect.

The implementation consequently evaluates the actual resistive network behavior through the corresponding circuit equations.

---

## The Fix

Per bitline `j`, one compile-time constant `α_j = 1 + R_s · Σ G_ij`. Applied to
each branch **before** the differential subtraction, the algebra collapses back
to the exact product:

```text
α_p·I_p − α_n·I_n = (G_p − G_n)ᵀ V
```

Exact to machine precision. One multiply per column, folded into the
block-scale multiply already in the datapath. No calibration data, no
read-back, no retraining.

### Compensation Mechanism

The proposed correction calculates the loading-gain coefficient from the programmed conductance distribution of each bitline.

The positive and negative branches of the differential ReRAM structure are treated independently because their conductance distributions and corresponding loading factors are different.

Each correction coefficient compensates for the deterministic attenuation introduced by the shared sensing resistor.

Applying the correction before differential subtraction is essential. Once the positive and negative branch currents are combined, their independent loading errors cannot be recovered through separate scalar corrections.

The method therefore requires independent branch sensing and separate correction of both differential paths.

The correction is based on nominal programmed conductances and is designed to remove the modeled shared-sense-resistor loading contribution. It does not imply cancellation of all other physical nonidealities, such as distributed wire resistance or conductance drift.

---

## Architecture

The accelerator combines low-precision weight representation, differential resistive-memory storage, analog crossbar computation and digital processing.

| | |
|---|---|
| Format | FP2-E1M0, levels `{0, ±0.5, ±1}`, E8M0 scale shared over `B = 32` |
| Cell | 2T2R differential pair; `w ∝ G_p − G_n` |
| States | `R_LRS` 542.8 Ω, `R_MID` 1099.8 Ω, `R_HRS` 218.6 kΩ (contrast 403) |
| Tile | `M` rows × `K` columns, `M = B`, fully weight-stationary |
| Readout | Passive shared sense resistor, `R_s = 20 Ω`, `V_read = 0.1 V` |
| Converters | 6-bit SAR, **two per column** — both bitlines sensed separately |
| Correction | One constant per bitline, applied before subtraction |

Two converters per column is a requirement of the method, not an
implementation choice: the two bitlines of a pair carry different `G_col` and
must be corrected independently.

`ARCHITECTURE.md` gives the full definition, including what is deliberately
out of scope.

### 1. FP2-E1M0 Weight Representation

The accelerator uses a low-precision block-floating-point representation in which weights within a block share a common exponent.

The FP2 representation provides the signed weight levels `{0, ±0.5, ±1}`, while the E8M0 exponent represents the shared scaling factor.

This organization reduces the weight representation overhead while introducing the block-to-tile mapping constraint addressed by the architecture.

### 2. Differential 2T2R ReRAM Cell

Each logical weight is represented using a pair of resistive-memory cells.

The positive and negative branches encode the sign and magnitude of the weight through their conductance difference:

`w ∝ G_p − G_n`

The differential structure allows signed weight representation using three physical resistance states per cell.

This mapping avoids decomposing each weight into several independent binary memory contributions.

### 3. Weight-Stationary Crossbar Organization

The crossbar is organized into `M × K` tiles.

Weights remain programmed within their corresponding tiles while input activation vectors are applied to the wordlines.

The resulting branch currents are accumulated along the bitlines and processed through the analog sensing circuitry.

The weight-stationary organization reduces the need to continuously move weights during repeated inference operations.

### 4. Analog Sensing and Conversion

The readout architecture uses passive shared sense resistors to sense the currents generated by the differential branches.

The two bitlines are independently sensed using separate SAR ADCs before their outputs are corrected and subtracted.

The correction coefficients compensate for the different loading characteristics of the positive and negative branches.

### 5. Digital Processing Interface

The digital processing subsystem provides the surrounding logic needed to interface with the analog crossbar architecture.

The RTL directory contains modules associated with FP2 packing and unpacking, processing-element organization, input patch streaming, partial-sum accumulation, and neural-network post-processing.

The digital processing logic and physical analog crossbar are modeled as separate architectural components.

---

## Methodology

Four levels, each validated against the one above:

| Level | Checked against | Worst disagreement |
|---|---|---|
| ngspice DC solve | — (reference) | — |
| Closed-form nodal model | ngspice, all 87,168 tiles | 3.41 × 10⁻⁷ % |
| Vectorised GPU solver | nodal model | < 10⁻¹² relative |
| End-to-end inference | vectorised solver | same code path |

Validation is exhaustive rather than sampled: every tile of every layer,
357 M MAC reads. The closed form needs no iteration, so it vectorises into one
matrix multiply per layer — the difference between minutes and weeks for a
full-test-set sweep.

### 1. SPICE Reference Modeling

ngspice is used as the reference for validating the electrical behavior of the modeled resistive crossbar.

The circuit representation includes the programmed cell conductances and shared-sense-resistor readout network.

DC operating-point solutions provide reference values for comparison against the analytical nodal model.

### 2. Closed-Form Nodal Analysis

The resistive-divider equations are evaluated using a closed-form nodal analysis implementation.

This provides a computationally efficient way of reproducing the circuit behavior without repeatedly solving every network using an iterative numerical procedure.

The analytical solution is compared against the ngspice reference across the evaluated tiles.

### 3. Vectorized GPU Computation

The validated mathematical model is implemented using vectorized operations to accelerate large-scale crossbar calculations.

The vectorized solver uses the same underlying circuit equations, allowing large batches of tile computations to be processed efficiently.

The objective is to retain numerical consistency with the validated nodal model while making full-network evaluation computationally practical.

### 4. End-to-End Neural-Network Evaluation

The validated crossbar computation is integrated into the neural-network inference path.

Convolution operations are evaluated through the resistive-divider model using tiled matrix computations.

This connects the circuit-level behavior of the memory array to the resulting neural-network inference accuracy.

Device variability, conductance drift, ADC resolution and wire parasitics are swept rather than fixed at a single point. Every model constant is a named,
overridable value at the top of the module that uses it, with its source in
the comment beside it.

### Nonideality Analysis

The framework separately evaluates several physical effects that influence analog crossbar computation.

**Device variability:** Examines changes in programmed conductance and their effect on differential weight representation.

**Conductance drift:** Investigates how time-dependent resistance changes affect the original compensation coefficients and evaluates recalibration.

**ADC resolution:** Examines the influence of converter quantization on the digital representation of analog crossbar outputs.

**Wire parasitics:** Evaluates distributed interconnect resistance and its impact on the effective voltage delivered across the crossbar.

**Hardware estimation:** Uses configurable models to investigate area, energy and delay trade-offs associated with crossbar dimensions and peripheral circuitry.

---

## RTL and Hardware Architecture

The `rtl/` directory contains the Verilog and SystemVerilog implementation of the digital peripheral architecture and associated testbenches.

The digital subsystem is designed around a processing-element tile organization that interfaces with a separately modeled analog ReRAM crossbar macro.

Its principal architectural components include:

- FP2 weight packing and unpacking.
- Processing-element tile organization.
- Input feature-map patch generation.
- Streaming activation delivery.
- Partial-sum accumulation and differential processing.
- Residual connection processing.
- Batch Normalization coefficient application.
- ReLU and output post-processing.
- AXI4-Lite configuration and control interfaces.
- AXI4-Stream activation input and output interfaces.

The processing-element tile provides the digital-side organization for loading weight information, distributing activation codes and accumulating the returned differential ADC values.

The input streaming engine converts incoming feature-map data into convolution patches suitable for processing by the crossbar tile array.

The post-processing logic supports the digital operations required after crossbar computation, including residual addition, activation and output requantization.

**Implementation boundary:** The physical analog ReRAM array, its conductance-dependent cell behavior, and analog sensing circuitry are not implemented as ordinary synthesizable RTL. They are represented through separate circuit and numerical models. The RTL describes the associated digital processing and interface architecture.

---

## SPICE and Device-Level Modeling

The `spice/` directory contains circuit simulation decks and device-model files used to examine ReRAM operation.

The device-level modeling supports investigation of programming behavior, conductance states and read-operation characteristics.

The Verilog-A compact model provides the device representation used in the circuit-level simulations.

The SPICE workflow supports the validation of the modeled resistive crossbar behavior and provides the reference against which the analytical circuit model is evaluated.

---

## Layout

The repository preserves the original file names and folder hierarchy. The root contains the simulation, inference, modeling, and experiment-control files; hardware-description files remain under `rtl/`; circuit/device files remain under `spice/`; and generated experimental artifacts remain under `results/`.

```text
.
├── README.md
├── ARCHITECTURE.md
├── LICENSE
├── .gitignore
├── requirements.txt
│
├── analog_eval.py
├── benchmark_resnet18.py
├── bn_baseline.py
├── calibration_sweep_with_switch.py
├── codesign_sweep.py
├── column_mac_kcl_only.py
├── column_mac_test.py
├── crossbar_array_test.py
├── crossbar_cli.py
├── dac_to_pwl.py
├── drift_summary.py
├── eval_fp32.py
├── format_sweep.py
├── golden_mac_reference.py
├── hw_model.py
├── index.html
├── make_memory_area.py
├── make_paper_figures_2026-11-27.py
├── neurosim_area_breakdown.py
├── neurosim_compare.py
├── ngspice_bridge.py
├── ngspice_full_sweep.py
├── qat_finetune_fp2.py
├── rlrs_tradeoff.py
├── server.py
├── topology_sweep.py
├── vonneumann_baseline.py
├── wire_mesh.py
├── wordline_ir.py
│
├── rerun_neurosim.sh
├── run_final_2026-11-24.sh
├── run_followup_2026-11-25.sh
├── run_gate_act4_2026-11-24.sh
├── run_overnight_2026-11-24.sh
├── run_readback_2026-11-26.sh
├── run_readout_refresh_2026-11-24.sh
├── run_sense_2026-11-24.sh
├── run_w5_2026-11-24.sh
├── run_w6_2026-11-24.sh
├── sync_results.sh
│
├── rtl/
│   ├── fp2_packer.v
│   ├── fp2_packer_dsp.v
│   ├── fp2_unpacker.v
│   ├── im2col_stream_engine.sv
│   ├── pe_tile.sv
│   ├── residual_post_proc.sv
│   ├── resnet18_reram_top.sv
│   ├── tb_accum.v
│   └── tb_unpacker.v
│
├── spice/
│   ├── Dir1.pwl
│   ├── Mag1_1.pwl
│   ├── dac_stimulus.txt
│   ├── rram_2stage_lowR_program.sp
│   ├── rram_2stage_lowdisturb_read.sp
│   ├── rram_2stage_program_compute.sp
│   ├── rram_2stage_strong_pulse.sp
│   ├── rram_2x2_crossbar.sp
│   ├── rram_2x2_crossbar_fixed.sp
│   └── rram_v_1_0_0_openvaf.va
│
└── results/
    ├── act_choice.txt
    ├── alpha_choice.txt
    ├── csv/       # Experimental sweep and inference CSV files
    ├── figures/   # PDF and PNG project figures
    ├── json/      # Hardware and quantization reports
    └── logs/      # Experiment and validation logs
```

### Key implementation files

| File | Role |
|---|---|
| `analog_eval.py` | Inference through the crossbar equations, including ADC, variability, drift, and loading-gain correction models. |
| `crossbar_array_test.py` | Differential crossbar reference solver and ngspice netlist generation. |
| `crossbar_cli.py` | Command-line crossbar evaluation and topology selection. |
| `ngspice_bridge.py` | Interface between Python evaluation and ngspice. |
| `ngspice_full_sweep.py` | Per-tile circuit validation with parallel and resumable execution. |
| `qat_finetune_fp2.py` | FP2 quantization-aware training with a straight-through estimator. |
| `benchmark_resnet18.py` | Layer-wise ResNet-18 crossbar benchmarking. |
| `hw_model.py` | Accelerator area, energy, and delay estimation. |
| `neurosim_compare.py` | Hardware-model comparison against NeuroSim. |
| `wordline_ir.py` | Distributed wordline/bitline resistance analysis. |
| `make_paper_figures_2026-11-27.py` | Generates figures from the stored experiment results. |

The `rtl/` directory contains the digital processing-element, packing/unpacking, streaming, post-processing, top-level integration, and testbench files. The physical analog ReRAM macro is modeled separately and is not represented as ordinary synthesizable RTL.

The `spice/` directory contains ReRAM device-model files, circuit decks, and PWL stimulus files.

The `results/` directory retains the original CSV measurements, PDF/PNG figures, JSON hardware reports, and execution logs.

---

## Requirements

Python 3.10+, PyTorch 2.0+, NumPy, Matplotlib. `ngspice` is needed only to
re-run the SPICE validation. A CUDA GPU is optional; the accuracy sweeps run on
CPU at roughly 20× the wall time.

```bash
pip install -r requirements.txt
```

### Execution Environment

The Python environment provides the numerical computation, neural-network evaluation and result-generation capabilities.

PyTorch is used for neural-network operations and the computational inference framework.

NumPy supports numerical processing and the associated analytical models.

Matplotlib is used to generate experimental plots and research figures.

ngspice is required for reproducing the circuit-level reference validation. GPU acceleration is optional because the numerical framework also supports CPU execution.

---

## Scope

Results are ResNet-18 on CIFAR-10 and CIFAR-100. Device parameters come from
SPICE calibration of a Verilog-A compact model, not fabricated silicon; the
structure of the argument does not depend on the particular values, but every
downstream number does.

Three bounds are measured and reported rather than omitted:

- **Wire parasitics.** Bitline metal leaves a 49.1% residual after correction.
  A per-column scalar cannot capture a distributed drop, so the claim is
  restricted to the shared-sense-resistor term.
- **Drift.** A constant computed once at manufacture decays; periodic
  recomputation from the drifted array holds accuracy flat.
- **Area denominators.** Density figures are array-level. At 2-bit weights the
  weight array is under 1% of a chip-level floorplan.

### Interpretation of Scope and Limitations

The results establish the behavior of the modeled architecture under the specified device and circuit assumptions.

The loading-gain correction specifically addresses the deterministic error introduced by the shared passive sense resistor.

It should not be interpreted as a universal correction for all sources of analog computation error.

Distributed wire resistance produces spatially varying voltage drops that require a more detailed interconnect model.

Conductance drift changes the device state over time and can invalidate correction coefficients calculated from the original programmed conductances.

Similarly, chip-level area and performance estimates must account for peripheral circuitry rather than considering the ReRAM cell array alone.

The use of a calibrated Verilog-A compact model provides a circuit-level basis for evaluating the proposed architecture, but does not constitute experimental validation on fabricated hardware.

---

## Project Objective

The overall objective is to investigate the relationship between low-precision neural-network computation and the physical behavior of resistive-memory-based processing architectures.

The work addresses the challenge of mapping block-floating-point weights onto differential ReRAM crossbars while maintaining numerical accuracy under passive analog sensing.

Through circuit-exact resistive-divider modeling, analytical nodal analysis, SPICE validation and per-bitline loading-gain compensation, the project studies how deterministic electrical effects influence neural-network inference.

The integration of Python-based numerical evaluation, circuit-level device modeling and a digital processing-element architecture provides a framework for exploring analog Compute-in-Memory accelerator design.

The project therefore connects **neural-network quantization, memory architecture, analog circuit modeling and digital hardware integration** within a unified research-oriented accelerator framework.

---

## License

MIT. See `LICENSE`.
