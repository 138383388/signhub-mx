# signhub-mx

SystemVerilog RTL for a HUB-MXFP4 (Microscaling, MX) activation compression / decoding / MAC-array datapath, together with a Synopsys Design Compiler hierarchical synthesis script, the resulting TSMC 28 nm synthesis reports, and the Python experiment code used for the software-side quantization / ablation studies.

Datapath (top level `MX_PE_ARRAY_TOP`):

```
activations (SRAM, 4bit x 32) → activation_decoder32 → PE_33 (32 x PE_tile2222 parallel dot products) → array encoder
```

## Repository layout

```
signhub-mx/
├── rtl/                                     # SystemVerilog sources
│   ├── top.sv                               # MX_PE_ARRAY_TOP (top level)
│   ├── decoder.sv                           # activation_decoder
│   ├── decoder44.sv                         # activation_decoder32
│   ├── PE_33.sv                             # PE_33
│   ├── PE_tile1.sv                          # PE_tlie1111
│   ├── PE_tile2.sv                          # PE_tile2222
│   ├── encoder22.sv                         # encoder_1122
│   └── encoder22_optimized.sv               # encoder_1122_2 (optimized variant)
├── reports/                                 # DC synthesis reports (TSMC 28nm, 0.69ns)
├── signhub_top_hierarchical_syn.tcl         # DC hierarchical synthesis script
├── Activation_Sign_Distribution/            # Python experiment code
├── Activation_Sign_Distribution_FFN_K/
├── LLM_HUB_Weight_ThreeWay/
├── SignHUB_Full_21_Finetuned_Ablation/
├── SignHUB_K_Sweep_BERT_ViT_BEiT_11Methods/
├── SignHUB_MX_LLM_Benchmark/
├── SignHUB_MX_TVLSI_Revision_M2XFP_FullModes_20261114/
├── SignHUB_MX_ablation_benchmark/
├── Transformer_MAC_Share/
├── Weight_Scale_Ablation/
└── Weight_Sign_Distribution/
```

## Python experiment code

Each top-level project folder contains the Python sources of one experiment. The `SignHUB_*` benchmark projects share an evolving `mxfp4_benchmark` package; each folder is the snapshot that produced the corresponding round of results, so the copies are intentionally kept separate.

| Folder | Contents |
|---|---|
| `Activation_Sign_Distribution/` | Activation same-sign statistics in 8-element groups, per operator / layer |
| `Activation_Sign_Distribution_FFN_K/` | FFN activation sign statistics for different group sizes `K` |
| `LLM_HUB_Weight_ThreeWay/` | Three-way HUB weight statistics for LLM checkpoints |
| `SignHUB_Full_21_Finetuned_Ablation/` | 21 fine-tuned encoder models, full ablation |
| `SignHUB_K_Sweep_BERT_ViT_BEiT_11Methods/` | Group-size `K` sweep on BERT / ViT / BEiT with 11 quantization methods |
| `SignHUB_MX_LLM_Benchmark/` | LLM weight-quantization benchmark (Qwen2.5-7B, Mistral-7B, GPT-J): PPL + downstream tasks |
| `SignHUB_MX_TVLSI_Revision_M2XFP_FullModes_20261114/` | Revision experiments: SignHUB full modes, 16-scheme matrix |
| `SignHUB_MX_ablation_benchmark/` | First-round ablation: GLUE + CIFAR-10, 11 schemes + fp32 |
| `Transformer_MAC_Share/` | Dense Transformer encoder MAC counting (FFN Linear 2 and P@V) |
| `Weight_Scale_Ablation/` | Weight-scale-only ablation (W4A16 / BF16) |
| `Weight_Sign_Distribution/` | Weight same-sign statistics in 8-element groups |

> Only Python source files (`.py`) are included in these folders. Experiment outputs — CSV / JSON / logs / figures / checkpoints — are intentionally not published here. Package metadata (`pyproject.toml`), requirements and YAML configs are also omitted; add the project's `src/` directory to `PYTHONPATH` (or supply your own packaging) when running the benchmark packages.

## rtl/ — RTL module descriptions

| File | Module | Function |
|---|---|---|
| `top.sv` | `MX_PE_ARRAY_TOP` | Top level. Wires together "activation decode → PE array → array encoding". `valid_a` gates activations into the decoder; `valid_w` must be aligned with the decoder output `valid_dec`. Weights are not registered at this level — the SRAM supplies them directly once activation decoding completes. |
| `decoder.sv` | `activation_decoder` | 8-element subgroup activation decoder. Takes 8 x 4-bit activations read from SRAM plus subgroup metadata (`00`: all non-negative, E2M2; `01`: all non-positive, E2M2; `10`: mixed signs, Top-1 extra mantissa bit = 0; `11`: mixed signs, Top-1 extra mantissa bit = 1) and outputs mantissa / exponent / sign. Single register stage: valid in at cycle C0, decoded result out at C1. |
| `decoder44.sv` | `activation_decoder32` | 32-element activation block decoder. Splits the 32 elements into 4 subgroups of 8, instantiates 4 `activation_decoder` units in parallel, and outputs the flattened 32-element decoded result. |
| `PE_33.sv` | `PE_33` | PE array (32 × `PE_tile2222` by default). Broadcasts the shared decoded activations to all PEs; each PE multiplies by its own independent 32-element weight vector and produces 32 parallel dot-product results. This module does not handle activation decoding, weight latency, large-block scaling, or final encoding — weights must already be aligned with the decoded activations. |
| `PE_tile1.sv` | `PE_tlie1111` | 8-element dot-product PE tile (adder tree, fixed N=8). Activation format 1.M2.HUB (4 bits), weight format 1.M1.HUB (3 bits). |
| `PE_tile2.sv` | `PE_tile2222` | 32-element PE tile. Activations are grouped into subgroups of 8. Weight decoding happens inside this module: many PEs reuse the same activation set while multiplying by different weights, so weight decoding is placed at the PE rather than in the shared decoder. |
| `encoder22.sv` | `encoder_1122` | Two-stage HUB-MXFP4 activation encoder (paper-oriented). Stage 1: Max → Scale → Normalize candidate generation; Stage 2: Sign mode → Top-1 → MUX → Pack. 2-cycle latency (valid_in at C0, inter-stage registers at C1, encoded outputs / valid_out at C2), throughput of one 32-element block per cycle. `scale_a`, `scale_w`, and `encoded_scale` are UNSIGNED E8M0 biased codes. |
| `encoder22_optimized.sv` | `encoder_1122_2` | Optimized variant of the above: exploits the leading-one property to replace the per-lane 18-bit variable shifter normalization with two 1-bit dynamic selectors per lane (only the first two bits below the leading one are selected). Same numerical contract as `encoder_1122`. |

> Note: during top-level synthesis only the modules instantiated by `MX_PE_ARRAY_TOP` are linked; `encoder22*` and `PE_tile1` are kept as reference / standalone units.

## reports/ — Synthesis report descriptions

All reports were produced by Design Compiler (O-2018.06-SP1) on `MX_PE_ARRAY_TOP` using the **TSMC 28nm HPC+** standard-cell library `tcbn28hpcplusbwp40p140tt1v25c_ccs.db`, clock period 2.0 ns (500 MHz), compiled with `compile_ultra -no_autoungroup` to preserve the RTL hierarchy.

| Report file | Contents |
|---|---|
| `*.mapped.timing.rpt` | `report_timing` (with transition / net / attribute details). Critical-path slack MET (≈ 0.00 ns) at the 2.0 ns constraint. |
| `*.mapped.area.rpt` | `report_area`, flat totals. Total cell area ≈ **116,408.88 µm²** (combinational ≈ 107,704.55; sequential ≈ 8,704.33; buf/inv ≈ 3,948.59; ≈ 165,325 cells). |
| `*.mapped.area_hier.rpt` | `report_area -hierarchy` — per-instance hierarchical area breakdown. |
| `*.mapped.power.rpt` | `report_power` totals: Dynamic ≈ **15.73 mW**, Cell Leakage ≈ **116.9 µW**. |
| `*.mapped.power_hier.rpt` | `report_power -hierarchy` — per-instance hierarchical power breakdown. |
| `*.mapped.hierarchy.rpt` | `report_hierarchy` — the design hierarchy retained after synthesis. |
| `*.mapped.reference_hier.rpt` | `report_reference -hierarchy` — cell reference list per module. |

## signhub_top_hierarchical_syn.tcl — how to run

Run on a Linux server (Design Compiler does not run on Windows):

```bash
dc_shell -f signhub_top_hierarchical_syn.tcl
```

Script flow: read `rtl/*.sv` → elaborate `MX_PE_ARRAY_TOP` → apply clock / I/O delay constraints → `compile_ultra -no_autoungroup` + `optimize_netlist -area` → write netlists (`.v / .ddc / .sdf / .spef / .sdc` into `syn_results/...`) and reports (into `syn_reports/...`).

**Paths and settings you MUST edit before running on your machine / server (near the top of the script):**

| Location | Current value | Change to |
|---|---|---|
| `set DESIGN_NAME` (L2) | `MX_PE_ARRAY_TOP` | Your top-level module name |
| `set CLK_PORT` (L14) | `clk` | The actual clock port name of the top level; if the top is pure combinational with no clk, switch to a virtual clock as commented |
| `set TECH_CORE_DIR` (L17) | `/home/design/tvlsi/TSMC_tech` | Directory on your server containing the TSMC 28 nm `.db` files |
| `set target_library` (L20) | `tcbn28hpcplusbwp40p140tt1v25c_ccs.db` | Match your library / process corner |
| `set link_library` (L21) | `* ${target_library} dw_foundation.sldb` | Must be able to find DesignWare's `dw_foundation.sldb` |
| `set RTL_SOURCE_FILES` (L24) | `glob /home/design/tvlsi/rtl/test11/*.sv` | **Absolute path to this repository's `rtl/` directory**, e.g. `glob /path/to/signhub-mx/rtl/*.sv` |
| `LOG_DIR / SUB_DIR` (L4-5) | `syn_log/test11_fenli` | Log output directory |
| `REPORTS_DIR / RESULTS_DIR` (L28-29) | `syn_reports/test11_fenli`, `syn_results/test11_fenli` | Report and netlist output directories |

**Tunable constraint parameters (change as needed):**

- `PERIOD = 2.0` — clock period in ns;
- `MAX_DELAY = 0.69` — only used as a suffix in report file names (matches the shipped timing report naming);
- `NO_UNGROUP = true` — keep RTL module boundaries during `compile_ultra`; set `false` to allow automatic ungrouping;
- `set_host_options -max_cores 8` — match your machine's core count.

The remaining settings (`set_max_area 0` area-first strategy, `set_dynamic_optimization` / `set_leakage_optimization` power optimization, `set_fix_hold`, automatic level shifters on clocks, etc.) are the intended synthesis strategy of this flow; leave them unchanged unless you have a specific reason.

## Requirements

- Synopsys Design Compiler (reports generated with O-2018.06-SP1)
- TSMC 28nm HPC+ standard-cell library (`.db`) + DesignWare `dw_foundation.sldb`
- RTL: SystemVerilog (`analyze -format sverilog`)

## License

Academic / course use (TVLSI project).
