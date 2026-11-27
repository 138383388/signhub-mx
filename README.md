# signhub-mx

HUB-MXFP4（Microscaling, MX）激活压缩 / 解码 / 乘加阵列的 SystemVerilog RTL，以及基于 Synopsys Design Compiler 的 28 nm 分层综合脚本与综合报告。

数据通路（顶层 `MX_PE_ARRAY_TOP`）：

```
激活(SRAM, 4bit×32) → activation_decoder32 → PE_33(32 个 PE_tile2222 并行点积) → array encoder
```

## 目录结构

```
signhub-mx/
├── rtl/                                # SystemVerilog 源码
│   ├── top.sv                          # MX_PE_ARRAY_TOP（顶层）
│   ├── decoder.sv                      # activation_decoder
│   ├── decoder44.sv                    # activation_decoder32
│   ├── PE_33.sv                        # PE_33
│   ├── PE_tile1.sv                     # PE_tlie1111
│   ├── PE_tile2.sv                     # PE_tile2222
│   ├── encoder22.sv                    # encoder_1122
│   └── encoder22_optimized.sv          # encoder_1122_2（优化版）
├── reports/                            # DC 综合结果报告（TSMC 28nm, 0.69ns）
│   ├── MX_PE_ARRAY_TOP.0.69.28nm.mapped.timing.rpt
│   ├── MX_PE_ARRAY_TOP.0.69.28nm.mapped.area.rpt
│   ├── MX_PE_ARRAY_TOP.0.69.28nm.mapped.area_hier.rpt
│   ├── MX_PE_ARRAY_TOP.0.69.28nm.mapped.power.rpt
│   ├── MX_PE_ARRAY_TOP.0.69.28nm.mapped.power_hier.rpt
│   ├── MX_PE_ARRAY_TOP.0.69.28nm.mapped.hierarchy.rpt
│   └── MX_PE_ARRAY_TOP.0.69.28nm.mapped.reference_hier.rpt
└── signhub_top_hierarchical_syn.tcl    # DC 分层综合脚本
```

## rtl/ — RTL 模块说明

| 文件 | 模块名 | 功能 |
|---|---|---|
| `top.sv` | `MX_PE_ARRAY_TOP` | 顶层。串起「激活解码 → PE 阵列 → 阵列编码」数据通路；`valid_a` 控制激活进入解码器，`valid_w` 与解码输出 `valid_dec` 对齐；权重不在顶层寄存，由 SRAM 在激活解码完成时直接提供。 |
| `decoder.sv` | `activation_decoder` | 8 元素子组激活解码器。输入 SRAM 读出的 8 个 4-bit 激活 + 子组 metadata（`00`：全非负 E2M2；`01`：全非正 E2M2；`10`：混合符号、Top-1 额外尾数位 0；`11`：混合符号、Top-1 额外尾数位 1），输出尾数/指数/符号。一级寄存，C0 输入 C1 输出。 |
| `decoder44.sv` | `activation_decoder32` | 32 元素激活大块解码器。将 32 元素划分为 4 个 8 元素子组，例化 4 个 `activation_decoder` 并行解码，输出展平的 32 元素解码结果。 |
| `PE_33.sv` | `PE_33` | PE 阵列（默认 32 个 `PE_tile2222`）。把已解码的共享激活广播给所有 PE，每个 PE 乘自己独立的 32 元素权重，并行产生 32 个点积结果。本模块不负责解码 / 权重延迟 / 大块尺度 / 最终编码。 |
| `PE_tile1.sv` | `PE_tlie1111` | 8 元素点积 PE tile（N=8 加法树）。激活 1.M2.HUB（4 bit），权重 1.M1.HUB（3 bit）。 |
| `PE_tile2.sv` | `PE_tile2222` | 32 元素 PE tile。32 个激活按每 8 个一组分子组；权重解码在本模块内进行（多个 PE 复用同一套激活，各自乘不同权重）。 |
| `encoder22.sv` | `encoder_1122` | 两级 HUB-MXFP4 激活编码器（论文导向）。Stage 1：Max → Scale → 归一化候选生成；Stage 2：Sign mode → Top-1 → MUX → Pack。延迟 2 拍（C0 valid_in，C1 级间寄存，C2 输出），吞吐每拍 1 个 32 元素块；`scale_a` / `scale_w` / `encoded_scale` 为无符号 E8M0 偏移码。 |
| `encoder22_optimized.sv` | `encoder_1122_2` | 上述编码器的优化版：利用前导 1 性质，把每 lane 的 18-bit 变量移位器归一化改成每 lane 两个 1-bit 动态选择器（只取前导 1 之后的前两位），数值契约与 `encoder_1122` 相同。 |

> 注：顶层综合时只例化被 `MX_PE_ARRAY_TOP` 引用的模块；`encoder22*` 与 `PE_tile1` 可作为独立单元参考。

## reports/ — 综合报告说明

全部为 Design Compiler（O-2018.06-SP1）对 `MX_PE_ARRAY_TOP` 在 **TSMC 28nm HPC+** 标准单元库 `tcbn28hpcplusbwp40p140tt1v25c_ccs.db`（tt 0.9V/25C 对应工艺角）下的 mapped 结果，时钟 500 MHz（周期 2.0 ns），`compile_ultra -no_autoungroup` 保留层次。

| 报告文件 | 内容 |
|---|---|
| `*.mapped.timing.rpt` | `report_timing`（含 transition / net / attribute 信息）。关键路径 slack MET（≈0.00），满足 2.0 ns 约束。 |
| `*.mapped.area.rpt` | `report_area` 总面积。Total cell area ≈ **116,408.88 µm²**（组合 ≈107,704.55，时序 ≈8,704.33，buf/inv ≈3,948.59；cell 数 ≈165,325）。 |
| `*.mapped.area_hier.rpt` | `report_area -hierarchy`，按层次的面积分解。 |
| `*.mapped.power.rpt` | `report_power` 总功耗：Dynamic ≈ **15.73 mW**，Leakage ≈ **116.9 µW**。 |
| `*.mapped.power_hier.rpt` | `report_power -hierarchy`，按层次的功耗分解。 |
| `*.mapped.hierarchy.rpt` | `report_hierarchy`，检查综合后保留的设计层次。 |
| `*.mapped.reference_hier.rpt` | `report_reference -hierarchy`，各模块引用的单元清单。 |

## signhub_top_hierarchical_syn.tcl — 综合脚本使用说明

在 Linux 服务器上运行（DC 不支持 Windows）：

```bash
dc_shell -f signhub_top_hierarchical_syn.tcl
```

脚本流程：读入 `rtl/*.sv` → elaborate `MX_PE_ARRAY_TOP` → 设置时钟/IO 延迟约束 → `compile_ultra -no_autoungroup` + `optimize_netlist -area` → 输出 netlist（`.v/.ddc/.sdf/.spef/.sdc` 到 `syn_results/...`）与各类报告（到 `syn_reports/...`）。

**换机器 / 换目录运行时必须修改的路径与设置（脚本开头部分）：**

| 位置 | 当前值 | 需要改成 |
|---|---|---|
| `set DESIGN_NAME` (L2) | `MX_PE_ARRAY_TOP` | 你的顶层模块名 |
| `set CLK_PORT` (L14) | `clk` | 顶层真实时钟端口名；若顶层无 clk（纯组合），后面按 virtual clock 方式处理 |
| `set TECH_CORE_DIR` (L17) | `/home/design/tvlsi/TSMC_tech` | 你服务器上 TSMC 28nm 库 `.db` 文件所在目录 |
| `set target_library` (L20) | `tcbn28hpcplusbwp40p140tt1v25c_ccs.db` | 与你的库/工艺角一致 |
| `set link_library` (L21) | `* ${target_library} dw_foundation.sldb` | 需能找到 DesignWare 的 `dw_foundation.sldb` |
| `set RTL_SOURCE_FILES` (L24) | `glob /home/design/tvlsi/rtl/test11/*.sv` | **改成本仓库 `rtl/` 目录的绝对路径**，例如 `glob /path/to/signhub-mx/rtl/*.sv` |
| `LOG_DIR / SUB_DIR` (L4-5) | `syn_log/test11_fenli` | 日志输出目录 |
| `REPORTS_DIR / RESULTS_DIR` (L28-29) | `syn_reports/test11_fenli`、`syn_results/test11_fenli` | 报告与 netlist 输出目录 |

**可调的约束参数（一般按需改）：**

- `PERIOD = 2.0`（时钟周期，ns）；
- `MAX_DELAY = 0.69`（仅用于报告文件命名后缀，与 timing 报告对应）；
- `NO_UNGROUP = true`（保留 RTL 层次边界；改 `false` 则允许 `compile_ultra` 自动 ungroup）；
- `set_host_options -max_cores 8`（按机器核数调整）。

其余设置（`set_max_area 0` 面积优先、`set_dynamic_optimization` / `set_leakage_optimization` 功耗优化、`set_fix_hold`、clock 上自动插 level-shifter 等）为脚本预置策略，无特殊需要不必改动。

## 环境要求

- Synopsys Design Compiler（本报告版本：O-2018.06-SP1）
- TSMC 28nm HPC+ 标准单元库（`.db`）+ DesignWare `dw_foundation.sldb`
- RTL：SystemVerilog（`analyze -format sverilog`）

## License

学术 / 课程用途（TVLSI 项目）。
