# Name of top-level design
set DESIGN_NAME "MX_PE_ARRAY_TOP"

set LOG_DIR "syn_log"
set SUB_DIR "test11_fenli"

# 创建多级目录 syn_log/test22/
file mkdir "${LOG_DIR}/${SUB_DIR}"

# 输出完整运行日志到子目录
set_app_var sh_output_log_file "${LOG_DIR}/${SUB_DIR}/${DESIGN_NAME}.log"
# 如果你的顶层真实时钟端口不是 clk，请改这里
# 如果这个 wireonly top 是纯组合逻辑、没有 clk，脚本后面仍按原始脚本方式创建 virtual clock
set CLK_PORT "clk"

# Library Setup
set TECH_CORE_DIR "/home/design/tvlsi/TSMC_tech"
set search_path ". ${TECH_CORE_DIR}"

set target_library "tcbn28hpcplusbwp40p140tt1v25c_ccs.db"
set link_library "* ${target_library} dw_foundation.sldb"

# List of source files to read if reading from RTL
set RTL_SOURCE_FILES [glob /home/design/tvlsi/rtl/test11/*.sv]

# The following directories are created and used by DC scripts to direct the
# location of the output files
set REPORTS_DIR "syn_reports/test11_fenli"
set RESULTS_DIR "syn_results/test11_fenli"

file mkdir ${REPORTS_DIR}
file mkdir ${RESULTS_DIR}

# Read in the RTL design: read in either RTL source files
define_design_lib WORK -path ./work
analyze -format sverilog ${RTL_SOURCE_FILES}
elaborate ${DESIGN_NAME}

# Resolve design/modules references by linking design to logical libraries
link

# use multiple cores
set_host_options -max_cores 8

# constant used in constraints
set PERIOD 2.0
set INPUT_DELAY 0.0
set OUTPUT_DELAY 0.0
set CLOCK_LATENCY 0.0
set MIN_TO_DELAY 0.0
set MAX_DELAY 0.69

# Preserve all hierarchy (set to true when RTL is in development)
# [CHANGED] Preserve RTL module boundaries in compile_ultra.
set NO_UNGROUP true

# Configuration for DW02_mult
set_dp_smartgen_options -booth_radix8 true -sklansky_adder true

# Clock basics
# Set clk period
#create_clock -name "syn_clk" -period $PERIOD
create_clock -name "syn_clk" -period $PERIOD [get_ports clk]
# Set clk latency: time it takes for clk signal to get from source to FF sync pin.
set_clock_latency $CLOCK_LATENCY [get_clocks syn_clk]

# Grouping clk/inputs/outputs for better optimization
#group_path -name CLK -to clk
#group_path -name INPUTS -through [all_inputs]
#group_path -name OUTPUTS -to [all_outputs]

# Set I/O names
#set INPUTPORTS [remove_from_collection [all_inputs] [get_ports clk]]
#set OUTPUTPORTS [all_outputs]

# Set delay constraints on I/O boundaries
#set_input_delay -clock "syn_clk" -max $INPUT_DELAY $INPUTPORTS
#set_input_delay -clock "syn_clk" -min $MIN_TO_DELAY $INPUTPORTS
# Set I/O names
set INPUTPORTS [remove_from_collection [all_inputs] [get_ports clk]]
set OUTPUTPORTS [all_outputs]

# Set delay constraints on I/O boundaries
# input delay 不要包含 clk 本身
set_input_delay -clock "syn_clk" $INPUT_DELAY $INPUTPORTS

#set_output_delay -clock "syn_clk" -max $OUTPUT_DELAY $OUTPUTPORTS
#set_output_delay -clock "syn_clk" -min $MIN_TO_DELAY $OUTPUTPORTS
#set_output_delay -clock "syn_clk" $OUTPUT_DELAY [all_outputs]
#set_max_delay $MAX_DELAY -to [all_outputs]
set_output_delay -clock "syn_clk" $OUTPUT_DELAY $OUTPUTPORTS

# Minimize the area
set_max_area 0

# Power optimization
#saif_map -start
#read_saif -auto_map_names -input ./source/rtl_vcd.saif -instance_name rtl_tb/uut -verbose
# Enable both of the following settings for total power optimization
set_dynamic_optimization true
set_leakage_optimization true

# Prevent assignment statement in the Verilog netlist
set_fix_multiple_port_nets -all -buffer_constants

# Insert level-shifters on all clocks
set auto_insert_level_shifters_on_clocks all

# Write out all unconnected pins in Verilog netlist
set verilogout_show_unconnected_pins true

# Fix hold time violations on clock by slowing down data signals
set_fix_hold [get_clocks syn_clk]

# Compile
# [CHANGED] Suppress automatic hierarchy ungrouping; leave all other compile settings unchanged.
if {$NO_UNGROUP} {
    compile_ultra -no_autoungroup
} else {
    compile_ultra
}
optimize_netlist -area

# Write out design
write -format ddc -hierarchy -output ${RESULTS_DIR}/${DESIGN_NAME}.mapped.ddc
write -f verilog -hierarchy -output ${RESULTS_DIR}/${DESIGN_NAME}.mapped.v
write_parasitics -output ${RESULTS_DIR}/${DESIGN_NAME}.mapped.spef
write_sdf ${RESULTS_DIR}/${DESIGN_NAME}.mapped.sdf
write_sdc -nosplit ${RESULTS_DIR}/${DESIGN_NAME}.mapped.sdc

# Write reports (original reports preserved)
report_timing -transition_time -nets -attributes -nosplit > ${REPORTS_DIR}/${DESIGN_NAME}.${MAX_DELAY}.28nm.mapped.timing.rpt
report_area -nosplit > ${REPORTS_DIR}/${DESIGN_NAME}.${MAX_DELAY}.28nm.mapped.area.rpt
report_power -nosplit > ${REPORTS_DIR}/${DESIGN_NAME}.${MAX_DELAY}.28nm.mapped.power.rpt

# [ADDED] Per-instance hierarchical area/power breakdown
report_area -nosplit -hierarchy > ${REPORTS_DIR}/${DESIGN_NAME}.${MAX_DELAY}.28nm.mapped.area_hier.rpt
report_power -nosplit -hierarchy > ${REPORTS_DIR}/${DESIGN_NAME}.${MAX_DELAY}.28nm.mapped.power_hier.rpt

# [ADDED] Inspect the retained hierarchy and module references
report_hierarchy > ${REPORTS_DIR}/${DESIGN_NAME}.${MAX_DELAY}.28nm.mapped.hierarchy.rpt
report_reference -nosplit -hierarchy > ${REPORTS_DIR}/${DESIGN_NAME}.${MAX_DELAY}.28nm.mapped.reference_hier.rpt
