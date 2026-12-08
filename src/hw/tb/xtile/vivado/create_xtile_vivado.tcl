# Create/reopen a simulation project using existing CV-Wally and XTILE files.
# Normally invoked by create_xtile_vivado.sh. No sources are copied or edited.
namespace eval ::xtile_project {}
proc ::xtile_project::env_or {name fallback} {
    if {[info exists ::env($name)] && $::env($name) ne ""} {return $::env($name)}
    return $fallback
}
proc ::xtile_project::positive_integer {name fallback} {
    set value [::xtile_project::env_or $name $fallback]
    if {![string is integer -strict $value] || $value < 1} {
        error "$name must be a positive integer (got '$value')"
    }
    return $value
}
proc ::xtile_project::add_source {fileset path} {
    if {[llength [get_files -quiet $path]] == 0} {
        add_files -norecurse -fileset $fileset [list $path]
    }
    set_property file_type SystemVerilog [get_files $path]
}

set script_dir [file dirname [file normalize [info script]]]
set cvw_root [file normalize [::xtile_project::env_or CVW_ROOT /home/randy/Documents/ACompArc/cvw]]
set rtl_dir [file normalize [::xtile_project::env_or XTILE_RTL_DIR [file join $script_dir .. .. .. xtile]]]
set tb_file [file normalize [::xtile_project::env_or XTILE_TB_FILE [file join $script_dir .. rtl tb_xtile_top.sv]]]
set project_name xtile_top_sim
set project_dir [file normalize [::xtile_project::env_or VIVADO_PROJECT_DIR [file join $script_dir obj_vivado_xtile_top]]]
set project_file [file join $project_dir ${project_name}.xpr]
set part [::xtile_project::env_or VIVADO_PART xc7z020clg400-1]
set launch [::xtile_project::env_or XTILE_LAUNCH_SIM 1]
set log_all [::xtile_project::env_or LOG_ALL_SIGNALS 0]
set sim_time [::xtile_project::env_or SIM_TIME all]
if {$launch ni {0 1} || $log_all ni {0 1}} {
    error "XTILE_LAUNCH_SIM and LOG_ALL_SIGNALS must be 0 or 1"
}
if {$sim_time ne "all" && ![regexp {^[0-9]+(\.[0-9]+)?(fs|ps|ns|us|ms|s)$} $sim_time]} {
    error "SIM_TIME must be 'all' or a duration such as 5us or 1000ns"
}

set input_width [::xtile_project::positive_integer INPUT_WIDTH 32]
set acc_width [::xtile_project::positive_integer ACC_WIDTH 64]
set chunk_k [::xtile_project::positive_integer CHUNK_K 8]
set count_width [::xtile_project::positive_integer COUNT_WIDTH 16]
set buffer_addr_width [::xtile_project::positive_integer BUFFER_ADDR_WIDTH 16]
set input_buffer_bytes [::xtile_project::positive_integer INPUT_BUFFER_BYTES [expr {8*$chunk_k*4}]]
set weight_buffer_bytes [::xtile_project::positive_integer WEIGHT_BUFFER_BYTES [expr {8*$chunk_k*4}]]
set output_buffer_bytes [::xtile_project::positive_integer OUTPUT_BUFFER_BYTES 512]
set ram_latency [::xtile_project::env_or RAM_LATENCY 2]
if {![string is integer -strict $ram_latency] || $ram_latency < 0 || $ram_latency > 255} {
    error "RAM_LATENCY must be an integer from 0 through 255"
}

set rtl_sources [list \
    [file join $cvw_root src cvw.sv] \
    [file join $cvw_root src generic flop flopen.sv] \
    [file join $cvw_root src generic flop flopenr.sv] \
    [file join $cvw_root src generic flop flopr.sv] \
    [file join $cvw_root src generic mux.sv] \
    [file join $cvw_root src generic mem ram1p1rwbe.sv] \
    [file join $cvw_root src uncore ram_ahb.sv]]
foreach name {
    single_pe.sv xtile_array.sv xtile_cfg_reg.sv xtile_controller.sv
    xtile_dma.sv xtile_operand_buffer.sv xtile_a_buffer.sv
    xtile_bt_buffer.sv xtile_c_buffer.sv xtile_top.sv xtile_ahb_arbiter.sv
} {
    lappend rtl_sources [file join $rtl_dir $name]
}
set shared_include [file join $cvw_root config shared]
foreach path [concat $rtl_sources [list $tb_file \
    [file join $shared_include BranchPredictorType.vh] \
    [file join $script_dir xtile_top_waves.tcl] \
    [file join $script_dir xtile_top_wave_groups.tcl] \
    [file join $script_dir xtile_top_grouped.wcfg]]] {
    if {![file readable $path]} {error "Missing source/support file: $path"}
}

# Reuse only this generated project. Do not close an unrelated open project.
set active [current_project -quiet]
if {[llength $active]} {
    if {[file normalize [get_property DIRECTORY $active]] ne $project_dir} {
        error "An unrelated project is open. Use the shell launcher in a separate Vivado process."
    }
} elseif {[file exists $project_file]} {
    open_project $project_file
} else {
    if {[llength [get_parts -quiet $part]] == 0} {
        error "FPGA part '$part' is not installed. Set VIVADO_PART to an installed part."
    }
    create_project $project_name $project_dir -part $part
}
set_property target_simulator XSim [current_project]
set_property simulator_language Mixed [current_project]
set_property target_language Verilog [current_project]

foreach path $rtl_sources {::xtile_project::add_source sources_1 $path}
::xtile_project::add_source sim_1 $tb_file
set_property top xtile_top [get_filesets sources_1]
set simset [get_filesets sim_1]
set_property top tb_xtile_top $simset
set_property top_lib xil_defaultlib $simset
foreach fs {sources_1 sim_1} {
    set_property include_dirs [list $shared_include $rtl_dir] [get_filesets $fs]
    # XSim must not compile the Verilator-specific DPI declarations.
    set_property verilog_define {} [get_filesets $fs]
}
set_property generic [list \
    INPUT_WIDTH=$input_width ACC_WIDTH=$acc_width CHUNK_K=$chunk_k \
    COUNT_WIDTH=$count_width BUFFER_ADDR_WIDTH=$buffer_addr_width \
    INPUT_BUFFER_BYTES=$input_buffer_bytes WEIGHT_BUFFER_BYTES=$weight_buffer_bytes \
    OUTPUT_BUFFER_BYTES=$output_buffer_bytes RAM_LATENCY=$ram_latency] $simset
set_property xsim.elaborate.debug_level all $simset

# Persist a startup script in the project. It works after reopening the .xpr
# without requiring the original shell environment to remain set.
file mkdir $project_dir
set startup_file [file join $project_dir xtile_top_xsim_startup.tcl]
set wave_output [file join $project_dir xtile_top_grouped.wcfg]
if {![file exists $wave_output]} {
    file copy [file join $script_dir xtile_top_grouped.wcfg] $wave_output
}
set fd [open $startup_file w]
puts $fd "# Generated by create_xtile_vivado.tcl"
puts $fd [list set ::xtile_wave_output $wave_output]
puts $fd [list set ::xtile_log_all_signals $log_all]
puts $fd [list source [file join $script_dir xtile_top_waves.tcl]]
puts $fd [list run $sim_time]
close $fd
set_property xsim.simulate.custom_tcl $startup_file $simset
set_property xsim.simulate.runtime $sim_time $simset
update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "XTILE project: $project_file"
puts "XTILE simulation top: tb_xtile_top"
puts "XTILE parameters: PE=$input_width ACC=$acc_width CHUNK_K=$chunk_k RAM_LATENCY=$ram_latency"
puts "XTILE wave configuration: $wave_output"
if {$launch} {
    launch_simulation -simset sim_1 -mode behavioral
} else {
    puts "Project created. Open the .xpr and select Run Behavioral Simulation."
}
