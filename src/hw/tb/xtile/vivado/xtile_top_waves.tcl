# Source this AFTER launching tb_xtile_top in Vivado/XSim.
# The project startup hook invokes this automatically before advancing time.
namespace eval ::xtile_wave {
    variable added 0
    variable missing {}
    variable root /tb_xtile_top
}

proc ::xtile_wave::mapped_path {path} {
    variable root
    set prefix /tb_xtile_top
    if {[string first $prefix $path] == 0} {
        return "$root[string range $path [string length $prefix] end]"
    }
    return $path
}

proc ::xtile_wave::objects {path} {
    # Used only for optional PE discovery, never to gate regular signal adding.
    # Evaluate native simulator commands in the global Tcl frame.
    set result {}
    catch {set result [uplevel #0 [list ::get_objects $path]]}
    return $result
}

proc ::xtile_wave::add_signal {group path radix {optional 1}} {
    variable added
    variable missing
    set path [::xtile_wave::mapped_path $path]
    # 'default' preserves the native display of SystemVerilog enum states.
    set command [list ::add_wave -into $group]
    if {$radix ne "default"} {lappend command -radix $radix}
    # Give add_wave the HDL path directly. Do not reject it based on a separate
    # get_objects lookup: that preflight caused the reported empty waveform.
    set attempts [list $path]
    set escaped [string map [list {[} {\[} {]} {\]}] $path]
    if {$escaped ne $path} {lappend attempts $escaped}
    set errors {}
    foreach candidate $attempts {
        set call [concat $command [list $candidate]]
        if {[catch {uplevel #0 $call} waves]} {
            lappend errors $waves
            continue
        }
        if {[llength $waves] == 0} {
            lappend errors "add_wave returned no wave objects"
            continue
        }
        if {[catch {uplevel #0 [list ::log_wave $candidate]} log_error]} {
            puts "XTILE waveform logging warning for $path: $log_error"
        }
        incr added [llength $waves]
        return
    }
    set detail [join $errors {; }]
    if {!$optional} {
        puts "XTILE waveform failure for $path: $detail"
        catch {puts "XTILE current HDL scope: [uplevel #0 {::current_scope}]"}
        catch {puts "XTILE available scopes: [uplevel #0 {::get_scopes -r /}]"}
        error "Unable to add required waveform $path. Native XSim error: $detail"
    }
    lappend missing "$path ($detail)"
}

proc ::xtile_wave::representative_pes {} {
    # Locate actual single_pe instances without assuming generate-block names.
    set scopes {}
    set pattern [::xtile_wave::mapped_path /tb_xtile_top/dut/u_xtile_array/*]
    catch {set scopes [uplevel #0 [list ::get_scopes -r $pattern]]}
    set candidates {}
    foreach scope $scopes {
        if {[llength [::xtile_wave::objects $scope/a_in]] &&
            [llength [::xtile_wave::objects $scope/b_in]] &&
            [llength [::xtile_wave::objects $scope/c_out]]} {
            lappend candidates $scope
        }
    }
    set candidates [lsort -dictionary -unique $candidates]
    if {[llength $candidates] == 0} {return}
    foreach scope [lsort -unique [list [lindex $candidates 0] [lindex $candidates end]]] {
        set group [add_wave_group "PE detail: $scope"]
        foreach name {a_in b_in a_out b_out c_out r_acc} {
            ::xtile_wave::add_signal $group $scope/$name dec
        }
        foreach name {a_valid_in b_valid_in a_valid_out b_valid_out clear_acc mac_en_1 mac_en_2 mac_en_3} {
            ::xtile_wave::add_signal $group $scope/$name bin
        }
        foreach name {r_product_hi r_product_lo r_product_sum} {
            ::xtile_wave::add_signal $group $scope/$name dec
        }
    }
}

set xtile_wave_script_dir [file dirname [file normalize [info script]]]
source [file join $xtile_wave_script_dir xtile_top_wave_groups.tcl]
set ::xtile_wave::added 0
set ::xtile_wave::missing {}
# Initialize the simulator at time zero before requesting HDL wave objects.
# At an already-running session, this only settles the current time slot.
::run 0ns
catch {::current_scope /}
set ::xtile_wave::root /tb_xtile_top
set xtile_top_scopes {}
catch {set xtile_top_scopes [::get_scopes *]}
foreach scope $xtile_top_scopes {
    if {[regexp {(^|/)(xil_defaultlib\.)?tb_xtile_top$} $scope]} {
        set ::xtile_wave::root $scope
        break
    }
}
puts "XTILE: building waveform groups under $::xtile_wave::root"
set xtile_wave_config [create_wave_config XTILE_grouped]
current_wave_config $xtile_wave_config
# The complete 8x8 INT64 result matrix is 4096 bits.
set_property DISPLAY_LIMIT 65536 $xtile_wave_config

foreach {label signals} $::xtile_wave_groups {
    set group [add_wave_group $label]
    foreach specification $signals {
        lassign $specification path radix
        set required [expr {$path in {
            /tb_xtile_top/clk /tb_xtile_top/rst_n
            /tb_xtile_top/i_start /tb_xtile_top/o_done /tb_xtile_top/o_error
        }}]
        ::xtile_wave::add_signal $group $path $radix [expr {!$required}]
    }
}
::xtile_wave::representative_pes

if {[info exists ::xtile_log_all_signals] && $::xtile_log_all_signals} {
    log_wave -r /
}
if {![info exists ::xtile_wave_output]} {
    set ::xtile_wave_output [file join [pwd] xtile_top_grouped.wcfg]
}
file mkdir [file dirname $::xtile_wave_output]
save_wave_config $::xtile_wave_output

set xtile_missing_file [file join [file dirname $::xtile_wave_output] wave_missing_signals.txt]
set xtile_missing_fd [open $xtile_missing_file w]
foreach name $::xtile_wave::missing {puts $xtile_missing_fd $name}
close $xtile_missing_fd
puts "XTILE: grouped $::xtile_wave::added signals; skipped [llength $::xtile_wave::missing] optional names."
puts "XTILE: wave configuration: $::xtile_wave_output"
puts "XTILE: skipped-name report: $xtile_missing_file"
