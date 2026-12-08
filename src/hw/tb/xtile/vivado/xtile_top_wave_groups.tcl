# Signal groups: {absolute HDL path, displayed radix}.
set ::xtile_wave_groups {
    {01 Clock and reset} {
        {/tb_xtile_top/clk bin}
        {/tb_xtile_top/rst_n bin}
    }
    {02 Test case and progress} {
        {/tb_xtile_top/tests unsigned}
        {/tb_xtile_top/checking bin}
        {/tb_xtile_top/classic_matrix bin}
        {/tb_xtile_top/extreme_values bin}
        {/tb_xtile_top/case_m unsigned}
        {/tb_xtile_top/case_n unsigned}
        {/tb_xtile_top/case_k unsigned}
        {/tb_xtile_top/case_at bin}
        {/tb_xtile_top/case_bt bin}
        {/tb_xtile_top/a_bytes unsigned}
        {/tb_xtile_top/bt_bytes unsigned}
        {/tb_xtile_top/c_bytes unsigned}
    }
    {03 CPU command and configuration} {
        {/tb_xtile_top/i_cfg_we bin}
        {/tb_xtile_top/i_cfg_data_in hex}
        {/tb_xtile_top/i_start bin}
        {/tb_xtile_top/i_a_base hex}
        {/tb_xtile_top/i_bt_base hex}
        {/tb_xtile_top/i_c_base hex}
        {/tb_xtile_top/o_busy bin}
        {/tb_xtile_top/o_done bin}
        {/tb_xtile_top/o_error bin}
    }
    {04 Decoded configuration} {
        {/tb_xtile_top/dut/w_cfg_written bin}
        {/tb_xtile_top/dut/w_cfg_a_type bin}
        {/tb_xtile_top/dut/w_cfg_b_type bin}
        {/tb_xtile_top/dut/w_cfg_tile_rows unsigned}
        {/tb_xtile_top/dut/w_cfg_tile_columns unsigned}
        {/tb_xtile_top/dut/w_cfg_m unsigned}
        {/tb_xtile_top/dut/w_cfg_n unsigned}
        {/tb_xtile_top/dut/w_cfg_k unsigned}
    }
    {05 Controller FSM and tile counters} {
        {/tb_xtile_top/dut/u_controller/r_state default}
        {/tb_xtile_top/dut/u_controller/w_state default}
        {/tb_xtile_top/dut/u_controller/w_start_accept bin}
        {/tb_xtile_top/dut/u_controller/r_tile_row_start unsigned}
        {/tb_xtile_top/dut/u_controller/r_tile_column_start unsigned}
        {/tb_xtile_top/dut/u_controller/r_k_start unsigned}
        {/tb_xtile_top/dut/u_controller/r_active_rows unsigned}
        {/tb_xtile_top/dut/u_controller/r_active_columns unsigned}
        {/tb_xtile_top/dut/u_controller/r_chunk_depth unsigned}
        {/tb_xtile_top/dut/u_controller/r_feed_cycle unsigned}
        {/tb_xtile_top/dut/u_controller/w_feed_cycles unsigned}
        {/tb_xtile_top/dut/u_controller/w_feed_last bin}
        {/tb_xtile_top/dut/u_controller/r_drain_cycle unsigned}
        {/tb_xtile_top/dut/u_controller/w_drain_cycles unsigned}
        {/tb_xtile_top/dut/u_controller/w_drain_last bin}
        {/tb_xtile_top/dut/u_controller/w_more_k bin}
        {/tb_xtile_top/dut/u_controller/w_more_tile_rows bin}
        {/tb_xtile_top/dut/u_controller/w_more_tile_columns bin}
        {/tb_xtile_top/dut/u_controller/w_cfg_shape_ok bin}
        {/tb_xtile_top/dut/u_controller/w_cfg_mode_ok bin}
        {/tb_xtile_top/dut/u_controller/w_cfg_alignment_ok bin}
        {/tb_xtile_top/dut/u_controller/w_cfg_buffer_ok bin}
        {/tb_xtile_top/dut/u_controller/w_cfg_limits_ok bin}
    }
    {06 Controller to DMA commands} {
        {/tb_xtile_top/dut/w_dma_cmd_valid bin}
        {/tb_xtile_top/dut/w_dma_cmd_ready bin}
        {/tb_xtile_top/dut/w_dma_cmd_address hex}
        {/tb_xtile_top/dut/w_dma_cmd_write bin}
        {/tb_xtile_top/dut/w_dma_cmd_size unsigned}
        {/tb_xtile_top/dut/w_dma_cmd_count unsigned}
        {/tb_xtile_top/dut/w_dma_cmd_rows unsigned}
        {/tb_xtile_top/dut/w_dma_cmd_buffer unsigned}
        {/tb_xtile_top/dut/w_dma_cmd_row_stride unsigned}
        {/tb_xtile_top/dut/w_dma_busy bin}
        {/tb_xtile_top/dut/w_dma_done bin}
        {/tb_xtile_top/dut/w_dma_error bin}
    }
    {07 DMA FSM and transfer datapath} {
        {/tb_xtile_top/dut/u_dma/r_state default}
        {/tb_xtile_top/dut/u_dma/w_state default}
        {/tb_xtile_top/dut/u_dma/r_address hex}
        {/tb_xtile_top/dut/u_dma/r_row_address hex}
        {/tb_xtile_top/dut/u_dma/r_rows_left unsigned}
        {/tb_xtile_top/dut/u_dma/r_transfers_left unsigned}
        {/tb_xtile_top/dut/u_dma/r_buffer_offset unsigned}
        {/tb_xtile_top/dut/u_dma/w_byte_lane unsigned}
        {/tb_xtile_top/dut/u_dma/w_transfer_bytes unsigned}
        {/tb_xtile_top/dut/u_dma/w_address_accept bin}
        {/tb_xtile_top/dut/u_dma/w_data_complete bin}
        {/tb_xtile_top/dut/u_dma/w_read_capture bin}
        {/tb_xtile_top/dut/u_dma/w_read_accept bin}
        {/tb_xtile_top/dut/u_dma/w_write_accept bin}
        {/tb_xtile_top/dut/u_dma/w_last_transfer bin}
        {/tb_xtile_top/dut/u_dma/r_read_data hex}
        {/tb_xtile_top/dut/u_dma/r_write_data hex}
    }
    {08 DMA buffer interface} {
        {/tb_xtile_top/dut/w_dma_buffer_select unsigned}
        {/tb_xtile_top/dut/w_dma_buffer_offset unsigned}
        {/tb_xtile_top/dut/w_dma_buffer_size unsigned}
        {/tb_xtile_top/dut/w_dma_read_valid bin}
        {/tb_xtile_top/dut/w_dma_read_ready bin}
        {/tb_xtile_top/dut/w_dma_read_data hex}
        {/tb_xtile_top/dut/w_dma_write_valid bin}
        {/tb_xtile_top/dut/w_dma_write_ready bin}
        {/tb_xtile_top/dut/w_dma_write_data hex}
    }
    {09 A buffer and array left boundary} {
        {/tb_xtile_top/dut/w_a_buf_load_valid bin}
        {/tb_xtile_top/dut/w_a_buf_load_ready bin}
        {/tb_xtile_top/dut/w_a_buf_operand_type bin}
        {/tb_xtile_top/dut/w_a_buf_lane_enable bin}
        {/tb_xtile_top/dut/w_a_buf_lane_offset unsigned}
        {/tb_xtile_top/dut/w_a_left dec}
        {/tb_xtile_top/dut/w_a_left_valid bin}
    }
    {10 BT buffer and array top boundary} {
        {/tb_xtile_top/dut/w_bt_buf_load_valid bin}
        {/tb_xtile_top/dut/w_bt_buf_load_ready bin}
        {/tb_xtile_top/dut/w_bt_buf_operand_type bin}
        {/tb_xtile_top/dut/w_bt_buf_lane_enable bin}
        {/tb_xtile_top/dut/w_bt_buf_lane_offset unsigned}
        {/tb_xtile_top/dut/w_b_top dec}
        {/tb_xtile_top/dut/w_b_top_valid bin}
    }
    {11 Array accumulators and C capture} {
        {/tb_xtile_top/dut/w_xtile_arr_clear_acc bin}
        {/tb_xtile_top/dut/w_xtile_arr_c_out dec}
        {/tb_xtile_top/dut/w_c_buf_capture bin}
        {/tb_xtile_top/dut/w_c_buf_tile_rows unsigned}
        {/tb_xtile_top/dut/w_c_buf_tile_columns unsigned}
        {/tb_xtile_top/dut/w_c_buf_output_type bin}
        {/tb_xtile_top/dut/w_c_buf_selected bin}
        {/tb_xtile_top/dut/w_c_buf_write_valid bin}
        {/tb_xtile_top/dut/w_c_buf_write_ready bin}
        {/tb_xtile_top/dut/w_c_buf_write_data hex}
    }
    {12 C buffer snapshot} {
        {/tb_xtile_top/dut/u_c_buffer/i_capture bin}
        {/tb_xtile_top/dut/u_c_buffer/i_tile_rows unsigned}
        {/tb_xtile_top/dut/u_c_buffer/i_tile_columns unsigned}
        {/tb_xtile_top/dut/u_c_buffer/i_output_type bin}
        {/tb_xtile_top/dut/u_c_buffer/w_capture_ok bin}
        {/tb_xtile_top/dut/u_c_buffer/w_capture_bytes unsigned}
        {/tb_xtile_top/dut/u_c_buffer/w_element_index unsigned}
        {/tb_xtile_top/dut/u_c_buffer/w_read_row unsigned}
        {/tb_xtile_top/dut/u_c_buffer/w_read_column unsigned}
        {/tb_xtile_top/dut/u_c_buffer/r_c_data dec}
        {/tb_xtile_top/dut/u_c_buffer/o_write_valid bin}
        {/tb_xtile_top/dut/u_c_buffer/i_write_ready bin}
        {/tb_xtile_top/dut/u_c_buffer/o_write_data hex}
    }
    {13 DMA AHB request and response} {
        {/tb_xtile_top/dma_HADDR hex}
        {/tb_xtile_top/dma_HTRANS bin}
        {/tb_xtile_top/dma_HWRITE bin}
        {/tb_xtile_top/dma_HSIZE unsigned}
        {/tb_xtile_top/dma_HBURST bin}
        {/tb_xtile_top/dma_HPROT bin}
        {/tb_xtile_top/dma_HMASTLOCK bin}
        {/tb_xtile_top/dma_HWDATA hex}
        {/tb_xtile_top/dma_HWSTRB hex}
        {/tb_xtile_top/dma_HRDATA hex}
        {/tb_xtile_top/dma_HREADY bin}
        {/tb_xtile_top/dma_HRESP bin}
    }
    {14 Arbiter ownership} {
        {/tb_xtile_top/arbiter/owner bin}
        {/tb_xtile_top/arbiter/r_owner bin}
        {/tb_xtile_top/arbiter/w_owner bin}
        {/tb_xtile_top/arbiter/data_pending bin}
    }
    {15 CPU side of arbiter} {
        {/tb_xtile_top/cpu_HADDR hex}
        {/tb_xtile_top/cpu_HTRANS bin}
        {/tb_xtile_top/cpu_HWRITE bin}
        {/tb_xtile_top/cpu_HSIZE unsigned}
        {/tb_xtile_top/cpu_HWDATA hex}
        {/tb_xtile_top/cpu_HWSTRB hex}
        {/tb_xtile_top/cpu_HRDATA hex}
        {/tb_xtile_top/cpu_HREADY bin}
        {/tb_xtile_top/cpu_HRESP bin}
    }
    {16 Shared AHB bus} {
        {/tb_xtile_top/HADDR hex}
        {/tb_xtile_top/HTRANS bin}
        {/tb_xtile_top/HWRITE bin}
        {/tb_xtile_top/HSIZE unsigned}
        {/tb_xtile_top/HBURST bin}
        {/tb_xtile_top/HPROT bin}
        {/tb_xtile_top/HMASTLOCK bin}
        {/tb_xtile_top/HWDATA hex}
        {/tb_xtile_top/HWSTRB hex}
        {/tb_xtile_top/HRDATA hex}
        {/tb_xtile_top/HREADY bin}
        {/tb_xtile_top/HRESP bin}
    }
    {17 RAM selection and response} {
        {/tb_xtile_top/HSELRam bin}
        {/tb_xtile_top/ram_active_d bin}
        {/tb_xtile_top/HREADYRam bin}
        {/tb_xtile_top/HRESPRam bin}
        {/tb_xtile_top/HREADRam hex}
    }
    {18 RAM internal address and control} {
        {/tb_xtile_top/ram/initTrans bin}
        {/tb_xtile_top/ram/memread bin}
        {/tb_xtile_top/ram/memwrite bin}
        {/tb_xtile_top/ram/memwriteD bin}
        {/tb_xtile_top/ram/HADDRD hex}
        {/tb_xtile_top/ram/RamAddr hex}
        {/tb_xtile_top/ram/DelayReady bin}
    }
    {19 Transfer and compute counters} {
        {/tb_xtile_top/dma_commands unsigned}
        {/tb_xtile_top/dma_reads unsigned}
        {/tb_xtile_top/dma_writes unsigned}
        {/tb_xtile_top/captures unsigned}
        {/tb_xtile_top/clears unsigned}
        {/tb_xtile_top/wait_clocks unsigned}
    }
}
