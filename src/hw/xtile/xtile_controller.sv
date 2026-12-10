module xtile_controller import cvw::*; #(
    parameter cvw_t P,

    parameter int ARRAY_ROWS = 8,
    parameter int ARRAY_COLUMNS = 8,
    parameter int CHUNK_K = 8,

    parameter int INPUT_WIDTH = 9,
    parameter int ACC_WIDTH = 32,
    parameter int MAC_LATENCY = 3,

    parameter int COUNT_WIDTH = 16, // FOR TOTAL ELEMENT PER ROW IN DMA TRANSFER
    parameter int BUFFER_ADDR_WIDTH = 16,

    // Must match the instantiated buffers and DMA.
    parameter int INPUT_BUFFER_BYTES = ARRAY_ROWS * CHUNK_K * 4,
    parameter int WEIGHT_BUFFER_BYTES = ARRAY_COLUMNS * CHUNK_K * 4,
    parameter int OUTPUT_BUFFER_BYTES = ARRAY_ROWS * ARRAY_COLUMNS * 8
)(
    input logic clk,
    input logic rst_n,

    // CPU execution control -> controller
    input logic i_start,

    // Pointer registers -> controller
    input logic [P.PA_BITS-1:0] i_a_base,
    input logic [P.PA_BITS-1:0] i_bt_base,
    input logic [P.PA_BITS-1:0] i_c_base,

    // Zero points supplied with the execution command
    input logic signed [31:0] i_a_zp,
    input logic signed [31:0] i_b_zp,
    // Saved zero points for operand correction
    output logic signed [31:0] o_a_zp,
    output logic signed [31:0] o_b_zp,

    // Controller -> CPU execution control
    output logic o_busy,
    output logic o_done,
    output logic o_error,

    // Configuration register -> controller
    input logic i_cfg_written,
    input logic i_cfg_a_type,
    input logic i_cfg_b_type,

    // Count-minus-one: 0–7 represents 1–8.
    input logic [2:0] i_cfg_tile_rows,
    input logic [2:0] i_cfg_tile_columns,

    // Actual matrix dimensions.
    input logic [9:0] i_cfg_m,
    input logic [9:0] i_cfg_n,
    input logic [9:0] i_cfg_k,

    // Controller -> DMA: command interface
    output logic o_dma_valid,
    input  logic i_dma_ready,

    output logic [P.PA_BITS-1:0] o_dma_address,
    output logic o_dma_write, // 0: RAM -> buffer, 1: buffer -> RAM
    output logic [2:0] o_dma_size,
    output logic [COUNT_WIDTH-1:0] o_dma_count, // Elements per row
    output logic [COUNT_WIDTH-1:0] o_dma_rows,
    output logic [1:0] o_dma_buffer, // 0: A, 1: BT, 2: C
    output logic [P.PA_BITS-1:0] o_dma_row_stride, // Bytes between row

    // DMA -> controller: status
    input logic i_dma_busy,
    input logic i_dma_done,
    input logic i_dma_error,

    // Controller -> A buffer
    output logic o_a_buf_operand_type,
    output logic o_a_buf_lane_enable [0:ARRAY_ROWS-1],
    output logic [BUFFER_ADDR_WIDTH-1:0] o_a_buf_lane_offset [0:ARRAY_ROWS-1],

    // Controller -> BT buffer
    output logic o_bt_buf_operand_type,
    output logic o_bt_buf_lane_enable [0:ARRAY_COLUMNS-1],
    output logic [BUFFER_ADDR_WIDTH-1:0] o_bt_buf_lane_offset [0:ARRAY_COLUMNS-1],

    // Controller -> C buffer
    output logic o_c_buf_capture,

    // Current active output-tile dimensions
    output logic [3:0] o_c_buf_tile_rows,
    output logic [3:0] o_c_buf_tile_columns,

    output logic o_c_buf_output_type, // 0: INT32, 1: INT64

    // Controller -> systolic array
    output logic o_xtile_arr_clear_acc,
    // Arithmetic overflow reported by any PE
    input logic i_xtile_arr_overflow
);


typedef enum logic [4:0] {
    S_IDLE,          // Wait for i_start
    S_CHECK,         // Validate captured configuration

    S_SETUP_TILE,    // Calculate active output-tile dimensions
    S_CLEAR_ACC,     // Clear accumulators for this output tile
    S_SETUP_CHUNK,   // Calculate current K-chunk depth and addresses

    S_LOAD_A,        // Present A-load command to DMA
    S_WAIT_A,        // Wait for A load completion
    S_LOAD_BT,       // Present BT-load command to DMA
    S_WAIT_BT,       // Wait for BT load completion

    S_FEED,          // Feed staggered operands from both buffers
    S_DRAIN,         // Wait for remaining MAC updates
    S_ADVANCE_K,     // Select next K chunk, or finish computation

    S_CAPTURE_C,     // Capture completed array results
    S_STORE_C,       // Present C-store command to DMA
    S_WAIT_C,        // Wait for C memory writes to complete

    S_ADVANCE_TILE,  // Select next output tile, or finish operation
    S_DONE,          // Report successful completion
    S_ERROR          // Report an error
} state_t;

state_t r_state;
state_t w_state;


logic unsigned [31:0] w_k_end;
logic w_more_k;

logic unsigned [31:0] w_tile_row_end;
logic unsigned [31:0] w_tile_column_end;

logic w_more_tile_rows;
logic w_more_tile_columns;

logic w_a_zp_ok;
logic w_b_zp_ok;
logic w_cfg_zp_ok;

logic signed [31:0] r_a_zp;
logic signed [31:0] r_b_zp;

// S. IDLE
// Accept input when i_start
// XTILE Configuration Register and Instruction Decoding 
logic w_start_accept;

// Captured configuration.
logic       r_cfg_written;
logic       r_cfg_a_type;
logic       r_cfg_b_type;
logic [2:0] r_cfg_tile_rows;
logic [2:0] r_cfg_tile_columns;
logic [9:0] r_cfg_m;
logic [9:0] r_cfg_n;
logic [9:0] r_cfg_k;

// Captured base addresses
logic [P.PA_BITS-1:0] r_a_base;
logic [P.PA_BITS-1:0] r_bt_base;
logic [P.PA_BITS-1:0] r_c_base;


// S.CHECK
// Decode count-minus-one into actual tile dimensions.
logic [3:0] w_cfg_rows;
logic [3:0] w_cfg_columns;

logic w_matrix_dims_ok;
logic w_tile_dims_ok;
logic w_cfg_shape_ok;

logic w_output_type;
logic w_a_width_ok;
logic w_bt_width_ok;
logic w_acc_width_ok;
logic w_bus_width_ok;
logic w_cfg_mode_ok;

logic w_a_alignment_ok;
logic w_bt_alignment_ok;
logic w_c_alignment_ok;
logic w_cfg_alignment_ok;

logic unsigned [31:0] w_check_rows;
logic unsigned [31:0] w_check_columns;
logic unsigned [31:0] w_check_depth;


logic unsigned [31:0] w_a_chunk_bytes;
logic unsigned [31:0] w_bt_chunk_bytes;
logic unsigned [31:0] w_c_tile_bytes;

logic w_cfg_buffer_ok;


logic w_a_pack64_ok;
logic w_bt_pack64_ok;


localparam int MAX_INTERFACE_WIDTH = (COUNT_WIDTH > BUFFER_ADDR_WIDTH) ? COUNT_WIDTH : BUFFER_ADDR_WIDTH;

localparam int LIMIT_CHECK_WIDTH = (MAX_INTERFACE_WIDTH < 32) ? 32 : MAX_INTERFACE_WIDTH + 1;

logic unsigned [LIMIT_CHECK_WIDTH-1:0] w_count_limit;
logic unsigned [LIMIT_CHECK_WIDTH-1:0] w_buffer_span;

logic w_count_width_ok;
logic w_buffer_offset_width_ok;
logic w_cfg_limits_ok;

// S.SETUP_TILE
// Positions within the complete matrices, measured in elements
logic unsigned [31:0] r_tile_row_start;
logic unsigned [31:0] r_tile_column_start;
logic unsigned [31:0] r_k_start;

// Actual active dimensions
logic [3:0] r_active_rows;
logic [3:0] r_active_columns;

logic unsigned [31:0] w_rows_remaining;
logic unsigned [31:0] w_columns_remaining;

logic [3:0] w_active_rows;
logic [3:0] w_active_columns;


// S.SETUP_CHUNK
logic unsigned [31:0] w_k_remaining;
logic unsigned [31:0] w_chunk_depth;
logic unsigned [31:0] r_chunk_depth;

logic [P.PA_BITS-1:0] w_a_chunk_address;
logic [P.PA_BITS-1:0] w_bt_chunk_address;
logic [P.PA_BITS-1:0] w_c_tile_address;

logic [2:0] w_a_size;
logic [2:0] w_bt_size;
logic [2:0] w_c_size;


// Byte calculation for stride
logic [P.PA_BITS-1:0] w_a_row_stride;
logic [P.PA_BITS-1:0] w_bt_row_stride;
logic [P.PA_BITS-1:0] w_c_row_stride;

logic [31:0] w_c_tile_row_bytes;
logic w_c_pack64_ok;


logic [31:0] w_a_strip_row_bytes;
logic [31:0] w_a_strip_bytes;

logic        w_a_strip_pack64_ok;
logic [2:0]  w_a_strip_dma_size;
logic [31:0] w_a_strip_dma_count;

logic w_a_reuse_ok;

logic r_a_reuse_en;
logic r_a_strip_valid;


logic [P.PA_BITS-1:0] w_a_strip_address;

// S.FEED

logic unsigned [31:0] r_feed_cycle;
logic unsigned [31:0] w_max_active_lanes;
logic unsigned [31:0] w_feed_cycles;

logic w_feed_last;

logic unsigned [31:0] w_min_active_lanes;
logic unsigned [31:0] w_drain_cycles;
logic unsigned [31:0] r_drain_cycle;

logic w_drain_last;


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_state <= S_IDLE;
    end else begin
        r_state <= w_state;
    end
end


always_comb begin
    w_state = r_state;

    case (r_state)
        S_IDLE: begin
            if (w_start_accept) begin
                w_state = S_CHECK;
            end
        end

        S_CHECK: begin
            // if (!w_cfg_shape_ok ||
            //     !w_cfg_mode_ok ||
            //     !w_cfg_alignment_ok ||
            //     !w_cfg_buffer_ok ||
            //     !w_cfg_limits_ok) begin

            //     w_state = S_ERROR;
            // end else begin
            //     w_state = S_SETUP_TILE;
            // end
            if (!w_cfg_shape_ok ||
                !w_cfg_mode_ok ||
                !w_cfg_alignment_ok ||
                !w_cfg_buffer_ok ||
                !w_cfg_limits_ok ||
                !w_cfg_zp_ok) begin

                w_state = S_ERROR;
            end else begin
                w_state = S_SETUP_TILE;
            end
        end

        S_SETUP_TILE: begin
            if ((w_active_rows == 4'd0) ||
                (w_active_columns == 4'd0)) begin

                w_state = S_ERROR;
            end else begin
                w_state = S_CLEAR_ACC;
            end
        end

        S_CLEAR_ACC: begin
            w_state = S_SETUP_CHUNK;
        end

        // S_SETUP_CHUNK: begin
        //     if (w_chunk_depth == 32'd0) begin
        //         w_state = S_ERROR;
        //     end else begin
        //         w_state = S_LOAD_A;
        //     end
        // end
        S_SETUP_CHUNK: begin
            if (w_chunk_depth == 32'd0) begin
                w_state = S_ERROR;

            end else if (r_a_reuse_en && r_a_strip_valid) begin
                // Required A data is already retained.
                // Load only this chunk's BT data.
                w_state = S_LOAD_BT;

            end else begin
                // Reuse enabled: load the full A strip.
                // Reuse disabled: load the current A chunk.
                w_state = S_LOAD_A;
            end
        end

        S_LOAD_A: begin
            if (o_dma_valid && i_dma_ready) begin
                w_state = S_WAIT_A;
            end
        end

        S_WAIT_A: begin
            if (i_dma_error) begin
                w_state = S_ERROR;
            end else if (i_dma_done) begin
                w_state = S_LOAD_BT;
            end
            // Otherwise, remain in S_WAIT_A
        end

        S_LOAD_BT: begin
            if (o_dma_valid && i_dma_ready) begin
                w_state = S_WAIT_BT;
            end
        end

        S_WAIT_BT: begin
            if (i_dma_error) begin
                w_state = S_ERROR;
            end else if (i_dma_done) begin
                w_state = S_FEED;
            end
            // Otherwise, remain in S_WAIT_BT
        end

        S_FEED: begin
            if (w_feed_last) begin
                w_state = S_DRAIN;
            end
        end

        S_DRAIN: begin
            if (w_drain_last) begin
                w_state = S_ADVANCE_K;
            end
        end

        // S_ADVANCE_K: begin
        //     if (w_more_k) begin
        //         w_state = S_SETUP_CHUNK;
        //     end else begin
        //         w_state = S_CAPTURE_C;
        //     end
        // end
        S_ADVANCE_K: begin
            if (i_xtile_arr_overflow) begin
                w_state = S_ERROR;
            end else if (w_more_k) begin
                w_state = S_SETUP_CHUNK;
            end else begin
                w_state = S_CAPTURE_C;
            end
        end

        // S_CAPTURE_C: begin
        //     w_state = S_STORE_C;
        // end
        S_CAPTURE_C: begin
            if (i_xtile_arr_overflow) begin
                w_state = S_ERROR;
            end else begin
                w_state = S_STORE_C;
            end
        end

        // S_STORE_C: begin
        //     if (o_dma_valid && i_dma_ready) begin
        //         w_state = S_WAIT_C;
        //     end
        // end
        S_STORE_C: begin
            if (i_xtile_arr_overflow) begin
                w_state = S_ERROR;
            end else if (o_dma_valid && i_dma_ready) begin
                w_state = S_WAIT_C;
            end
        end

        S_WAIT_C: begin
            if (i_dma_error) begin
                w_state = S_ERROR;
            end else if (i_dma_done) begin
                w_state = S_ADVANCE_TILE;
            end
            // Otherwise, remain in S_WAIT_C.
        end

        S_ADVANCE_TILE: begin
            if (w_more_tile_columns || w_more_tile_rows) begin
                w_state = S_SETUP_TILE;
            end else begin
                w_state = S_DONE;
            end
        end

        S_DONE: begin
            w_state = S_IDLE;
        end

        S_ERROR: begin
            w_state = S_IDLE;
        end

        default: begin
            w_state = S_ERROR;
        end

    endcase
end

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_a_zp <= 32'sd0;
        r_b_zp <= 32'sd0;
    end else if ((r_state == S_IDLE) && i_start) begin
        r_a_zp <= i_a_zp;
        r_b_zp <= i_b_zp;
    end
end

assign o_a_zp = r_a_zp;
assign o_b_zp = r_b_zp;


// S.IDLE 

// Accept a start only while idle and outside reset
assign w_start_accept = rst_n && (r_state == S_IDLE) && i_start;

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_cfg_written      <= 1'b0;
        r_cfg_a_type       <= 1'b0;
        r_cfg_b_type       <= 1'b0;
        r_cfg_tile_rows    <= '0;
        r_cfg_tile_columns <= '0;
        r_cfg_m            <= '0;
        r_cfg_n            <= '0;
        r_cfg_k            <= '0;

        r_a_base           <= '0;
        r_bt_base          <= '0;
        r_c_base           <= '0;
    end else begin
        if (w_start_accept) begin
            r_cfg_written      <= i_cfg_written;
            r_cfg_a_type       <= i_cfg_a_type;
            r_cfg_b_type       <= i_cfg_b_type;
            r_cfg_tile_rows    <= i_cfg_tile_rows;
            r_cfg_tile_columns <= i_cfg_tile_columns;
            r_cfg_m            <= i_cfg_m;
            r_cfg_n            <= i_cfg_n;
            r_cfg_k            <= i_cfg_k;

            r_a_base           <= i_a_base;
            r_bt_base          <= i_bt_base;
            r_c_base           <= i_c_base;
        end
    end
end


// S.CHECK


assign w_cfg_rows = {1'b0, r_cfg_tile_rows} + 4'd1;
assign w_cfg_columns = {1'b0, r_cfg_tile_columns} + 4'd1;

// M, N, and K are stored as actual counts.
// This implementation requires nonzero dimensions.
assign w_matrix_dims_ok = (r_cfg_m != 10'd0) &&
                          (r_cfg_n != 10'd0) &&
                          (r_cfg_k != 10'd0);

// Requested tile must fit the physical array.
assign w_tile_dims_ok = (32'(w_cfg_rows) <= ARRAY_ROWS) &&
                        (32'(w_cfg_columns) <= ARRAY_COLUMNS);


// check nonzero dimension of matrix, active tile is fit, and configuration register is ready
assign w_cfg_shape_ok = r_cfg_written &&
                        w_matrix_dims_ok &&
                        w_tile_dims_ok;



// Both INT8 -> INT32 output
// Either INT32 -> INT64 output
assign w_output_type = r_cfg_a_type | r_cfg_b_type;

// Both operand ports use INPUT_WIDTH
assign w_a_width_ok = r_cfg_a_type ? (INPUT_WIDTH >= 32) : 
                                     (INPUT_WIDTH >= 8);

assign w_bt_width_ok = r_cfg_b_type ? (INPUT_WIDTH >= 32) : 
                                      (INPUT_WIDTH >= 8);

// Accumulator must support the selected output format
assign w_acc_width_ok = w_output_type ? (ACC_WIDTH >= 64) : 
                                        (ACC_WIDTH >= 32);

// Current DMA/buffers support 32-bit and 64-bit buses
// INT64 uses one eight-byte transfer, requiring a 64-bit bus
// Current CV-Wally wiring assumes AHBW equals XLEN
assign w_bus_width_ok = ((P.AHBW == 32) || (P.AHBW == 64)) &&
                        (P.AHBW == P.XLEN) &&
                        (!w_output_type || (P.AHBW >= 64));

// Check bus width for AHB, PE, and Accumulator
assign w_cfg_mode_ok =  w_a_width_ok &&
                        w_bt_width_ok &&
                        w_acc_width_ok &&
                        w_bus_width_ok;



// INT8 has no additional alignment requirement, so we can check from the type
// For input A and BT, input type is only INT8 and INT32, so check lowest 2 bits = 0 to check multiplication of 4 (per 4 bytes each element)
assign w_a_alignment_ok = !r_cfg_a_type || (r_a_base[1:0] == 2'b00);

assign w_bt_alignment_ok = !r_cfg_b_type || (r_bt_base[1:0] == 2'b00);

// Output is always INT32 or INT64
assign w_c_alignment_ok = w_output_type ? (r_c_base[2:0] == 3'b000) : 
                                          (r_c_base[1:0] == 2'b00);

assign w_cfg_alignment_ok = w_a_alignment_ok &&
                            w_bt_alignment_ok &&
                            w_c_alignment_ok;


// The matrix can be smaller than the configured output tile
assign w_check_rows = (32'(r_cfg_m) < 32'(w_cfg_rows)) ? 32'(r_cfg_m) : 
                                                         32'(w_cfg_rows);

assign w_check_columns = (32'(r_cfg_n) < 32'(w_cfg_columns)) ? 32'(r_cfg_n) : 
                                                               32'(w_cfg_columns);

// K can be smaller than the maximum chunk depth
assign w_check_depth = (32'(r_cfg_k) < 32'(CHUNK_K)) ? 32'(r_cfg_k) : 
                                                       32'(CHUNK_K);


// Calculating total require bytes = active PE x Depth x Per element Bytes

// // A chunk: active rows × chunk depth × A element bytes
// assign w_a_chunk_bytes = (w_check_rows * w_check_depth) << (r_cfg_a_type ? 2 : 0);

// // BT chunk: active columns × chunk depth × BT element bytes.
// assign w_bt_chunk_bytes = (w_check_columns * w_check_depth) << (r_cfg_b_type ? 2 : 0);


// Number of bytes in one chunk row
// Native size: INT8 = 0, INT32 = 2
assign w_a_chunk_bytes = r_chunk_depth << w_a_size;
assign w_bt_chunk_bytes = r_chunk_depth << w_bt_size;

// Every transferred row must start at an 8-byte-aligned address
// For a single row, the row stride is unused
assign w_a_pack64_ok =  (P.AHBW == 64) &&
                        (w_a_chunk_bytes != 32'd0) &&
                        (w_a_chunk_bytes[2:0] == 3'b000) &&
                        (w_a_chunk_address[2:0] == 3'b000) &&
                        ((r_active_rows == 4'd1) ||
                        (w_a_row_stride[2:0] == 3'b000));

assign w_bt_pack64_ok = (P.AHBW == 64) &&
                        (w_bt_chunk_bytes != 32'd0) &&
                        (w_bt_chunk_bytes[2:0] == 3'b000) &&
                        (w_bt_chunk_address[2:0] == 3'b000) &&
                        ((r_active_columns == 4'd1) ||
                        (w_bt_row_stride[2:0] == 3'b000));

// C tile: active rows × active columns × output element bytes
assign w_c_tile_bytes = (w_check_rows * w_check_columns) << (w_output_type ? 3 : 2);

assign w_cfg_buffer_ok =(CHUNK_K > 0) &&
                        (w_a_chunk_bytes  <= INPUT_BUFFER_BYTES) &&
                        (w_bt_chunk_bytes <= WEIGHT_BUFFER_BYTES) &&
                        (w_c_tile_bytes   <= OUTPUT_BUFFER_BYTES);



// Counts range from 0 through count_limit - 1
assign w_count_limit = LIMIT_CHECK_WIDTH'(1'b1) << COUNT_WIDTH;

// Number of byte locations addressable by the buffer offset
assign w_buffer_span = LIMIT_CHECK_WIDTH'(1'b1) << BUFFER_ADDR_WIDTH;


assign w_count_width_ok =   (LIMIT_CHECK_WIDTH'(w_check_rows) < w_count_limit) &&
                            (LIMIT_CHECK_WIDTH'(w_check_columns) < w_count_limit) &&
                            (LIMIT_CHECK_WIDTH'(w_check_depth)   < w_count_limit);

assign w_buffer_offset_width_ok =   (LIMIT_CHECK_WIDTH'(w_a_chunk_bytes)  <= w_buffer_span) &&
                                    (LIMIT_CHECK_WIDTH'(w_bt_chunk_bytes) <= w_buffer_span) &&
                                    (LIMIT_CHECK_WIDTH'(w_c_tile_bytes)   <= w_buffer_span);

assign w_cfg_limits_ok = w_count_width_ok &&
                         w_buffer_offset_width_ok;


// S.SETUP_TILE


assign w_rows_remaining = (r_tile_row_start < 32'(r_cfg_m)) ? 
                          32'(r_cfg_m) - r_tile_row_start : 
                          32'd0;

assign w_columns_remaining = (r_tile_column_start < 32'(r_cfg_n)) ? 
                             32'(r_cfg_n) - r_tile_column_start : 
                             32'd0;

assign w_active_rows = (w_rows_remaining < 32'(w_cfg_rows)) ? 
                        4'(w_rows_remaining) : 
                        w_cfg_rows;

assign w_active_columns = (w_columns_remaining < 32'(w_cfg_columns)) ? 
                           4'(w_columns_remaining) : 
                           w_cfg_columns;


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_tile_row_start    <= '0;
        r_tile_column_start <= '0;
        r_k_start           <= '0;
        r_active_rows       <= '0;
        r_active_columns    <= '0;
    end else if (w_start_accept) begin
        r_tile_row_start    <= '0;
        r_tile_column_start <= '0;
        r_k_start           <= '0;
        r_active_rows       <= '0;
        r_active_columns    <= '0;
    end else begin
        case (r_state)
            S_SETUP_TILE: begin
                r_active_rows    <= w_active_rows;
                r_active_columns <= w_active_columns;

                // Each new output tile starts at K position zero.
                r_k_start <= '0;
            end

            S_ADVANCE_K: begin
                if (w_more_k) begin
                    r_k_start <= w_k_end;
                end
            end
            S_ADVANCE_TILE: begin
                if (w_more_tile_columns) begin
                    // Move right. Keep the current row start
                    r_tile_column_start <= w_tile_column_end;
                end else if (w_more_tile_rows) begin
                    // Move down and return to the first output column
                    r_tile_row_start    <= w_tile_row_end;
                    r_tile_column_start <= '0;
                end
            end

            default: begin
                // Keep the working registers unchanged.
            end
        endcase
    end
end

assign o_c_buf_tile_rows    = r_active_rows;
assign o_c_buf_tile_columns = r_active_columns;
assign o_c_buf_output_type  = w_output_type;


// S.CLEAR_ACC

assign o_xtile_arr_clear_acc = rst_n && (r_state == S_CLEAR_ACC);


// S.SETUP_CHUNK


assign w_k_remaining = (r_k_start < 32'(r_cfg_k)) ? 32'(r_cfg_k) - r_k_start : 
                                                    32'd0;

assign w_chunk_depth = (w_k_remaining < 32'(CHUNK_K)) ? w_k_remaining : 
                                                        32'(CHUNK_K);


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_chunk_depth <= '0;
    end else begin
        if (w_start_accept) begin
            r_chunk_depth <= '0;
        end else if (r_state == S_SETUP_CHUNK) begin
            r_chunk_depth <= w_chunk_depth;
        end
    end
end


// Encoding is log2(bytes per element)
assign w_a_size  = r_cfg_a_type ? 3'd2 : 3'd0;
assign w_bt_size = r_cfg_b_type ? 3'd2 : 3'd0;
assign w_c_size  = w_output_type ? 3'd3 : 3'd2;





// K Chunk address calculation

// A_base + (output row start × K + K start) × A element bytes
assign w_a_chunk_address = r_a_base +
                            (((P.PA_BITS'(r_tile_row_start) * P.PA_BITS'(r_cfg_k)) +
                            P.PA_BITS'(r_k_start)) << w_a_size);

// BT_base + (output column start × K + K start) × BT element bytes
assign w_bt_chunk_address = r_bt_base +
                            (((P.PA_BITS'(r_tile_column_start) * P.PA_BITS'(r_cfg_k)) +
                            P.PA_BITS'(r_k_start)) << w_bt_size);

// C_base + (output row start × N + output column start) × C bytes
assign w_c_tile_address = r_c_base +
                        (((P.PA_BITS'(r_tile_row_start) * P.PA_BITS'(r_cfg_n)) +
                        P.PA_BITS'(r_tile_column_start)) << w_c_size);




assign w_a_row_stride = P.PA_BITS'(r_cfg_k) << w_a_size;

assign w_bt_row_stride = P.PA_BITS'(r_cfg_k) << w_bt_size;

assign w_c_row_stride = P.PA_BITS'(r_cfg_n) << w_c_size;


// Bytes occupied by one active C-tile row.
assign w_c_tile_row_bytes = 32'(r_active_columns) << w_c_size;

// Pack two INT32 results when every transferred row supports it.
assign w_c_pack64_ok =  (P.AHBW == 64) &&
                        (w_c_size == 3'd2) &&
                        (w_c_tile_row_bytes != 32'd0) &&
                        (w_c_tile_row_bytes[2:0] == 3'b000) &&
                        (w_c_tile_address[2:0] == 3'b000) &&
                        ((r_active_rows == 4'd1) ||
                        (w_c_row_stride[2:0] == 3'b000));


// Full K row, rather than one K chunk.
assign w_a_strip_row_bytes = 32'(r_cfg_k) << w_a_size;

assign w_a_strip_bytes = 32'(r_active_rows) * w_a_strip_row_bytes;

// A row stride currently equals K * element_bytes.
// With an eight-byte-multiple row length, all row starts
// have the same alignment as the A base.
assign w_a_strip_pack64_ok = (P.AHBW == 64) &&
                            (w_a_strip_row_bytes != 32'd0) &&
                            (w_a_strip_row_bytes[2:0] == 3'b000) &&
                            (r_a_base[2:0] == 3'b000);

assign w_a_strip_dma_size = w_a_strip_pack64_ok ? 3'd3 : w_a_size;

assign w_a_strip_dma_count = w_a_strip_pack64_ok ? (w_a_strip_row_bytes >> 3) : 32'(r_cfg_k);

// Reuse the existing widened count limit and buffer span.
assign w_a_reuse_ok = (r_active_rows != 4'd0) &&
                    (r_cfg_k != 10'd0) &&
                    (LIMIT_CHECK_WIDTH'(w_a_strip_bytes) <= LIMIT_CHECK_WIDTH'(INPUT_BUFFER_BYTES)) &&
                    (LIMIT_CHECK_WIDTH'(w_a_strip_bytes) <= w_buffer_span) &&
                    (LIMIT_CHECK_WIDTH'(w_a_strip_dma_count) < w_count_limit) &&
                    (LIMIT_CHECK_WIDTH'(r_active_rows) < w_count_limit);


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_a_reuse_en    <= 1'b0;
        r_a_strip_valid <= 1'b0;

    end else if (w_start_accept) begin
        // A new RUN must load its own A data.
        r_a_reuse_en    <= 1'b0;
        r_a_strip_valid <= 1'b0;

    end else if ((r_state == S_DONE) ||
                 (r_state == S_ERROR)) begin
        r_a_reuse_en    <= 1'b0;
        r_a_strip_valid <= 1'b0;

    end else begin
        // Active rows were registered in S_SETUP_TILE.
        // They are available when S_CLEAR_ACC is reached.
        if (r_state == S_CLEAR_ACC) begin
            r_a_reuse_en <= w_a_reuse_ok;
        end

        if ((r_state == S_ADVANCE_TILE) &&
            !w_more_tile_columns) begin
            // Finished this C-row group.
            // The next group needs different A rows.
            r_a_reuse_en    <= 1'b0;
            r_a_strip_valid <= 1'b0;

        end else if ((r_state == S_WAIT_A) &&
                     r_a_reuse_en &&
                     i_dma_done &&
                     !i_dma_error) begin
            // The A-strip load completed successfully.
            r_a_strip_valid <= 1'b1;
        end
    end
end


// Remove the current K-chunk offset to obtain the row-strip start.
assign w_a_strip_address = w_a_chunk_address - (P.PA_BITS'(r_k_start) << w_a_size);


// DMA load for S.LOAD_A and S.LOAD_BT
always_comb begin
    // Defaults: no command
    o_dma_valid      = 1'b0;
    o_dma_address    = '0;
    o_dma_write      = 1'b0;
    o_dma_size       = '0;
    o_dma_count      = '0;
    o_dma_rows       = '0;
    o_dma_buffer     = '0;
    o_dma_row_stride = '0;

    if (rst_n) begin
        case (r_state)
            // S_LOAD_A: begin
            //     o_dma_valid      = 1'b1;
            //     o_dma_address    = w_a_chunk_address;
            //     o_dma_write      = 1'b0; // RAM -> buffer
            //     // o_dma_size       = w_a_size;
            //     // o_dma_count      = COUNT_WIDTH'(r_chunk_depth);
            //     o_dma_size = w_a_pack64_ok ? 3'd3 : w_a_size;
            //     o_dma_count = w_a_pack64_ok ? COUNT_WIDTH'(w_a_chunk_bytes >> 3) : COUNT_WIDTH'(r_chunk_depth);
                
            //     o_dma_rows       = COUNT_WIDTH'(r_active_rows);
            //     o_dma_buffer     = 2'd0; // A buffer
            //     o_dma_row_stride = w_a_row_stride;
            // end
            S_LOAD_A: begin
                o_dma_valid      = 1'b1;
                o_dma_write      = 1'b0;
                o_dma_rows       = COUNT_WIDTH'(r_active_rows);
                o_dma_buffer     = 2'd0;
                o_dma_row_stride = w_a_row_stride;

                if (r_a_reuse_en) begin
                    // Load all K elements for each active A row.
                    o_dma_address = w_a_strip_address;
                    o_dma_size    = w_a_strip_dma_size;
                    o_dma_count   = COUNT_WIDTH'(w_a_strip_dma_count);

                end else begin
                    // Existing per-chunk load, including input packing.
                    o_dma_address = w_a_chunk_address;

                    o_dma_size = w_a_pack64_ok ? 3'd3 : w_a_size;

                    o_dma_count = w_a_pack64_ok ? COUNT_WIDTH'(w_a_chunk_bytes >> 3) : COUNT_WIDTH'(r_chunk_depth);
                end
            end

            S_LOAD_BT: begin
                o_dma_valid      = 1'b1;
                o_dma_address    = w_bt_chunk_address;
                o_dma_write      = 1'b0; // RAM -> buffer
                // o_dma_size       = w_bt_size;
                // o_dma_count      = COUNT_WIDTH'(r_chunk_depth);
                o_dma_size = w_bt_pack64_ok ? 3'd3 : w_bt_size;
                o_dma_count = w_bt_pack64_ok ? COUNT_WIDTH'(w_bt_chunk_bytes >> 3) : COUNT_WIDTH'(r_chunk_depth);

                o_dma_rows       = COUNT_WIDTH'(r_active_columns);
                o_dma_buffer     = 2'd1; // BT buffer
                o_dma_row_stride = w_bt_row_stride;
            end

            // S_STORE_C: begin
            //     // o_dma_valid      = 1'b1;
            //     o_dma_valid      = rst_n && !i_xtile_arr_overflow;
            //     o_dma_address    = w_c_tile_address;
            //     o_dma_write      = 1'b1; // C buffer -> RAM
            //     o_dma_size       = w_c_size;
            //     o_dma_count      = COUNT_WIDTH'(r_active_columns);
            //     o_dma_rows       = COUNT_WIDTH'(r_active_rows);
            //     o_dma_buffer     = 2'd2; // C buffer
            //     o_dma_row_stride = w_c_row_stride;
            // end
            S_STORE_C: begin
                o_dma_valid = rst_n && !i_xtile_arr_overflow;
                o_dma_address = w_c_tile_address;
                o_dma_write = 1'b1;
                o_dma_size = w_c_pack64_ok ? 3'd3 : w_c_size;
                o_dma_count = w_c_pack64_ok ? COUNT_WIDTH'(w_c_tile_row_bytes >> 3) : COUNT_WIDTH'(r_active_columns);
                o_dma_rows = COUNT_WIDTH'(r_active_rows);
                o_dma_buffer = 2'd2;
                o_dma_row_stride = w_c_row_stride;
            end

            default: begin
                // Keep defaults
            end
        endcase
    end
end


// S.FEED

// total cycles needed for calculation in systolic array after the chunk partition
assign w_max_active_lanes = (r_active_rows > r_active_columns) ? 32'(r_active_rows) : 
                                                                 32'(r_active_columns);

assign w_feed_cycles = ((r_chunk_depth != 32'd0) && (w_max_active_lanes != 32'd0)) ? r_chunk_depth + w_max_active_lanes - 32'd1 : 
                                                                                     32'd0;

// Counter starts at zero, so cycle + 1 equals the elapsed count
assign w_feed_last = (r_state == S_FEED) && ((r_feed_cycle + 32'd1) == w_feed_cycles);

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_feed_cycle <= '0;
    end else if (r_state != S_FEED) begin
        r_feed_cycle <= '0;
    end else if (!w_feed_last) begin
        r_feed_cycle <= r_feed_cycle + 32'd1;
    end
end



// A ENABLE CONTROL FOR XTILE
assign o_a_buf_operand_type = r_cfg_a_type;

logic [31:0] w_a_feed_row_elements;
logic [31:0] w_a_feed_k_start;

// Number of stored elements between consecutive A rows.
assign w_a_feed_row_elements = r_a_reuse_en ? 32'(r_cfg_k) : r_chunk_depth;

// Retained strips contain all K elements.
// Chunk-only buffers start their local K data at zero.
assign w_a_feed_k_start = r_a_reuse_en ? r_k_start : 32'd0;

for (genvar row = 0; row < ARRAY_ROWS; row++) begin : g_a_feed
    logic unsigned [31:0] w_local_k;
    logic [31:0] w_a_lane_element_index;
    logic [31:0] w_a_lane_byte_offset;

    // Delay each successive lane by one feed cycle
    // assign w_local_k = (r_feed_cycle >= 32'(row)) ? r_feed_cycle - 32'(row) : 32'd0;
    logic w_row_started;
    if (row == 0) begin : g_first_row
        assign w_row_started = 1'b1;
    end else begin : g_delayed_row
        assign w_row_started = (r_feed_cycle >= 32'(row));
    end

    assign w_local_k = w_row_started ? r_feed_cycle - 32'(row) : 32'd0;

    assign o_a_buf_lane_enable[row] =   rst_n &&
                                        (r_state == S_FEED) &&
                                        (32'(row) < 32'(r_active_rows)) &&
                                        w_row_started &&
                                        (w_local_k < r_chunk_depth);
    

    assign w_a_lane_element_index = 32'(row) * w_a_feed_row_elements + w_a_feed_k_start + w_local_k;
    assign w_a_lane_byte_offset = w_a_lane_element_index << w_a_size;

    // DMA stores the current chunk densely, row by row
    // assign o_a_buf_lane_offset[row] = o_a_buf_lane_enable[row] ? BUFFER_ADDR_WIDTH'(((32'(row) * r_chunk_depth) + w_local_k) << w_a_size) : '0;
    assign o_a_buf_lane_offset[row] = o_a_buf_lane_enable[row] ? BUFFER_ADDR_WIDTH'(w_a_lane_byte_offset) : '0;
end



// BT ENABLE CONTROL
assign o_bt_buf_operand_type = r_cfg_b_type;

for (genvar col = 0; col < ARRAY_COLUMNS; col++) begin : g_bt_feed
    logic unsigned [31:0] w_local_k;

    // Delay each successive top-input lane by one feed cycle.
    // assign w_local_k = (r_feed_cycle >= 32'(col)) ? r_feed_cycle - 32'(col) : 32'd0;

    logic w_col_started;
    if (col == 0) begin : g_first_col
        assign w_col_started = 1'b1;
    end else begin : g_delayed_col
        assign w_col_started = (r_feed_cycle >= 32'(col));
    end

    assign w_local_k = w_col_started ? r_feed_cycle - 32'(col) : 32'd0;


    assign o_bt_buf_lane_enable[col] =  rst_n &&
                                        (r_state == S_FEED) &&
                                        (32'(col) < 32'(r_active_columns)) &&
                                        w_col_started &&
                                        (w_local_k < r_chunk_depth);

    // Each stored BT row corresponds to one output column.
    assign o_bt_buf_lane_offset[col] = o_bt_buf_lane_enable[col] ? BUFFER_ADDR_WIDTH'( ((32'(col) * r_chunk_depth) + w_local_k) << w_bt_size) : '0;
end


// S.FEED



assign w_min_active_lanes = (r_active_rows < r_active_columns) ? 32'(r_active_rows) : 
                                                                 32'(r_active_columns);

assign w_drain_cycles = (w_min_active_lanes != 32'd0) ? (w_min_active_lanes - 32'd1) + 32'(MAC_LATENCY - 1) : 32'd0;

assign w_drain_last = (r_state == S_DRAIN) && ((r_drain_cycle + 32'd1) >= w_drain_cycles);


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_drain_cycle <= '0;
    end else if (r_state != S_DRAIN) begin
        r_drain_cycle <= '0;
    end else if (!w_drain_last) begin
        r_drain_cycle <= r_drain_cycle + 32'd1;
    end
end



// S.ADVANCE_K

assign w_k_end = r_k_start + r_chunk_depth;

assign w_more_k = w_k_end < 32'(r_cfg_k);


// S.CAPTURE_C
// assign o_c_buf_capture = rst_n && (r_state == S_CAPTURE_C);
assign o_c_buf_capture = rst_n &&
                        (r_state == S_CAPTURE_C) &&
                        !i_xtile_arr_overflow;


// S. ADVANCED_TILE


// Positions immediately after the current output tile
assign w_tile_row_end = r_tile_row_start + 32'(r_active_rows);

assign w_tile_column_end = r_tile_column_start + 32'(r_active_columns);

assign w_more_tile_rows = w_tile_row_end < 32'(r_cfg_m);

assign w_more_tile_columns = w_tile_column_end < 32'(r_cfg_n);



// Output Status Assignment
assign o_busy = rst_n && (r_state != S_IDLE);

assign o_done = rst_n && (r_state == S_DONE);

assign o_error = rst_n && (r_state == S_ERROR);





// Type 0: INT8; type 1: INT32.
assign w_a_zp_ok = r_cfg_a_type || ((r_a_zp >= -32'sd128) && (r_a_zp <= 32'sd127));

assign w_b_zp_ok = r_cfg_b_type || ((r_b_zp >= -32'sd128) && (r_b_zp <= 32'sd127));

assign w_cfg_zp_ok = w_a_zp_ok && w_b_zp_ok;

endmodule