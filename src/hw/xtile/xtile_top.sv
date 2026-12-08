module xtile_top import cvw::*; #(
    parameter cvw_t P,

    parameter int ARRAY_ROWS = 8,
    parameter int ARRAY_COLUMNS = 8,
    parameter int CHUNK_K = 8,

    parameter int INPUT_WIDTH = 32,
    parameter int ACC_WIDTH = 64,

    parameter int COUNT_WIDTH = 16,
    parameter int BUFFER_ADDR_WIDTH = 16,

    // A-buffer capacity budget per maximum active row, in bytes.
    parameter int A_BUFFER_BYTES_PER_ROW = 512,
    parameter int INPUT_BUFFER_BYTES = ARRAY_ROWS * A_BUFFER_BYTES_PER_ROW,

    parameter int WEIGHT_BUFFER_BYTES = ARRAY_COLUMNS * CHUNK_K * 4,

    parameter int OUTPUT_BUFFER_BYTES = ARRAY_ROWS * ARRAY_COLUMNS * 8

    
)(
    input logic clk,
    input logic rst_n,

    // CPU interface - XTILE
    input logic        i_cfg_we,
    input logic [63:0] i_cfg_data_in,

    input logic i_start,

    input logic [P.PA_BITS-1:0] i_a_base,
    input logic [P.PA_BITS-1:0] i_bt_base,
    input logic [P.PA_BITS-1:0] i_c_base,

    input logic signed [31:0] i_a_zp,
    input logic signed [31:0] i_b_zp,

    output logic o_busy,
    output logic o_done,
    output logic o_error,

    // XTILE DMA - arbiter
    output logic [P.PA_BITS-1:0] dma_HADDR,
    output logic [1:0]           dma_HTRANS,
    output logic                 dma_HWRITE,
    output logic [2:0]           dma_HSIZE,
    output logic [2:0]           dma_HBURST,
    output logic [3:0]           dma_HPROT,
    output logic                 dma_HMASTLOCK,

    output logic [P.AHBW-1:0]   dma_HWDATA,
    output logic [P.XLEN/8-1:0] dma_HWSTRB,

    input logic [P.AHBW-1:0] dma_HRDATA,
    input logic              dma_HREADY,
    input logic              dma_HRESP
);

// Configuration register - controller
logic w_cfg_written;

logic w_cfg_a_type;
logic w_cfg_b_type;

logic [2:0] w_cfg_tile_rows;
logic [2:0] w_cfg_tile_columns;

logic [9:0] w_cfg_m;
logic [9:0] w_cfg_n;
logic [9:0] w_cfg_k;


localparam int MAC_LATENCY = 3;

// Controller <-> DMA command interface
logic w_dma_cmd_valid;
logic w_dma_cmd_ready;

logic [P.PA_BITS-1:0] w_dma_cmd_address;
logic w_dma_cmd_write;
logic [2:0] w_dma_cmd_size;

logic [COUNT_WIDTH-1:0] w_dma_cmd_count;
logic [COUNT_WIDTH-1:0] w_dma_cmd_rows;

logic [1:0] w_dma_cmd_buffer;
logic [P.PA_BITS-1:0] w_dma_cmd_row_stride;

// DMA -> controller status
logic w_dma_busy;
logic w_dma_done;
logic w_dma_error;

// Controller -> A buffer
logic w_a_buf_operand_type;
logic w_a_buf_lane_enable [0:ARRAY_ROWS-1];

logic [BUFFER_ADDR_WIDTH-1:0] w_a_buf_lane_offset [0:ARRAY_ROWS-1];

// Controller -> BT buffer
logic w_bt_buf_operand_type;
logic w_bt_buf_lane_enable [0:ARRAY_COLUMNS-1];

logic [BUFFER_ADDR_WIDTH-1:0] w_bt_buf_lane_offset [0:ARRAY_COLUMNS-1];

// Controller -> C buffer
logic w_c_buf_capture;
logic w_c_buf_output_type;
logic [3:0] w_c_buf_tile_rows;
logic [3:0] w_c_buf_tile_columns;

// Controller -> systolic array
logic w_xtile_arr_clear_acc;

logic w_xtile_arr_overflow;


// DMA -> buffer selection and byte offset
logic [1:0] w_dma_buffer_select;
logic [BUFFER_ADDR_WIDTH-1:0] w_dma_buffer_offset;
logic [2:0] w_dma_buffer_size;

// RAM read result: DMA -> A/BT buffer
logic w_dma_read_valid;
logic w_dma_read_ready;
logic [P.AHBW-1:0] w_dma_read_data;

// RAM write source: C buffer -> DMA
logic w_dma_write_valid;
logic w_dma_write_ready;
logic [P.AHBW-1:0] w_dma_write_data;


// DMA -> A buffer
logic w_a_buf_load_valid;
logic w_a_buf_load_ready;

// DMA -> BT buffer
logic w_bt_buf_load_valid;
logic w_bt_buf_load_ready;

// A buffer -> left boundary of systolic array
logic signed [INPUT_WIDTH-1:0] w_a_left [0:ARRAY_ROWS-1];
logic w_a_left_valid [0:ARRAY_ROWS-1];

// BT buffer -> top boundary of systolic array
logic signed [INPUT_WIDTH-1:0] w_b_top [0:ARRAY_COLUMNS-1];
logic w_b_top_valid [0:ARRAY_COLUMNS-1];

// Systolic array -> C buffer
logic signed [ACC_WIDTH-1:0] w_xtile_arr_c_out [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1];

// C buffer -> DMA
logic w_c_buf_selected;
logic w_c_buf_write_valid;
logic w_c_buf_write_ready;
logic [P.AHBW-1:0] w_c_buf_write_data;


logic signed [31:0] w_a_zp;
logic signed [31:0] w_b_zp;

localparam int CENTERED_WIDTH = ((INPUT_WIDTH > 32) ? INPUT_WIDTH : 32) + 1;

logic signed [CENTERED_WIDTH-1:0] w_a_centered [0:ARRAY_ROWS-1];
logic signed [CENTERED_WIDTH-1:0] w_b_centered [0:ARRAY_COLUMNS-1];


xtile_cfg_reg u_cfg_reg (
    .clk(clk),
    .rst_n(rst_n),

    .cfg_we(i_cfg_we),
    .cfg_data_in(i_cfg_data_in),

    .cfg_data_out(), // Optional configuration readback
    .cfg_written(w_cfg_written),

    .a_type(w_cfg_a_type),
    .b_type(w_cfg_b_type),

    .tile_rows(w_cfg_tile_rows),
    .tile_columns(w_cfg_tile_columns),

    .m_dim(w_cfg_m),
    .n_dim(w_cfg_n),
    .k_dim(w_cfg_k)
);


xtile_controller #(
    .P(P),

    .ARRAY_ROWS(ARRAY_ROWS),
    .ARRAY_COLUMNS(ARRAY_COLUMNS),
    .CHUNK_K(CHUNK_K),

    .INPUT_WIDTH(INPUT_WIDTH),
    .ACC_WIDTH(ACC_WIDTH),
    .MAC_LATENCY(MAC_LATENCY),

    .COUNT_WIDTH(COUNT_WIDTH),
    .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),

    .INPUT_BUFFER_BYTES(INPUT_BUFFER_BYTES),
    .WEIGHT_BUFFER_BYTES(WEIGHT_BUFFER_BYTES),
    .OUTPUT_BUFFER_BYTES(OUTPUT_BUFFER_BYTES)
) u_controller (
    .clk(clk),
    .rst_n(rst_n),

    // External execution command
    .i_start(i_start),
    .i_a_base(i_a_base),
    .i_bt_base(i_bt_base),
    .i_c_base(i_c_base),

    .i_a_zp(i_a_zp),
    .i_b_zp(i_b_zp),
    .o_a_zp(w_a_zp),
    .o_b_zp(w_b_zp),

    // External execution status
    .o_busy(o_busy),
    .o_done(o_done),
    .o_error(o_error),

    // Configuration register
    .i_cfg_written(w_cfg_written),
    .i_cfg_a_type(w_cfg_a_type),
    .i_cfg_b_type(w_cfg_b_type),
    .i_cfg_tile_rows(w_cfg_tile_rows),
    .i_cfg_tile_columns(w_cfg_tile_columns),
    .i_cfg_m(w_cfg_m),
    .i_cfg_n(w_cfg_n),
    .i_cfg_k(w_cfg_k),

    // DMA commands
    .o_dma_valid(w_dma_cmd_valid),
    .i_dma_ready(w_dma_cmd_ready),

    .o_dma_address(w_dma_cmd_address),
    .o_dma_write(w_dma_cmd_write),
    .o_dma_size(w_dma_cmd_size),
    .o_dma_count(w_dma_cmd_count),
    .o_dma_rows(w_dma_cmd_rows),
    .o_dma_buffer(w_dma_cmd_buffer),
    .o_dma_row_stride(w_dma_cmd_row_stride),

    // DMA status
    .i_dma_busy(w_dma_busy),
    .i_dma_done(w_dma_done),
    .i_dma_error(w_dma_error),

    // A buffer
    .o_a_buf_operand_type(w_a_buf_operand_type),
    .o_a_buf_lane_enable(w_a_buf_lane_enable),
    .o_a_buf_lane_offset(w_a_buf_lane_offset),

    // BT buffer
    .o_bt_buf_operand_type(w_bt_buf_operand_type),
    .o_bt_buf_lane_enable(w_bt_buf_lane_enable),
    .o_bt_buf_lane_offset(w_bt_buf_lane_offset),

    // C buffer: four-bit actual row/column counts
    .o_c_buf_capture(w_c_buf_capture),
    .o_c_buf_output_type(w_c_buf_output_type),
    .o_c_buf_tile_rows(w_c_buf_tile_rows),
    .o_c_buf_tile_columns(w_c_buf_tile_columns),

    // Systolic array
    .i_xtile_arr_overflow(w_xtile_arr_overflow),
    .o_xtile_arr_clear_acc(w_xtile_arr_clear_acc)
);

xtile_dma #(
    .P(P),

    .COUNT_WIDTH(COUNT_WIDTH),
    .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),

    .INPUT_BUFFER_BYTES(INPUT_BUFFER_BYTES),
    .WEIGHT_BUFFER_BYTES(WEIGHT_BUFFER_BYTES),
    .OUTPUT_BUFFER_BYTES(OUTPUT_BUFFER_BYTES)
) u_dma (
    .clk(clk),
    .rst_n(rst_n),

    // Controller -> DMA command
    .i_cmd_valid(w_dma_cmd_valid),
    .o_cmd_ready(w_dma_cmd_ready),

    .i_cmd_address(w_dma_cmd_address),
    .i_cmd_write(w_dma_cmd_write),
    .i_cmd_size(w_dma_cmd_size),
    .i_cmd_count(w_dma_cmd_count),
    .i_cmd_rows(w_dma_cmd_rows),
    .i_cmd_buffer(w_dma_cmd_buffer),
    .i_cmd_row_stride(w_dma_cmd_row_stride),

    // DMA -> controller status
    .o_busy(w_dma_busy),
    .o_done(w_dma_done),
    .o_error(w_dma_error),

    // Buffer selection and addressing
    .o_buffer_select(w_dma_buffer_select),
    .o_buffer_offset(w_dma_buffer_offset),
    .o_buffer_size(w_dma_buffer_size),

    // RAM read result -> selected operand buffer
    .o_read_valid(w_dma_read_valid),
    .i_read_ready(w_dma_read_ready),
    .o_read_data(w_dma_read_data),

    // C buffer -> RAM write source
    .i_write_valid(w_dma_write_valid),
    .o_write_ready(w_dma_write_ready),
    .i_write_data(w_dma_write_data),

    // AHB request -> external arbiter
    .dma_HADDR(dma_HADDR),
    .dma_HTRANS(dma_HTRANS),
    .dma_HWRITE(dma_HWRITE),
    .dma_HSIZE(dma_HSIZE),
    .dma_HBURST(dma_HBURST),
    .dma_HPROT(dma_HPROT),
    .dma_HMASTLOCK(dma_HMASTLOCK),
    .dma_HWDATA(dma_HWDATA),
    .dma_HWSTRB(dma_HWSTRB),

    // AHB response <- external arbiter
    .dma_HRDATA(dma_HRDATA),
    .dma_HREADY(dma_HREADY),
    .dma_HRESP(dma_HRESP)
);

assign w_a_buf_load_valid = w_dma_read_valid && (w_dma_buffer_select == 2'b00);

assign w_bt_buf_load_valid = w_dma_read_valid && (w_dma_buffer_select == 2'b01);

always_comb begin
    w_dma_read_ready = 1'b0;

    case (w_dma_buffer_select)
        2'b00: w_dma_read_ready = w_a_buf_load_ready;
        2'b01: w_dma_read_ready = w_bt_buf_load_ready;
        default: w_dma_read_ready = 1'b0;
    endcase
end

xtile_a_buffer #(
    .P                 (P),
    .LANES             (ARRAY_ROWS),
    .CHUNK_K           (CHUNK_K),
    .INPUT_WIDTH       (INPUT_WIDTH),
    .BUFFER_ADDR_WIDTH (BUFFER_ADDR_WIDTH),
    .BUFFER_BYTES      (INPUT_BUFFER_BYTES)
) u_a_buffer (
    .clk   (clk),
    .rst_n (rst_n),

    // DMA load interface
    .i_load_valid  (w_a_buf_load_valid),
    .o_load_ready  (w_a_buf_load_ready),
    .i_load_offset (w_dma_buffer_offset),
    .i_load_size   (w_dma_buffer_size),
    .i_load_data   (w_dma_read_data),

    // Controller read controls
    .i_operand_type (w_a_buf_operand_type),
    .i_lane_enable  (w_a_buf_lane_enable),
    .i_lane_offset  (w_a_buf_lane_offset),

    // Systolic-array left boundary
    .o_lane_data  (w_a_left),
    .o_lane_valid (w_a_left_valid)
);


xtile_bt_buffer #(
    .P(P),
    .LANES(ARRAY_COLUMNS),
    .CHUNK_K(CHUNK_K),
    .INPUT_WIDTH(INPUT_WIDTH),
    .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),
    .BUFFER_BYTES(WEIGHT_BUFFER_BYTES)
) u_bt_buffer (
    .clk(clk),
    .rst_n(rst_n),

    // DMA load interface
    .i_load_valid(w_bt_buf_load_valid),
    .o_load_ready(w_bt_buf_load_ready),
    .i_load_offset(w_dma_buffer_offset),
    .i_load_size(w_dma_buffer_size),
    .i_load_data(w_dma_read_data),

    // Controller read controls
    .i_operand_type(w_bt_buf_operand_type),
    .i_lane_enable(w_bt_buf_lane_enable),
    .i_lane_offset(w_bt_buf_lane_offset),

    // Systolic-array top boundary
    .o_lane_data(w_b_top),
    .o_lane_valid(w_b_top_valid)
);


xtile_array #(
    .ARRAY_ROWS(ARRAY_ROWS),
    .ARRAY_COLUMNS(ARRAY_COLUMNS),
    .INPUT_WIDTH(CENTERED_WIDTH),
    .ACC_WIDTH(ACC_WIDTH)
) u_xtile_array (
    .clk(clk),
    .rst_n(rst_n),

    // Controller -> accumulator clear
    .clear_acc(w_xtile_arr_clear_acc),

    // A buffer -> left boundary
    .a_left(w_a_centered),
    .a_left_valid(w_a_left_valid),

    // BT buffer -> top boundary
    .b_top(w_b_centered),
    .b_top_valid(w_b_top_valid),

    // Accumulator results -> C buffer
    .c_out(w_xtile_arr_c_out),
    .o_overflow(w_xtile_arr_overflow)
);


assign w_c_buf_selected = (w_dma_buffer_select == 2'b10);

// Return C-buffer valid/data to DMA
assign w_dma_write_valid = w_c_buf_selected && w_c_buf_write_valid;

assign w_dma_write_data = w_c_buf_selected ? w_c_buf_write_data : '0;

// Forward DMA ready only to the selected C buffer
assign w_c_buf_write_ready = w_c_buf_selected && w_dma_write_ready;


xtile_c_buffer #(
    .P(P),

    .ARRAY_ROWS(ARRAY_ROWS),
    .ARRAY_COLUMNS(ARRAY_COLUMNS),
    .ACC_WIDTH(ACC_WIDTH),

    .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),
    .BUFFER_BYTES(OUTPUT_BUFFER_BYTES)
) u_c_buffer (
    .clk(clk),
    .rst_n(rst_n),

    // Controller -> snapshot controls
    .i_capture(w_c_buf_capture),
    .i_tile_rows(w_c_buf_tile_rows),
    .i_tile_columns(w_c_buf_tile_columns),
    .i_output_type(w_c_buf_output_type),

    // Systolic array -> parallel result snapshot
    .i_c_data(w_xtile_arr_c_out),

    // DMA -> buffer read address and transfer size
    .i_buffer_offset(w_dma_buffer_offset),
    .i_buffer_size(w_dma_buffer_size),

    // C buffer -> DMA write source
    .o_write_valid(w_c_buf_write_valid),
    .i_write_ready(w_c_buf_write_ready),
    .o_write_data(w_c_buf_write_data)
);


for (genvar row = 0; row < ARRAY_ROWS; row++) begin : g_center_a
    assign w_a_centered[row] = CENTERED_WIDTH'($signed(w_a_left[row])) - CENTERED_WIDTH'($signed(w_a_zp));
end

for (genvar col = 0; col < ARRAY_COLUMNS; col++) begin : g_center_b
    assign w_b_centered[col] = CENTERED_WIDTH'($signed(w_b_top[col])) - CENTERED_WIDTH'($signed(w_b_zp));
end

endmodule