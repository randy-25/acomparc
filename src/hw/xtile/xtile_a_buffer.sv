// Reusable A / transposed-B buffer. Instantiate once for each operand.
module xtile_a_buffer import cvw::*; #(
    parameter cvw_t P,
    parameter int LANES = 8,
    parameter int CHUNK_K = 8,
    parameter int INPUT_WIDTH = 32,
    parameter int BUFFER_ADDR_WIDTH = 16,
    parameter int BUFFER_BYTES = LANES * CHUNK_K * 4
)(
    input logic clk,
    input logic rst_n,

    // DMA -> Buffer
    input logic i_load_valid,
    output logic o_load_ready,
    input logic [BUFFER_ADDR_WIDTH-1:0] i_load_offset,
    input logic [2:0] i_load_size, // 0: one byte, 2: four, 3: eight
    input logic [P.AHBW-1:0] i_load_data,

    // Controller -> parallel read ports
    // Byte Offset
    input logic i_operand_type, // 0: signed INT8, 1: signed INT32
    input logic i_lane_enable [0:LANES-1],
    input logic [BUFFER_ADDR_WIDTH-1:0] i_lane_offset [0:LANES-1],

    // Buffer -> array boundary
    output logic signed [INPUT_WIDTH-1:0] o_lane_data [0:LANES-1],
    output logic o_lane_valid [0:LANES-1]
);


xtile_operand_buffer #(
    .P(P),
    .LANES(LANES),
    .CHUNK_K(CHUNK_K),
    .INPUT_WIDTH(INPUT_WIDTH),
    .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),
    .BUFFER_BYTES(BUFFER_BYTES)
) a_buffer (
    .clk(clk),
    .rst_n(rst_n),

    // DMA -> Buffer
    .i_load_valid(i_load_valid),
    .o_load_ready(o_load_ready),
    .i_load_offset(i_load_offset),
    .i_load_size(i_load_size),
    .i_load_data(i_load_data),

    // Controller -> parallel read ports
    // Byte Offset
    .i_operand_type(i_operand_type),
    .i_lane_enable(i_lane_enable),
    .i_lane_offset(i_lane_offset),

    // Buffer -> array boundary
    .o_lane_data(o_lane_data),
    .o_lane_valid(o_lane_valid)
);



endmodule