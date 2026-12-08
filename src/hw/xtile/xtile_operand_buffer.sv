// Reusable A / transposed-B buffer. Instantiate once for each operand.
module xtile_operand_buffer import cvw::*; #(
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
    localparam int BUS_BYTES = P.AHBW / 8;
    localparam int CHECK_WIDTH = ((BUFFER_ADDR_WIDTH > 7) ? BUFFER_ADDR_WIDTH : 7) + 1;

    logic [7:0] r_bytes [0:BUFFER_BYTES-1];
    logic [CHECK_WIDTH-1:0] w_load_bytes;
    logic w_load_size_ok;

    // initial begin
    //     if (LANES < 1 || CHUNK_K < 1 || BUFFER_BYTES < 1)
    //         $fatal(1, "Buffer dimensions must be positive");
    //     if (INPUT_WIDTH < 8)
    //         $fatal(1, "INPUT_WIDTH must be at least 8");
    //     if (P.AHBW != 32 && P.AHBW != 64)
    //         $fatal(1, "This buffer supports 32-bit or 64-bit DMA data");
    //     if (BUFFER_ADDR_WIDTH < $clog2(BUFFER_BYTES))
    //         $fatal(1, "BUFFER_ADDR_WIDTH cannot address the entire buffer");
    // end

    always_comb begin
        w_load_bytes = CHECK_WIDTH'(1'b1) << i_load_size;
        w_load_size_ok = (i_load_size == 3'd0) || (i_load_size == 3'd2) || (i_load_size == 3'd3);
        o_load_ready = rst_n && w_load_size_ok && 
                       (w_load_bytes <= CHECK_WIDTH'(BUS_BYTES)) && 
                       ((CHECK_WIDTH'(i_load_offset) + w_load_bytes) <= CHECK_WIDTH'(BUFFER_BYTES));
    end


    always_ff @(posedge clk) begin
        if (i_load_valid && o_load_ready) begin
            for (int byte_index = 0; byte_index < BUS_BYTES; byte_index++) begin
                if (CHECK_WIDTH'(byte_index) < w_load_bytes) begin
                    r_bytes[int'(i_load_offset) + byte_index] <= i_load_data[8*byte_index +: 8];
                end
            end
        end
    end

    for (genvar lane = 0; lane < LANES; lane++) begin : g_lane
        logic signed [31:0] w_operand;
        logic [CHECK_WIDTH-1:0] w_read_bytes;
        logic w_read_ok;

        always_comb begin
            w_read_bytes = i_operand_type ? CHECK_WIDTH'(4) : CHECK_WIDTH'(1);
            w_read_ok = ((CHECK_WIDTH'(i_lane_offset[lane]) + w_read_bytes) <= CHECK_WIDTH'(BUFFER_BYTES)) && (!i_operand_type || INPUT_WIDTH >= 32);

            w_operand = '0;
            o_lane_data[lane] = '0;
            o_lane_valid[lane] = rst_n && i_lane_enable[lane] && w_read_ok;

            if (o_lane_valid[lane]) begin
                if (i_operand_type) begin
                    // Little-endian packed bytes -> one signed INT32 operand.
                    for (int byte_index = 0; byte_index < 4; byte_index++) begin
                        w_operand[8*byte_index +: 8] = r_bytes[int'(i_lane_offset[lane]) + byte_index];
                    end
                end else begin
                    w_operand = {{24{r_bytes[int'(i_lane_offset[lane])][7]}}, r_bytes[int'(i_lane_offset[lane])]};
                end
                // Signed resize: INT8 is sign-extended; INT32 requires >=32 bits.
                o_lane_data[lane] = INPUT_WIDTH'(w_operand);
            end
        end
    end
endmodule
