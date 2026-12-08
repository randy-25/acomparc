`timescale 1ns/1ps
module tb_xtile_operand_buffer;
    import cvw::*;
    parameter int BUS_WIDTH = 64;
    parameter int PE_WIDTH = 32;
    localparam int LANES = 8;
    localparam int BUFFER_BYTES = 256;

    function automatic cvw_t make_params();
        cvw_t p;
        p = '0;
        p.XLEN = BUS_WIDTH;
        p.AHBW = BUS_WIDTH;
        p.PA_BITS = 56;
        return p;
    endfunction
    localparam cvw_t P = make_params();

    logic clk = 0;
    logic rst_n = 0;
    logic i_load_valid = 0;
    wire o_load_ready;
    logic [15:0] i_load_offset = 0;
    logic [2:0] i_load_size = 0;
    logic [BUS_WIDTH-1:0] i_load_data = 0;
    logic i_operand_type = 0;
    logic i_lane_enable [0:LANES-1];
    logic [15:0] i_lane_offset [0:LANES-1];
    wire signed [PE_WIDTH-1:0] o_lane_data [0:LANES-1];
    wire o_lane_valid [0:LANES-1];
    int checks = 0;

    xtile_operand_buffer #(.P(P), .LANES(LANES), .CHUNK_K(8),
        .INPUT_WIDTH(PE_WIDTH)) dut (.*);
    always #5 clk = ~clk;

    // Stimulus changes just AFTER a rising edge; DUT samples it next edge.
    task automatic load(input int offset, input int size,
                         input logic [63:0] data);
        @(posedge clk); #1;
        i_load_valid = 1;
        i_load_offset = 16'(offset);
        i_load_size = 3'(size);
        i_load_data = BUS_WIDTH'(data);
        #1;
        if (!o_load_ready) $fatal(1, "Unexpected load rejection");
        @(posedge clk); #1;
        i_load_valid = 0;
    endtask

    task automatic expect_lane(input int lane, input int value,
                                input bit valid = 1);
        #1;
        if (o_lane_valid[lane] !== valid ||
            o_lane_data[lane] !== PE_WIDTH'(value))
            $fatal(1, "lane %0d: got %0d valid=%b, expected %0d valid=%b",
                lane, o_lane_data[lane], o_lane_valid[lane], value, valid);
        checks++;
    endtask

    task automatic reject_load(input int offset, input int size);
        @(posedge clk); #1;
        i_load_valid = 1;
        i_load_offset = 16'(offset);
        i_load_size = 3'(size);
        i_load_data = '1;
        #1;
        if (o_load_ready) $fatal(1, "Invalid load accepted");
        @(posedge clk); #1;
        i_load_valid = 0;
        checks++;
    endtask

    initial begin
        for (int lane = 0; lane < LANES; lane++) begin
            i_lane_enable[lane] = 0;
            i_lane_offset[lane] = 0;
        end
        repeat (2) @(posedge clk);
        #1;
        if (o_load_ready) $fatal(1, "Ready asserted during reset");
        rst_n = 1;

        // Fill all bytes with known values. Also checks the last legal byte.
        for (int offset = 0; offset < BUFFER_BYTES; offset++)
            load(offset, 0, 64'(offset));
        for (int lane = 0; lane < LANES; lane++) begin
            i_lane_enable[lane] = 1;
            i_lane_offset[lane] = 16'(124 + lane);
        end
        // Parallel signed INT8 reads cross +127 -> -128.
        for (int lane = 0; lane < LANES; lane++)
            expect_lane(lane, (124 + lane < 128) ? 124 + lane : 124 + lane - 256);

        // Four normalized bytes are written in increasing local byte offsets.
        load(0, 2, 64'h00000000_80007fff);
        i_lane_offset[0] = 0; expect_lane(0, -1);
        i_lane_offset[0] = 1; expect_lane(0, 127);
        i_lane_offset[0] = 2; expect_lane(0, 0);
        i_lane_offset[0] = 3; expect_lane(0, -128);

        if (BUS_WIDTH == 64) begin
            load(8, 3, 64'h88776655_44332211);
            for (int lane = 0; lane < LANES; lane++) begin
                i_lane_offset[lane] = 16'(8 + lane);
                expect_lane(lane, (8'h11 * (lane+1) < 128) ?
                    8'h11 * (lane+1) : 8'h11 * (lane+1) - 256);
            end
        end else begin
            reject_load(8, 3); // An eight-byte payload cannot fit a 32-bit bus.
        end

        // Reuse the same buffer: four packed INT32 values in a 2x2 chunk.
        load(0, 2, 64'h00000000_00000001);
        load(4, 2, 64'h00000000_fffffffe);
        load(8, 2, 64'h00000000_80000000);
        load(12, 2, 64'h00000000_7fffffff);
        i_operand_type = 1;
        for (int lane = 0; lane < 4; lane++)
            i_lane_offset[lane] = 16'(4 * lane);
        if (PE_WIDTH >= 32) begin
            expect_lane(0, 1);
            expect_lane(1, -2);
            expect_lane(2, -2147483648);
            expect_lane(3, 2147483647);
        end else begin
            // A 9-bit PE can handle INT8, but must not truncate INT32 silently.
            for (int lane = 0; lane < 4; lane++) expect_lane(lane, 0, 0);
        end

        reject_load(255, 2);   // End would exceed capacity.
        reject_load(65535, 0); // Large offset must not wrap into the buffer.
        reject_load(0, 1);     // INT16 transfers are outside this DMA contract.

        // Staggered INT8 reads from different positions of a packed 2x2 chunk.
        load(0, 2, 64'h00000000_04030201);
        i_operand_type = 0;
        i_lane_offset[0] = 1; // row 0, k=1 -> 2
        i_lane_offset[1] = 2; // row 1, k=0 -> 3
        expect_lane(0, 2);
        expect_lane(1, 3);
        i_lane_enable[0] = 0; expect_lane(0, 0, 0);
        i_lane_offset[1] = 256; expect_lane(1, 0, 0);
        i_lane_offset[1] = 255; expect_lane(1, -1);
        i_operand_type = 1; expect_lane(1, 0, 0);

        // Reset suppresses reads/writes; contents are not promised after reset.
        @(posedge clk); #1;
        rst_n = 0;
        expect_lane(1, 0, 0);
        if (o_load_ready) $fatal(1, "Ready asserted during reset");
        $display("PASS: operand buffer, bus=%0d PE=%0d, checks=%0d",
                 BUS_WIDTH, PE_WIDTH, checks);
        $finish;
    end

    initial begin
        #20000;
        $fatal(1, "Timeout");
    end
`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xtile_operand_buffer.fst");
        $dumpvars(0, tb_xtile_operand_buffer);
    end
`endif
endmodule
