`timescale 1ns/1ps

module tb_xtile_c_buffer;
    import cvw::*;

    // Default checks both output modes. Set to 32 to check INT32-only hardware.
    parameter int ACC_WIDTH = 64;
    localparam int ARRAY_ROWS = 8;
    localparam int ARRAY_COLUMNS = 8;
    localparam int BUFFER_ADDR_WIDTH = 16;
    localparam int BUFFER_BYTES = 512;

    function automatic cvw_t make_params();
        cvw_t p;
        p = '0;
        p.XLEN = 64;
        p.AHBW = 64;
        p.PA_BITS = 56;
        return p;
    endfunction
    localparam cvw_t P = make_params();

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic i_capture = 1'b0;
    // C-buffer dimensions are actual counts, unlike the configuration fields.
    logic [3:0] i_tile_rows = '0;
    logic [3:0] i_tile_columns = '0;
    logic i_output_type = 1'b0;
    logic signed [ACC_WIDTH-1:0]
        i_c_data [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1];

    logic [BUFFER_ADDR_WIDTH-1:0] i_buffer_offset = '0;
    logic [2:0] i_buffer_size = 3'd2;
    wire o_write_valid;
    logic i_write_ready = 1'b0;
    wire [P.AHBW-1:0] o_write_data;

    // Reference snapshot is independent of later changes at the array inputs.
    logic [63:0] expected [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1];
    logic [3:0] expected_rows;
    logic [3:0] expected_columns;
    logic expected_type;
    logic unsigned [31:0] checks = '0;

    xtile_c_buffer #(
        .P(P),
        .ARRAY_ROWS(ARRAY_ROWS),
        .ARRAY_COLUMNS(ARRAY_COLUMNS),
        .ACC_WIDTH(ACC_WIDTH),
        .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),
        .BUFFER_BYTES(BUFFER_BYTES)
    ) dut (.*);

    always #5 clk = ~clk;

    task automatic check_outputs(
        input logic valid_expected,
        input logic [63:0] data_expected
    );
        if (o_write_valid !== valid_expected)
            $fatal(1,
                "offset=%0d size=%0d: valid=%b, expected %b",
                i_buffer_offset, i_buffer_size,
                o_write_valid, valid_expected);

        if (o_write_data !== data_expected)
            $fatal(1,
                "offset=%0d size=%0d: data=%h, expected %h",
                i_buffer_offset, i_buffer_size,
                o_write_data, data_expected);
        checks++;
    endtask

    task automatic capture_tile(
        input logic [3:0] rows,
        input logic [3:0] columns,
        input logic output_type
    );
        // Drive AFTER a rising edge. Capture occurs at the NEXT rising edge.
        @(posedge clk); #1;
        i_tile_rows = rows;
        i_tile_columns = columns;
        i_output_type = output_type;
        i_capture = 1'b1;
        i_write_ready = 1'b0;

        expected_rows = rows;
        expected_columns = columns;
        expected_type = output_type;

        for (int row = 0; row < ARRAY_ROWS; row++) begin
            for (int col = 0; col < ARRAY_COLUMNS; col++) begin
                if (output_type)
                    expected[row][col] = 64'(i_c_data[row][col]);
                else
                    expected[row][col] =
                        {32'b0, 32'($unsigned(i_c_data[row][col]))};
            end
        end

        @(posedge clk); #1;
        i_capture = 1'b0;
    endtask

    task automatic check_read(
        input logic [BUFFER_ADDR_WIDTH-1:0] byte_offset,
        input logic [2:0] transfer_size,
        input logic valid_expected,
        input logic [63:0] data_expected,
        input logic [31:0] stall_cycles = 0
    );
        @(posedge clk); #1;
        i_buffer_offset = byte_offset;
        i_buffer_size = transfer_size;
        i_write_ready = 1'b0;
        #1;
        check_outputs(valid_expected, data_expected);

        // Valid/data must remain stable while DMA is not ready.
        for (int cycle = 0; cycle < 32'(stall_cycles); cycle++) begin
            @(posedge clk); #1;
            check_outputs(valid_expected, data_expected);
        end

        i_write_ready = 1'b1;
        @(posedge clk); #1;
        // Handshake does not erase the stored element.
        check_outputs(valid_expected, data_expected);
        i_write_ready = 1'b0;
    endtask

    task automatic check_tile();
        for (int row = 0; row < 32'(expected_rows); row++) begin
            for (int col = 0; col < 32'(expected_columns); col++) begin
                check_read(
                    BUFFER_ADDR_WIDTH'(
                        ((32'(row) * 32'(expected_columns)) + 32'(col)) <<
                        (expected_type ? 3 : 2)),
                    expected_type ? 3'd3 : 3'd2,
                    1'b1, expected[row][col]);
            end
        end
    endtask

    initial begin
        for (int row = 0; row < ARRAY_ROWS; row++) begin
            for (int col = 0; col < ARRAY_COLUMNS; col++)
                i_c_data[row][col] = '0;
        end

        repeat (3) @(posedge clk);
        #1;
        check_outputs(1'b0, 64'd0);
        rst_n = 1'b1;
        check_read(16'd0, 3'd2, 1'b0, 64'd0);

        // Test 1: the earlier 2x2 matrix result, captured in parallel.
        // C = [19 22; 43 50], INT32 packed offsets = 0,4,8,12.
        i_c_data[0][0] = ACC_WIDTH'(19);
        i_c_data[0][1] = ACC_WIDTH'(22);
        i_c_data[1][0] = ACC_WIDTH'(43);
        i_c_data[1][1] = ACC_WIDTH'(50);
        capture_tile(4'd2, 4'd2, 1'b0);

        // Changing live array data/configuration must not change the snapshot.
        i_c_data[0][0] = ACC_WIDTH'(999);
        i_c_data[1][0] = ACC_WIDTH'(-999);
        i_tile_rows = 4'd8;
        i_tile_columns = 4'd8;
        i_output_type = 1'b1;

        check_read(16'd0, 3'd2, 1'b1, 64'd19, 32'd3);
        check_read(16'd4, 3'd2, 1'b1, 64'd22);
        check_read(16'd8, 3'd2, 1'b1, 64'd43);
        check_read(16'd12, 3'd2, 1'b1, 64'd50);
        check_read(16'd13, 3'd2, 1'b0, 64'd0); // Misaligned.
        check_read(16'd16, 3'd2, 1'b0, 64'd0); // Outside active 2x2.
        check_read(16'd8, 3'd3, 1'b0, 64'd0);  // Wrong size for INT32.
        check_read(16'd8, 3'd0, 1'b0, 64'd0);  // Byte transfers unsupported.
        check_read(16'hfffc, 3'd2, 1'b0, 64'd0);
        $display("PASS: 2x2 INT32, snapshot, stalls, invalid reads");

        // Test 2: rectangular packed layout, signed values, low-32-bit output.
        i_c_data[0][0] = ACC_WIDTH'(64'h11111111_ffffffff);
        i_c_data[0][1] = ACC_WIDTH'(64'h22222222_80000000);
        i_c_data[0][2] = ACC_WIDTH'(64'h33333333_7fffffff);
        i_c_data[1][0] = ACC_WIDTH'(0);
        i_c_data[1][1] = ACC_WIDTH'(1);
        i_c_data[1][2] = ACC_WIDTH'(32'h12345678);
        capture_tile(4'd2, 4'd3, 1'b0); // Two rows, three columns.
        check_tile();
        check_read(16'd24, 3'd2, 1'b0, 64'd0);
        $display("PASS: 2x3 INT32, packed rows and low-32-bit selection");

        // Test 3: full 8x8 INT32 tile, including the final element at offset 252.
        for (int row = 0; row < ARRAY_ROWS; row++) begin
            for (int col = 0; col < ARRAY_COLUMNS; col++)
                i_c_data[row][col] = ACC_WIDTH'(32'((row + 1) * 100 + col));
        end
        capture_tile(4'd8, 4'd8, 1'b0);
        check_tile();
        check_read(16'd256, 3'd2, 1'b0, 64'd0);
        $display("PASS: full 8x8 INT32");

        if (ACC_WIDTH >= 64) begin
            // Test 4: full 8x8 INT64 tile occupies all 512 bytes.
            for (int row = 0; row < ARRAY_ROWS; row++) begin
                for (int col = 0; col < ARRAY_COLUMNS; col++)
                    i_c_data[row][col] = ACC_WIDTH'(
                        64'h12345678_00000000 + 64'(row * ARRAY_COLUMNS + col));
            end
            i_c_data[0][0] = ACC_WIDTH'(64'h80000000_00000000);
            i_c_data[0][1] = ACC_WIDTH'(64'hffffffff_ffffffff);
            i_c_data[0][2] = ACC_WIDTH'(64'h7fffffff_ffffffff);
            capture_tile(4'd8, 4'd8, 1'b1);
            check_tile();
            check_read(16'd8, 3'd3, 1'b1, 64'hffffffff_ffffffff, 32'd3);
            check_read(16'd8, 3'd2, 1'b0, 64'd0);
            check_read(16'd4, 3'd3, 1'b0, 64'd0);
            check_read(16'd512, 3'd3, 1'b0, 64'd0);
            check_read(16'hfff8, 3'd3, 1'b0, 64'd0);
            $display("PASS: full 8x8 INT64 and invalid reads");
        end else begin
            // INT64 capture must be rejected for a 32-bit accumulator.
            capture_tile(4'd1, 4'd1, 1'b1);
            check_read(16'd0, 3'd3, 1'b0, 64'd0);
            $display("PASS: unsupported INT64 capture rejected");
        end

        // Test 5: reuse after a larger capture; old elements are not accessible.
        i_c_data[0][0] = ACC_WIDTH'(-7);
        capture_tile(4'd1, 4'd1, 1'b0);
        check_read(16'd0, 3'd2, 1'b1, 64'h00000000_fffffff9);
        check_read(16'd4, 3'd2, 1'b0, 64'd0);

        // Actual-count ports can express zero and values above the array size.
        // Each invalid capture must make the previous snapshot unavailable.
        capture_tile(4'd0, 4'd1, 1'b0);
        check_read(16'd0, 3'd2, 1'b0, 64'd0);
        capture_tile(4'd1, 4'd0, 1'b0);
        check_read(16'd0, 3'd2, 1'b0, 64'd0);
        capture_tile(4'd9, 4'd1, 1'b0);
        check_read(16'd0, 3'd2, 1'b0, 64'd0);
        capture_tile(4'd1, 4'd9, 1'b0);
        check_read(16'd0, 3'd2, 1'b0, 64'd0);
        $display("PASS: zero and oversized actual dimensions rejected");

        // Recover from rejected captures, then verify reset invalidates data.
        capture_tile(4'd1, 4'd1, 1'b0);
        check_read(16'd0, 3'd2, 1'b1, 64'h00000000_fffffff9);

        @(posedge clk); #1;
        rst_n = 1'b0;
        #1;
        check_outputs(1'b0, 64'd0);
        @(posedge clk); #1;
        rst_n = 1'b1;
        check_read(16'd0, 3'd2, 1'b0, 64'd0);

        $display("PASS: xtile_c_buffer ACC_WIDTH=%0d, checks=%0d",
                 ACC_WIDTH, checks);
        $finish;
    end

    initial begin
        #20000;
        $fatal(1, "Timeout waiting for test completion");
    end

`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xtile_c_buffer.fst");
        $dumpvars(0, tb_xtile_c_buffer);
    end
`endif
endmodule
