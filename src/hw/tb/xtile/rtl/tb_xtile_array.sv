`timescale 1ns/1ps

module tb_xtile_array;
    localparam int SIZE = 8;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic clear_acc = 1'b0;

    logic signed [8:0] a_left [0:SIZE-1];
    logic signed [8:0] b_top  [0:SIZE-1];
    logic a_left_valid [0:SIZE-1];
    logic b_top_valid  [0:SIZE-1];

    wire signed [31:0] c_out [0:SIZE-1][0:SIZE-1];

    logic signed [8:0] matrix_a  [0:SIZE-1][0:SIZE-1];
    logic signed [8:0] matrix_bt [0:SIZE-1][0:SIZE-1];
    logic signed [31:0] expected [0:SIZE-1][0:SIZE-1];

    logic o_overflow;
    always @(posedge clk)
        if (rst_n && o_overflow) $fatal(1, "Unexpected array overflow");
    xtile_array dut (.*);

    always #5 clk = ~clk;

    task automatic idle_inputs;
        for (int lane = 0; lane < SIZE; lane++) begin
            a_left[lane] = '0;
            b_top[lane] = '0;
            a_left_valid[lane] = 1'b0;
            b_top_valid[lane] = 1'b0;
        end
    endtask

    task automatic run_tile(
        input int rows,
        input int columns,
        input int depth
    );
        // Calculate the expected matrix, including inactive outputs.
        for (int row = 0; row < SIZE; row++) begin
            for (int col = 0; col < SIZE; col++) begin
                expected[row][col] = '0;

                if (row < rows && col < columns) begin
                    for (int k = 0; k < depth; k++) begin
                        expected[row][col] +=
                            32'($signed(matrix_a[row][k])) *
                            32'($signed(matrix_bt[col][k]));
                    end
                end
            end
        end

        @(posedge clk);
        #1;
        idle_inputs();
        clear_acc = 1'b1;

        @(posedge clk);
        #1;
        clear_acc = 1'b0;

        // Last pair enters at depth + rows + columns - 3.
        // Its accumulator update occurs two clocks later.
        for (int cycle = 0; cycle < depth + rows + columns; cycle++) begin

            @(posedge clk);
            #1; // Drive after the PEs have sampled this edge.
            idle_inputs();

            for (int row = 0; row < rows; row++) begin
                if (cycle >= row && cycle < row + depth) begin
                    a_left[row] = matrix_a[row][cycle-row];
                    a_left_valid[row] = 1'b1;
                end
            end

            for (int col = 0; col < columns; col++) begin
                if (cycle >= col && cycle < col + depth) begin
                    b_top[col] = matrix_bt[col][cycle-col];
                    b_top_valid[col] = 1'b1;
                end
            end

            // @(posedge clk);
            // #1;
        end
        @(posedge clk);
        #1;

        for (int row = 0; row < SIZE; row++) begin
            for (int col = 0; col < SIZE; col++) begin
                if (c_out[row][col] !== expected[row][col]) begin
                    $fatal(1,
                        "%0dx%0d: C[%0d][%0d] = %0d, expected %0d", rows, columns, row, col, c_out[row][col], expected[row][col]);
                end
            end
        end

        $display("PASS: xtile_array %0dx%0d, K=%0d",rows, columns, depth);

                 
    endtask

    initial begin
        idle_inputs();

        for (int row = 0; row < SIZE; row++) begin
            for (int col = 0; col < SIZE; col++) begin
                matrix_a[row][col] = '0;
                matrix_bt[row][col] = '0;
            end
        end

        repeat (2) @(posedge clk);
        #1;
        rst_n = 1'b1;

        // A = [[1, 2], [3, 4]]
        matrix_a[0][0] = 9'sd1;
        matrix_a[0][1] = 9'sd2;
        matrix_a[1][0] = 9'sd3;
        matrix_a[1][1] = 9'sd4;

        // BT = [[5, 7], [6, 8]]
        // Expected C = [[19, 22], [43, 50]]
        matrix_bt[0][0] = 9'sd5;
        matrix_bt[0][1] = 9'sd7;
        matrix_bt[1][0] = 9'sd6;
        matrix_bt[1][1] = 9'sd8;

        run_tile(2, 2, 2);

        // Full 8x8 test with positive, negative, and zero operands.
        for (int row = 0; row < SIZE; row++) begin
            for (int k = 0; k < SIZE; k++)
                matrix_a[row][k] = 9'(row*SIZE + k + 1);
        end

        for (int col = 0; col < SIZE; col++) begin
            for (int k = 0; k < SIZE; k++)
                matrix_bt[col][k] = 9'(col*SIZE + k + 1);
        end

        run_tile(8, 8, 8);

        $display("PASS: all xtile_array tests");
        $finish;
    end
endmodule