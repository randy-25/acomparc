`timescale 1ns/1ps
module tb_xrequant_reg_blocks;
    logic [2:0] mode;
    logic [63:0] raw, multiplier, value;
    logic signed [31:0] zin, zout;
    logic [5:0] shift;
    logic signed [127:0] probe, product;
    logic signed [63:0] prepared, first_result, second_result;
    logic [63:0] final_result;
    logic first_error, final_error;
    logic [63:0] expected_prepare, expected_first, expected_second, expected_final;
    logic [127:0] expected_product;
    logic expected_first_error, expected_final_error;
    integer fd, fields, count;
    string vector_path;
    xrequant_reg_prepare u_prepare (.i_input(raw), .i_mode(mode), .i_zin(zin), .o_operand(prepared));
    xrequant_reg_multiply u_multiply (.i_operand(prepared), .i_multiplier($signed(multiplier)),
        .i_bypass(mode == 3'd0), .o_product(product));
    xrequant_reg_round_first u_round1 (.i_product(probe), .i_shift(shift),
        .o_result(first_result), .o_error(first_error));
    xrequant_reg_round_second u_round2 (.i_value($signed(value)), .i_shift(shift), .o_result(second_result));
    xrequant_reg_finalize u_finalize (.i_value($signed(value)), .i_mode(mode), .i_zout(zout),
        .o_result(final_result), .o_error(final_error));
    initial begin
        vector_path = "block_vectors.hex";
        if ($value$plusargs("VECTORS=%s", vector_path)) begin end
        fd = $fopen(vector_path, "r");
        if (fd == 0) $fatal(1, "Cannot open %s", vector_path);
        count = 0;
        while ($feof(fd) == 0) begin
            fields = $fscanf(fd, "%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                mode, raw, multiplier, zin, zout, shift, probe, value,
                expected_prepare, expected_product, expected_first, expected_first_error,
                expected_second, expected_final, expected_final_error);
            if (fields == 15) begin
                #1;
                if (prepared !== expected_prepare) $fatal(1, "PREPARE row %0d", count);
                if (product !== expected_product) $fatal(1, "MULTIPLY row %0d", count);
                if (first_error !== expected_first_error || first_result !== expected_first)
                    $fatal(1, "ROUND1 row %0d got %h/%b expected %h/%b", count,
                        first_result, first_error, expected_first, expected_first_error);
                if (second_result !== expected_second) $fatal(1, "ROUND2 row %0d", count);
                if (final_error !== expected_final_error || final_result !== expected_final)
                    $fatal(1, "FINALIZE row %0d", count);
                count++;
            end else if (fields != -1) $fatal(1, "Malformed block vector row %0d fields=%0d", count, fields);
        end
        $fclose(fd);
        if (count == 0) $fatal(1, "No block vectors");
        $display("PASS: arithmetic blocks, %0d independent vectors", count);
        $finish;
    end
endmodule
