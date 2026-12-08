`timescale 1ns/1ps

module tb_xrequant_cfg_reg;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic rst_n = 1'b0;
    logic i_cfg_we = 1'b0;
    logic [63:0] i_cfg_data_in = 64'd0;
    logic o_cfg_data_ok;
    logic o_cfg_written;
    logic [63:0] o_cfg_data_out;
    logic [2:0] o_mode;
    logic [5:0] o_shift;
    logic [31:0] o_count;
    logic [63:0] expected_cfg = 64'd0;
    logic expected_written = 1'b0;
    integer checks = 0;

    xrequant_cfg_reg dut (
        .clk(clk), .rst_n(rst_n),
        .i_cfg_we(i_cfg_we), .i_cfg_data_in(i_cfg_data_in),
        .o_cfg_data_ok(o_cfg_data_ok),
        .o_cfg_written(o_cfg_written), .o_cfg_data_out(o_cfg_data_out),
        .o_mode(o_mode), .o_shift(o_shift), .o_count(o_count)
    );

    function automatic logic [63:0] cfg(input logic [2:0] mode,
                                        input logic [5:0] shift,
                                        input logic [31:0] count);
        return {23'd0, count, shift, mode};
    endfunction

    function automatic bit legal(input logic [63:0] payload);
        if (payload[63:41] != 23'd0 || payload[40:9] == 32'd0) return 1'b0;
        case (payload[2:0])
            3'd0, 3'd1, 3'd2, 3'd3: return payload[8:3] >= 6'd1;
            3'd4: return payload[8:3] <= 6'd31;
            default: return 1'b0;
        endcase
    endfunction

    task automatic check_saved;
        if ((o_cfg_data_out !== expected_cfg) || (o_cfg_written !== expected_written) ||
            (o_mode !== expected_cfg[2:0]) || (o_shift !== expected_cfg[8:3]) ||
            (o_count !== expected_cfg[40:9]))
            $fatal(1, "CFG retention mismatch got=%h/%b expected=%h/%b",
                   o_cfg_data_out, o_cfg_written, expected_cfg, expected_written);
    endtask

    task automatic apply(input logic [63:0] payload, input bit write_enable);
        @(negedge clk);
        i_cfg_data_in = payload;
        i_cfg_we = write_enable;
        #1;
        if (o_cfg_data_ok !== legal(payload))
            $fatal(1, "CFG legality mismatch payload=%h we=%b", payload, write_enable);
        check_saved();
        @(posedge clk);
        if (write_enable && legal(payload)) begin
            expected_cfg = payload;
            expected_written = 1'b1;
        end
        #1;
        check_saved();
        checks = checks + 1;
    endtask

    task automatic reset_cfg;
        @(negedge clk);
        rst_n = 1'b0;
        i_cfg_we = 1'b1;
        i_cfg_data_in = cfg(3'd2, 6'd39, 32'd4096);
        expected_cfg = 64'd0;
        expected_written = 1'b0;
        #1;
        check_saved();
        repeat (2) @(negedge clk);
        i_cfg_we = 1'b0;
        rst_n = 1'b1;
        @(negedge clk);
        check_saved();
    endtask

    initial begin
        reset_cfg();
        apply(cfg(3'd2, 6'd0, 32'd1), 1'b1); // Invalid before first valid write
        apply(cfg(3'd2, 6'd39, 32'd4096), 1'b0); // Valid payload, no write
        for (integer mode = 0; mode < 8; mode = mode + 1) begin
            for (integer shift = 0; shift < 64; shift = shift + 1) begin
                apply(cfg(3'(mode), 6'(shift), 32'd1), 1'b1);
                apply(cfg(3'(mode), 6'(shift), 32'hffffffff), 1'b1);
                apply(cfg(3'(mode), 6'(shift), 32'd0), 1'b1);
            end
        end
        apply(cfg(3'd2, 6'd39, 32'd4096), 1'b1);
        for (integer reserved = 41; reserved < 64; reserved = reserved + 1) begin
            apply(cfg(3'd2, 6'd39, 32'd4096) | (64'd1 << reserved), 1'b1);
            apply(cfg(3'd2, 6'd39, 32'd4096) | (64'd1 << reserved), 1'b0);
        end
        for (integer index = 0; index < 32; index = index + 1)
            apply(cfg(3'd3, 6'd63, 32'd1 << index), 1'b1);
        repeat (5) apply(cfg(3'd0, 6'd1, 32'd17), 1'b0);
        reset_cfg();
        apply(cfg(3'd4, 6'd0, 32'd1), 1'b1);
        apply(cfg(3'd4, 6'd32, 32'd99), 1'b1);
        apply(cfg(3'd1, 6'd63, 32'h80000000), 1'b1);
        $display("PASS: xrequant_cfg_reg, checks=%0d; all modes/shifts, count bits, reserved bits, holds, reset", checks);
        $finish;
    end

`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xrequant_cfg_reg.fst");
        $dumpvars(0, tb_xrequant_cfg_reg);
    end
`endif
    initial begin
        #1000000;
        $fatal(1, "CFG global watchdog timeout");
    end
endmodule
