`timescale 1ns/1ps
module tb_xrequant_reg_cfg;
    logic clk, rst_n = 1'b0;
    initial begin clk = 1'b0; forever #5 clk = ~clk; end
    logic cfg_we = 1'b0, zp_we = 1'b0;
    logic [63:0] cfg_data = 64'b0, zin_data = 64'b0, zout_data = 64'b0;
    logic data_ok, cfg_valid, zp_valid;
    logic [2:0] mode_out;
    logic [5:0] shift_out;
    logic signed [31:0] zin_out, zout_out;
    xrequant_reg_cfg dut (
        .clk(clk), .rst_n(rst_n), .i_cfg_we(cfg_we), .i_cfg_data(cfg_data),
        .i_zp_we(zp_we), .i_zin_data(zin_data), .i_zout_data(zout_data),
        .o_cfg_data_ok(data_ok), .o_cfg_valid(cfg_valid), .o_zp_valid(zp_valid),
        .o_mode(mode_out), .o_shift(shift_out), .o_zin(zin_out), .o_zout(zout_out)
    );
    task automatic cfg_check(input logic [63:0] payload, input bit legal);
        logic [2:0] old_mode;
        logic [5:0] old_shift;
        begin
            @(negedge clk);
            old_mode = mode_out; old_shift = shift_out;
            cfg_data = payload; cfg_we = 1'b1;
            #1;
            if (data_ok !== legal) $fatal(1, "CFG acceptance mismatch: %h", payload);
            @(posedge clk); #1;
            if (legal) begin
                if (!cfg_valid || mode_out !== payload[2:0] || shift_out !== payload[8:3])
                    $fatal(1, "CFG write mismatch");
            end else if (mode_out !== old_mode || shift_out !== old_shift)
                $fatal(1, "Rejected CFG changed state");
            @(negedge clk); cfg_we = 1'b0;
        end
    endtask
    initial begin
        #1;
        @(negedge clk); rst_n = 1'b1;
        if (cfg_valid || zp_valid) $fatal(1, "Reset valid flags");
        // SET_ZP can precede CFG; upper bits are ignored.
        @(negedge clk); zp_we = 1'b1;
        zin_data = 64'haaaaaaaa80000000; zout_data = 64'h55555555fffffffb;
        @(posedge clk); #1;
        if (!zp_valid || zin_out !== 32'sh80000000 || zout_out !== -32'sd5)
            $fatal(1, "ZP capture mismatch");
        @(negedge clk); zp_we = 1'b0;
        for (int m = 0; m < 8; m++)
            for (int s = 0; s < 64; s++)
                cfg_check(64'(m) | (64'(s) << 3),
                          m <= 4 && (m == 4 ? s <= 31 : s >= 1));
        for (int b = 9; b < 64; b++) cfg_check(64'd10 | (64'd1 << b), 1'b0);
        if (!zp_valid || zin_out !== 32'sh80000000 || zout_out !== -32'sd5)
            $fatal(1, "CFG writes modified zero points");
        @(negedge clk); cfg_data = 64'd4; cfg_we = 1'b0;
        @(posedge clk); #1;
        if (mode_out !== 3'd4 || shift_out !== 6'd31) $fatal(1, "Write-enable gating");
        @(negedge clk); rst_n = 1'b0; #1;
        if ((cfg_valid !== 1'b0) || (zp_valid !== 1'b0) ||
            (mode_out !== 3'b0) || (shift_out !== 6'b0) ||
            (zin_out !== 32'sd0) || (zout_out !== 32'sd0))
            $fatal(1, "Asynchronous reset mismatch");
        $display("PASS: register CFG/ZP test");
        $finish;
    end
    initial begin #100000; $fatal(1, "Watchdog"); end
endmodule
