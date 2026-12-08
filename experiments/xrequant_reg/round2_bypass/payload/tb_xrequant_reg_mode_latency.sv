`timescale 1ns/1ps
module tb_xrequant_reg_mode_latency;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic rst_n = 1'b0, flush = 1'b0;
    logic req_valid = 1'b0, req_ready, rsp_valid, rsp_ready = 1'b0;
    logic [31:0] req_insn = 32'b0;
    logic [63:0] req_rs1 = 64'b0, req_rs2 = 64'b0;
    logic [4:0] rsp_rd;
    logic [63:0] rsp_data, rsp_tval, rsp_pc;
    logic rsp_wen, rsp_exception;
    logic [5:0] rsp_cause;
    integer timing_checks = 0, cancellations = 0;
    xrequant_reg_top dut (.clk(clk), .rst_n(rst_n), .i_flush(flush),
        .i_req_valid(req_valid), .o_req_ready(req_ready), .i_req_insn(req_insn),
        .i_req_rs1(req_rs1), .i_req_rs2(req_rs2), .i_req_pc(64'h80000000),
        .o_rsp_valid(rsp_valid), .i_rsp_ready(rsp_ready), .o_rsp_rd(rsp_rd),
        .o_rsp_data(rsp_data), .o_rsp_wen(rsp_wen), .o_rsp_exception(rsp_exception),
        .o_rsp_cause(rsp_cause), .o_rsp_tval(rsp_tval), .o_rsp_pc(rsp_pc));

    task automatic quiet;
        if (rsp_valid || {rsp_rd,rsp_data,rsp_tval,rsp_pc,rsp_wen,rsp_exception,rsp_cause} !== '0)
            $fatal(1,"Response must be quiet");
    endtask
    task automatic issue(input logic [31:0] word, input logic [63:0] a, b);
        @(negedge clk);
        if (!req_ready) $fatal(1,"Not ready at issue");
        req_insn = word; req_rs1 = a; req_rs2 = b; req_valid = 1'b1; rsp_ready = 1'b0;
        @(posedge clk); #1;
        if (req_ready) $fatal(1,"Request not accepted");
        @(negedge clk); req_valid = 1'b0;
        req_insn = ~word; req_rs1 = ~a; req_rs2 = ~b;
    endtask
    task automatic wait_and_check(input integer latency, input logic [63:0] expected, input bit writes_rd);
        integer clocks;
        clocks = 0;
        while (!rsp_valid) begin
            @(posedge clk); #1; clocks++;
            if (clocks > 12) $fatal(1,"Response timeout");
        end
        if (clocks != latency) $fatal(1,"Latency %0d expected %0d",clocks,latency);
        if (rsp_data !== expected || rsp_exception || rsp_cause != 0 || rsp_tval != 0 ||
            rsp_pc !== 64'h80000000 || rsp_wen !== writes_rd || rsp_rd !== (writes_rd ? 5'd3 : 5'd0))
            $fatal(1,"Wrong response data=%h expected=%h cause=%0d",rsp_data,expected,rsp_cause);
        repeat (3) begin
            @(posedge clk); #1;
            if (!rsp_valid || req_ready || rsp_data !== expected || rsp_exception)
                $fatal(1,"Response lost under backpressure");
        end
        @(negedge clk); rsp_ready = 1'b1;
        @(posedge clk); #1; quiet();
        if (!req_ready) $fatal(1,"Not idle after commit");
        @(negedge clk); rsp_ready = 1'b0;
    endtask
    task automatic convert(input bit packed_op, input logic [63:0] a, b, expected,
                           input integer latency);
        issue(packed_op ? 32'h0020b1db : 32'h0020a1db,a,b);
        wait_and_check(latency,expected,1'b1);
        timing_checks++;
    endtask
    task automatic test_mode(input logic [2:0] mode, input logic [5:0] shift,
                             input logic signed [31:0] zin, zout, input bit packed_op,
                             input logic [63:0] a,b,expected);
        integer latency;
        latency = (mode == 3'd4) ? 8 : 7;
        issue(32'h0000805b,{55'b0,shift,mode},64'b0);
        wait_and_check(1,64'b0,1'b0);
        issue(32'h0020905b,{{32{zin[31]}},zin},{{32{zout[31]}},zout});
        wait_and_check(1,64'b0,1'b0);
        convert(packed_op,a,b,expected,latency);
        // Cover each old/new execution boundary and a held response. Keep
        // ready low until flush, then assert flush and ready together.
        for (integer delay = 0; delay <= 8; delay++) begin
            issue(packed_op ? 32'h0020b1db : 32'h0020a1db,a,b);
            repeat (delay) begin @(posedge clk); #1; end
            @(negedge clk); flush = 1'b1; rsp_ready = 1'b1;
            #1; quiet();
            @(posedge clk); #1; quiet();
            @(negedge clk); flush = 1'b0; rsp_ready = 1'b0;
            repeat (10) begin
                @(posedge clk); #1; quiet();
                if (!req_ready) $fatal(1,"Stale transaction after cancellation");
            end
            cancellations++;
            // Flush must preserve retained setup and allow immediate reuse.
            convert(packed_op,a,b,expected,latency);
        end
    endtask

    initial begin
        logic [2:0] mode;
        logic [5:0] shift;
        logic signed [31:0] zin, zout;
        logic packed_op;
        logic [63:0] a, b, expected;
        repeat (2) @(posedge clk);
        @(negedge clk); rst_n = 1'b1;
        for (integer test_index = 0; test_index < 9; test_index++) begin
            mode = 3'd2; shift = 6'd3; zin = 32'sd0; zout = -32'sd5;
            packed_op = 1'b0; a = 64'd20; b = 64'd3; expected = 64'd3;
            case (test_index)
                0: begin mode=3'd0; zout=32'sd0; b=64'h7fffffffffffffff; end
                1: mode=3'd1;
                2: mode=3'd2;
                3: begin mode=3'd3; zin=-32'sd7; zout=32'sd0; a=64'hfd; expected=64'd2; end
                4: begin mode=3'd4; shift=6'd1; zout=32'sd0; a=64'd1; b=64'h40000000; expected=64'd1; end
                5: begin mode=3'd4; shift=6'd0; zout=32'sd0; b=64'h40000000; expected=64'd10; end
                6: begin packed_op=1'b1; a=64'h0000002800000014; expected=64'h0a03; end
                7: begin mode=3'd4; shift=6'd1; zout=32'sd0; packed_op=1'b1;
                         a=64'hfffffffe00000001; b=64'h40000000; expected=64'hff01; end
                default: begin mode=3'd4; shift=6'd0; zout=32'sd0; packed_op=1'b1;
                               a=64'h0000002800000014; b=64'h40000000; expected=64'h140a; end
            endcase
            test_mode(mode,shift,zin,zout,packed_op,a,b,expected);
        end
        $display("PASS: mode latency: modes0-3=7 clocks, mode4=8 clocks; %0d conversion checks, %0d cancellations",timing_checks,cancellations);
        $finish;
    end
    initial begin #1000000; $fatal(1,"Global watchdog"); end
endmodule
