`timescale 1ns/1ps
module tb_xrequant_reg_execute_comb;
    logic clk = 1'b0;
    always #5 clk = ~clk;
    logic reset = 1'b1;
    logic InstrValidE = 1'b0, InstrValidM = 1'b0;
    logic XReqInstrE = 1'b0, XReqInstrM = 1'b0;
    logic [31:0] XReqInsnE = 32'b0;
    logic [63:0] ForwardedSrcAE = 64'b0, ForwardedSrcBE = 64'b0, PCE = 64'h80000000;
    logic StallE, StallM, hold_e = 1'b0, hold_m = 1'b0;
    logic TrapM = 1'b0, RetM = 1'b0, CSRWriteFenceM = 1'b0;
    logic XReqBusyE, XReqFaultM, XReqStallM;
    logic [63:0] XReqResultE, result_m = 64'b0;
    logic [4:0] XReqFaultCauseM;
    integer checks = 0;
    assign StallM = hold_m || (XReqStallM && !TrapM);
    assign StallE = hold_e || StallM;
    xrequant_reg_execute dut (.*);
    // Model the core's M-slot validity/result registers independently of DUT
    // metadata. An advancing M behind a held E gets a bubble.
    always @(posedge clk) begin
        if (reset || TrapM || RetM || CSRWriteFenceM) begin
            InstrValidM <= 1'b0; XReqInstrM <= 1'b0; result_m <= 64'b0;
        end else if (!StallM) begin
            InstrValidM <= !StallE && InstrValidE;
            XReqInstrM <= !StallE && InstrValidE && XReqInstrE;
            result_m <= !StallE && InstrValidE ? XReqResultE : 64'b0;
        end
    end
    function automatic logic [31:0] instruction(input logic [2:0] op);
        case (op)
            3'd0: instruction=32'h0000805b;
            3'd1: instruction=32'h0020905b;
            3'd2: instruction=32'h0020a1db;
            default: instruction=32'h0020b1db;
        endcase
    endfunction
    task automatic edge_tick;
        @(posedge clk); #1;
        if (XReqBusyE !== 1'b0) $fatal(1,"Combinational E path asserted busy");
    endtask
    task automatic place(input logic [2:0] op, input logic [63:0] a,b,expected);
        @(negedge clk);
        InstrValidE=1'b1; XReqInstrE=1'b1; XReqInsnE=instruction(op);
        ForwardedSrcAE=a; ForwardedSrcBE=b;
        #1;
        if (XReqResultE !== expected || XReqBusyE)
            $fatal(1,"E result op=%0d got=%h expected=%h",op,XReqResultE,expected);
        checks++;
    endtask
    task automatic bubble;
        @(negedge clk); InstrValidE=1'b0; XReqInstrE=1'b0;
    endtask
    task automatic drain;
        bubble(); edge_tick(); edge_tick();
        if (XReqFaultM) $fatal(1,"Unexpected fault while draining");
    endtask
    task automatic reset_all;
        @(negedge clk); reset=1'b1; InstrValidE=1'b0; XReqInstrE=1'b0;
        hold_e=1'b0; hold_m=1'b0; TrapM=1'b0; RetM=1'b0; CSRWriteFenceM=1'b0;
        edge_tick(); edge_tick();
        @(negedge clk); reset=1'b0;
    endtask
    task automatic fault_and_recover(input logic [4:0] cause);
        if (!XReqFaultM || XReqFaultCauseM !== cause || !XReqStallM)
            $fatal(1,"M fault got=%0d expected=%0d",XReqFaultCauseM,cause);
        bubble();
        repeat (3) begin
            edge_tick();
            if (!XReqFaultM || XReqFaultCauseM !== cause) $fatal(1,"Lost stalled M fault");
        end
        @(negedge clk); TrapM=1'b1;
        #1;
        if (!XReqFaultM) $fatal(1,"TrapM erased fault combinationally");
        edge_tick();
        if (XReqFaultM || XReqStallM) $fatal(1,"Fault survived trap entry");
        @(negedge clk); TrapM=1'b0;
        checks++;
    endtask
    task automatic baseline;
        place(3'd0,64'd26,64'b0,64'b0); edge_tick();
        place(3'd1,64'b0,64'hfffffffffffffffb,64'b0); edge_tick();
        place(3'd2,64'd20,64'd3,64'd3); edge_tick(); drain();
    endtask
    initial begin
        reset_all();
        place(3'd2,64'd20,64'd3,64'b0); edge_tick(); fault_and_recover(5'd2);
        // CFG commit + pending-ZP forwarding, then pending-CFG forwarding.
        baseline();
        place(3'd0,64'd10,64'b0,64'b0); edge_tick();
        place(3'd2,64'd20,64'd3,64'd25); edge_tick(); drain();
        // Reverse initialization order: pending CFG must also forward validity.
        reset_all();
        place(3'd1,64'b0,64'hfffffffffffffffb,64'b0); edge_tick();
        place(3'd0,64'd26,64'b0,64'b0); edge_tick();
        place(3'd3,64'h0000002800000014,64'd3,64'h0a03); edge_tick(); drain();

        // Live E operands can change while E is held, as for an ordinary ALU.
        // Only the values at the eventual E->M edge are captured.
        @(negedge clk); hold_e=1'b1;
        place(3'd2,64'd20,64'd3,64'd3);
        @(negedge clk); ForwardedSrcAE=64'd40;
        #1; if (XReqResultE !== 64'd10) $fatal(1,"E forwarding input did not update result");
        edge_tick();
        @(negedge clk); hold_e=1'b0;
        edge_tick();
        @(negedge clk); ForwardedSrcAE=64'hffffffffffffffec;
        #1; if (result_m !== 64'd10 || XReqResultE !== 64'hfffffffffffffff4)
            $fatal(1,"M result changed after capture");
        drain();

        // Older M setup still commits when the held E causes a following bubble.
        place(3'd0,64'd10,64'b0,64'b0); edge_tick();
        @(negedge clk); hold_e=1'b1;
        place(3'd2,64'd20,64'd3,64'd25); edge_tick();
        if (InstrValidM || XReqResultE !== 64'd25) $fatal(1,"M bubble lost older CFG commit");
        @(negedge clk); hold_e=1'b0;
        edge_tick(); drain();

        // A pending stalled M setup can be forwarded without being committed.
        // Cancelling it with TrapM must leave the old retained settings intact.
        baseline();
        place(3'd0,64'd10,64'b0,64'b0); edge_tick();
        @(negedge clk); hold_m=1'b1;
        place(3'd2,64'd20,64'd3,64'd25);
        repeat (3) begin edge_tick(); if (XReqResultE !== 64'd25) $fatal(1,"Lost pending setup forwarding"); end
        @(negedge clk); TrapM=1'b1; InstrValidE=1'b0; XReqInstrE=1'b0;
        edge_tick();
        @(negedge clk); TrapM=1'b0; hold_m=1'b0;
        place(3'd2,64'd20,64'd3,64'd3); edge_tick(); drain();

        // E setup cancelled by an older return/fence redirect must not commit.
        for (integer kind=0;kind<2;kind++) begin
            place(3'd0,64'd10,64'b0,64'b0);
            if (kind==0) RetM=1'b1; else CSRWriteFenceM=1'b1;
            edge_tick();
            @(negedge clk); RetM=1'b0; CSRWriteFenceM=1'b0; InstrValidE=1'b0; XReqInstrE=1'b0;
            place(3'd2,64'd20,64'd3,64'd3); edge_tick(); drain();
        end
        // Illegal CFG and arithmetic faults preserve retained configuration.
        place(3'd0,64'd538,64'b0,64'b0); edge_tick(); fault_and_recover(5'd2);
        place(3'd2,64'd20,64'd3,64'd3); edge_tick(); drain();
        place(3'd0,64'd10,64'b0,64'b0); edge_tick();
        place(3'd3,64'h0000000200000001,64'h4000000000000000,64'b0);
        edge_tick(); fault_and_recover(5'd25);
        // A new SET_ZP forwards immediately; an incompatible value traps.
        place(3'd1,64'd1,64'b0,64'b0); edge_tick();
        place(3'd2,64'd20,64'd3,64'b0); edge_tick(); fault_and_recover(5'd2);
        baseline();
        // x0 is enforced even when forwarding inputs are deliberately noisy.
        @(negedge clk); InstrValidE=1'b1; XReqInstrE=1'b1;
        XReqInsnE=32'h002021db; ForwardedSrcAE=64'd20; ForwardedSrcBE=64'd3;
        #1; if (XReqResultE !== 64'hfffffffffffffffb) $fatal(1,"Noisy x0 source affected result");
        edge_tick(); drain();
        // Mode4 still performs both rounds, with no additional E cycle.
        place(3'd0,64'd12,64'b0,64'b0); edge_tick();
        place(3'd1,64'b0,64'b0,64'b0); edge_tick();
        place(3'd3,64'hfffffffe00000001,64'h40000000,64'hff01); edge_tick(); drain();
        $display("PASS: combinational E integration, %0d directed result/fault checks; forwarding, holds, redirects, recovery",checks);
        $finish;
    end
    initial begin #100000; $fatal(1,"Watchdog"); end
endmodule
