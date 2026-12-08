`timescale 1ns/1ps
module tb_xrequant_reg_execute_mul2;
    logic clk=1'b0;
    always #5 clk=~clk;
    logic reset=1'b1, InstrValidE=1'b0, XReqInstrE=1'b0;
    logic InstrValidM=1'b0, XReqInstrM=1'b0;
    logic [31:0] XReqInsnE=32'b0;
    logic [63:0] ForwardedSrcAE=64'b0, ForwardedSrcBE=64'b0, PCE=64'h80000000;
    logic hold_e=1'b0, hold_m=1'b0, StallM, StallE;
    logic TrapM=1'b0, RetM=1'b0, CSRWriteFenceM=1'b0;
    logic XReqBusyE, XReqFaultM, XReqStallM;
    logic [63:0] XReqResultE, result_m=64'b0;
    logic [4:0] XReqFaultCauseM;
    integer checks=0, cancellations=0;
    assign StallM=hold_m || (XReqStallM && !TrapM);
    assign StallE=hold_e || StallM || XReqBusyE;
    xrequant_reg_execute dut (.*);
    always @(posedge clk) begin
        if (reset || TrapM || RetM || CSRWriteFenceM) begin
            InstrValidM<=1'b0; XReqInstrM<=1'b0; result_m<=64'b0;
        end else if (!StallM) begin
            InstrValidM<=!StallE && InstrValidE;
            XReqInstrM<=!StallE && InstrValidE && XReqInstrE;
            result_m<=!StallE && InstrValidE ? XReqResultE : 64'b0;
        end
    end
    task automatic tick;
        @(posedge clk); #1;
    endtask
    task automatic put(input logic [2:0] op, input logic [63:0] a,b);
        @(negedge clk); InstrValidE=1'b1; XReqInstrE=1'b1;
        case (op)
            3'd0: XReqInsnE=32'h0000805b;
            3'd1: XReqInsnE=32'h0020905b;
            3'd2: XReqInsnE=32'h0020a1db;
            default: XReqInsnE=32'h0020b1db;
        endcase
        ForwardedSrcAE=a; ForwardedSrcBE=b; #1;
    endtask
    task automatic bubble;
        @(negedge clk); InstrValidE=1'b0; XReqInstrE=1'b0;
    endtask
    task automatic drain;
        bubble(); tick(); tick();
        if (XReqFaultM) $fatal(1,"Unexpected fault in drain");
    endtask
    task automatic restart;
        @(negedge clk); reset=1'b1; InstrValidE=1'b0; XReqInstrE=1'b0;
        hold_m=1'b0; hold_e=1'b0; TrapM=1'b0; RetM=1'b0; CSRWriteFenceM=1'b0;
        tick(); tick();
        @(negedge clk); reset=1'b0;
    endtask
    task automatic setup(input logic [63:0] cfg,zin,zout);
        put(3'd0,cfg,64'b0); if (XReqBusyE) $fatal(1,"CFG busy"); tick();
        put(3'd1,zin,zout); if (XReqBusyE) $fatal(1,"ZP busy"); tick();
    endtask
    task automatic convert(input logic [2:0] op, input logic [63:0] a,b,expected,
                           input bit multiplying, input logic [4:0] cause);
        put(op,a,b);
        if (XReqBusyE !== multiplying) $fatal(1,"Wrong first-cycle busy");
        if (multiplying) begin
            if (XReqResultE !== 64'b0) $fatal(1,"Exposed partial result");
            tick();
            if (InstrValidM || XReqBusyE) $fatal(1,"First cycle did not bubble M / more than two cycles");
        end
        if (XReqResultE !== expected) $fatal(1,"Result got=%h expected=%h",XReqResultE,expected);
        tick();
        if (!InstrValidM || result_m !== expected || XReqFaultM !== (cause!=5'd0) ||
            XReqFaultCauseM !== cause) $fatal(1,"Incorrect result/fault entering M");
        checks++;
    endtask
    task automatic recover;
        bubble();
        repeat (3) begin tick(); if (!XReqFaultM) $fatal(1,"Lost precise fault"); end
        @(negedge clk); TrapM=1'b1;
        #1; if (!XReqFaultM) $fatal(1,"Combinationally erased M fault");
        tick(); if (XReqFaultM) $fatal(1,"Trap did not consume fault");
        @(negedge clk); TrapM=1'b0;
    endtask
    initial begin
        restart();
        convert(3'd2,64'd20,64'd3,64'b0,1'b0,5'd2); recover();
        // Both initialization orders; pending ZP and CFG must be forwarded
        // and captured even though the older M setup completes at partial capture.
        setup(64'd26,64'b0,-64'sd5);
        convert(3'd3,64'h0000002800000014,64'd3,64'h0a03,1'b1,5'd0); drain();
        restart();
        put(3'd1,64'b0,-64'sd5); tick();
        put(3'd0,64'd26,64'b0); tick();
        convert(3'd2,64'd20,64'd3,64'd3,1'b1,5'd0); drain();
        // Every scalar mode; both-round mode4 uses exactly the same two E cycles.
        setup(64'd8,64'b0,64'b0);
        convert(3'd2,64'd20,64'hdeadbeef,64'd10,1'b0,5'd0); drain();
        setup(64'd9,64'b0,64'b0);
        convert(3'd2,64'd20,64'd3,64'd30,1'b1,5'd0); drain();
        setup(64'd10,64'b0,64'b0);
        convert(3'd2,64'd20,64'd3,64'd30,1'b1,5'd0);
        convert(3'd2,64'd40,64'd3,64'd60,1'b1,5'd0); drain();
        setup(64'd11,64'd10,64'b0);
        convert(3'd2,64'd20,64'd3,64'd15,1'b1,5'd0); drain();
        setup(64'd12,64'b0,64'b0);
        convert(3'd3,64'hfffffffe00000001,64'h40000000,64'hff01,1'b1,5'd0); drain();
        // Completed partials/metadata must ignore changing live forwarding buses
        // throughout E holds and M backpressure, then advance once.
        setup(64'd26,64'b0,-64'sd5);
        put(3'd2,64'd20,64'd3); tick();
        @(negedge clk); hold_e=1'b1; ForwardedSrcAE=64'd400; ForwardedSrcBE=64'd90;
        repeat (3) begin tick(); if (XReqBusyE || XReqResultE !== 64'd3 || InstrValidM) $fatal(1,"Lost held partials"); end
        @(negedge clk); hold_m=1'b1; hold_e=1'b0;
        repeat (3) begin tick(); if (XReqBusyE || XReqResultE !== 64'd3) $fatal(1,"M hold changed result"); end
        @(negedge clk); hold_m=1'b0; tick();
        if (result_m !== 64'd3) $fatal(1,"Held result not advanced");
        checks++; drain();
        // Pending stalled setup must not issue until M can complete. Cancelling
        // it leaves retained settings intact (CFG 26, not pending CFG 10).
        put(3'd0,64'd10,64'b0); tick();
        @(negedge clk); hold_m=1'b1;
        put(3'd2,64'd20,64'd3);
        repeat (3) begin tick(); if (!XReqBusyE) $fatal(1,"Issued under older M stall"); end
        @(negedge clk); TrapM=1'b1; InstrValidE=1'b0; XReqInstrE=1'b0; tick();
        @(negedge clk); TrapM=1'b0; hold_m=1'b0;
        convert(3'd2,64'd20,64'd3,64'd3,1'b1,5'd0); drain();
        // Release an older M stall: operands are captured at issue, not while
        // blocked; the pending CFG commits while E receives its single bubble.
        put(3'd0,64'd10,64'b0); tick();
        @(negedge clk); hold_m=1'b1;
        put(3'd2,64'd40,64'd3);
        repeat (2) begin tick(); if (!XReqBusyE) $fatal(1,"Started before M release"); end
        @(negedge clk); ForwardedSrcAE=64'd20; hold_m=1'b0;
        tick();
        if (XReqBusyE || InstrValidM || XReqResultE !== 64'd25) $fatal(1,"M release lost forwarded config / latest operands");
        tick(); if (result_m !== 64'd25) $fatal(1,"Released result lost");
        checks++; drain();
        setup(64'd26,64'b0,-64'sd5); drain();
        // Cancel both before and after the partial-product edge, for each older
        // redirect. A fresh conversion afterwards must not inherit stale state.
        for (integer kind=0;kind<3;kind++) begin
            for (integer phase=0;phase<2;phase++) begin
                put(3'd2,64'd40,64'd3);
                if (phase==1) begin tick(); @(negedge clk); end
                if (kind==0) TrapM=1'b1;
                else if (kind==1) RetM=1'b1;
                else CSRWriteFenceM=1'b1;
                #1; if (XReqBusyE || XReqResultE !== 64'b0) $fatal(1,"Redirect exposed operation");
                tick();
                if (InstrValidM || XReqFaultM) $fatal(1,"Cancelled operation entered M");
                @(negedge clk); TrapM=1'b0; RetM=1'b0; CSRWriteFenceM=1'b0;
                InstrValidE=1'b0; XReqInstrE=1'b0;
                convert(3'd2,64'd20,64'd3,64'd3,1'b1,5'd0); drain(); cancellations++;
            end
        end
        // Overflow in lane1 must suppress the whole packed result and trap in M.
        setup(64'd10,64'b0,64'b0);
        convert(3'd3,64'h0000000200000001,64'h4000000000000000,64'b0,1'b1,5'd25); recover();
        // Encoded x0 overrides deliberately noisy input buses.
        put(3'd2,64'd20,64'd3); XReqInsnE=32'h002021db; #1;
        tick(); if (XReqResultE !== 64'b0) $fatal(1,"Noisy x0 affected product");
        tick(); drain(); checks++;
        // Invalid multiplier is rejected before partial issue.
        setup(64'd12,64'b0,64'b0);
        convert(3'd2,64'd20,64'b0,64'b0,1'b0,5'd2); recover();
        // Reset cancels a captured multiplication and clears retained setup.
        setup(64'd26,64'b0,-64'sd5);
        put(3'd2,64'd20,64'd3); tick(); restart();
        convert(3'd2,64'd20,64'd3,64'b0,1'b0,5'd2); recover(); cancellations++;
        $display("PASS: two-cycle E integration, %0d directed checks, %0d cancellations; mode0=1 E cycle, modes1-4=2 E cycles",checks,cancellations);
        $finish;
    end
    initial begin #200000; $fatal(1,"Watchdog"); end
endmodule
