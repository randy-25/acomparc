`timescale 1ns/1ps
module tb_xrequant_reg_execute_mul2_vectors;
    logic clk=1'b0;
    always #5 clk=~clk;
    logic reset=1'b1, InstrValidE=1'b0, XReqInstrE=1'b0;
    logic InstrValidM=1'b0, XReqInstrM=1'b0;
    logic [31:0] XReqInsnE=32'b0;
    logic [63:0] ForwardedSrcAE=64'b0, ForwardedSrcBE=64'b0, PCE=64'b0;
    logic hold_m=1'b0, StallM, StallE;
    logic TrapM=1'b0, RetM=1'b0, CSRWriteFenceM=1'b0;
    logic XReqBusyE, XReqFaultM, XReqStallM;
    logic [63:0] XReqResultE, result_m=64'b0;
    logic [4:0] XReqFaultCauseM;
    integer fd, fields, rows=0, checked=0;
    logic [3:0] action;
    logic [31:0] word;
    logic [63:0] a,b,pc,expected;
    logic [5:0] cause;
    logic [7:0] stall;
    string vector_path;
    assign StallM=hold_m || (XReqStallM && !TrapM);
    assign StallE=StallM || XReqBusyE;
    xrequant_reg_execute dut (.*);
    always @(posedge clk) begin
        if (reset || TrapM) begin InstrValidM<=1'b0; XReqInstrM<=1'b0; result_m<=64'b0; end
        else if (!StallM) begin
            InstrValidM<=!StallE && InstrValidE;
            XReqInstrM<=!StallE && InstrValidE && XReqInstrE;
            result_m<=!StallE && InstrValidE ? XReqResultE : 64'b0;
        end
    end
    task automatic reset_all;
        @(negedge clk); reset=1'b1; InstrValidE=1'b0; XReqInstrE=1'b0; hold_m=1'b0; TrapM=1'b0;
        repeat (2) begin @(posedge clk); #1; end
        @(negedge clk); reset=1'b0;
    endtask
    initial begin
        vector_path="top_vectors.hex";
        if ($value$plusargs("VECTORS=%s",vector_path)) begin end
        fd=$fopen(vector_path,"r");
        if (fd==0) $fatal(1,"Cannot open vectors");
        reset_all();
        while (!$feof(fd)) begin
            fields=$fscanf(fd,"%h %h %h %h %h %h %h %h\n",action,word,a,b,pc,expected,cause,stall);
            if (fields==8) begin
                if ((action==4'd1) || (action==4'd4) || (action==4'd5)) reset_all();
                else if ((action==4'd0) || (action==4'd6)) begin
                    @(negedge clk);
                    InstrValidE=1'b1; XReqInstrE=1'b1; XReqInsnE=word;
                    ForwardedSrcAE=a; ForwardedSrcBE=b; PCE=pc;
                    #1;
                    if (XReqBusyE) begin
                        @(posedge clk); #1;
                        if (InstrValidM || XReqBusyE) $fatal(1,"Missing first-cycle bubble / extra multiply cycle");
                    end
                    if (XReqResultE !== expected)
                        $fatal(1,"E vector row%0d got=%h expected=%h",rows,XReqResultE,expected);
                    @(posedge clk); #1;
                    if (result_m !== expected || XReqFaultM !== (cause!=6'd0) ||
                        XReqFaultCauseM !== cause[4:0] || XReqStallM !== (cause!=6'd0))
                        $fatal(1,"M vector row%0d result=%h cause=%0d expected=%0d",rows,result_m,XReqFaultCauseM,cause);
                    if (cause!=6'd0) begin
                        @(negedge clk); InstrValidE=1'b0; XReqInstrE=1'b0;
                        repeat (int'(stall)+1) begin
                            @(posedge clk); #1;
                            if (!XReqFaultM || XReqFaultCauseM !== cause[4:0]) $fatal(1,"Lost M fault");
                        end
                        @(negedge clk); TrapM=1'b1;
                        #1; if (!XReqFaultM) $fatal(1,"Trap combinationally erased fault");
                        @(posedge clk); #1;
                        if (XReqFaultM) $fatal(1,"Fault not cleared at trap edge");
                        @(negedge clk); TrapM=1'b0;
                    end else if (stall!=8'd0) begin
                        @(negedge clk); hold_m=1'b1; InstrValidE=1'b0; XReqInstrE=1'b0;
                        repeat (int'(stall)) begin @(posedge clk); #1; end
                        @(negedge clk); hold_m=1'b0;
                    end
                    checked++;
                end else if ((action!=4'd2) && (action!=4'd3)) $fatal(1,"Unknown action");
                // Cancelled endpoint-only requests have no architectural effect;
                // direct E cancellation is exercised separately by directed tests.
                rows++;
            end else if (fields!=-1) $fatal(1,"Malformed vector row");
        end
        $fclose(fd);
        if (checked==0) $fatal(1,"No checks");
        $display("PASS: two-cycle E vector evaluation, %0d checked operations from %0d protocol rows",checked,rows);
        $finish;
    end
    initial begin #100000000; $fatal(1,"Watchdog"); end
endmodule
