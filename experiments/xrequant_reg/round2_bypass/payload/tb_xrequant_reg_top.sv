`timescale 1ns/1ps
module tb_xrequant_reg_top;
    logic clk, rst_n = 1'b0, flush = 1'b0;
    initial begin clk = 1'b0; forever #5 clk = ~clk; end
    logic req_valid = 1'b0, req_ready, rsp_valid, rsp_ready = 1'b0;
    logic [31:0] req_insn = 32'b0;
    logic [63:0] req_rs1 = 64'b0, req_rs2 = 64'b0, req_pc = 64'b0;
    logic [4:0] rsp_rd;
    logic [63:0] rsp_data, rsp_tval, rsp_pc;
    logic rsp_wen, rsp_exception;
    logic [5:0] rsp_cause;
    integer fd, fields, row, responses, cancellations;
    logic [3:0] action;
    logic [31:0] word;
    logic [63:0] a, b, pc, expected;
    logic [5:0] cause;
    logic [7:0] stall;
    time accepted_at;
    logic [2:0] expected_mode;
    string vector_path;
    xrequant_reg_top dut (.clk(clk), .rst_n(rst_n), .i_flush(flush),
        .i_req_valid(req_valid), .o_req_ready(req_ready), .i_req_insn(req_insn),
        .i_req_rs1(req_rs1), .i_req_rs2(req_rs2), .i_req_pc(req_pc),
        .o_rsp_valid(rsp_valid), .i_rsp_ready(rsp_ready), .o_rsp_rd(rsp_rd),
        .o_rsp_data(rsp_data), .o_rsp_wen(rsp_wen), .o_rsp_exception(rsp_exception),
        .o_rsp_cause(rsp_cause), .o_rsp_tval(rsp_tval), .o_rsp_pc(rsp_pc));

    // Track only successfully committed CFG writes from the vector stream.
    // Flushed/rejected setters must not change the expected response schedule.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) expected_mode <= 3'd0;
        else if (!flush && rsp_valid && rsp_ready && !rsp_exception &&
                 (word[14:12] == 3'd0)) expected_mode <= a[2:0];
    end

    task automatic check_quiet;
        if (rsp_valid !== 1'b0 ||
            {rsp_rd, rsp_data, rsp_wen, rsp_exception, rsp_cause, rsp_tval, rsp_pc} !== '0)
            $fatal(1, "Public response not quiet, row %0d", row);
    endtask
    task automatic reset_dut;
        @(negedge clk); req_valid = 1'b0; rsp_ready = 1'b0; rst_n = 1'b0;
        #1; check_quiet();
        @(negedge clk); rst_n = 1'b1;
        @(posedge clk); #1;
        if (req_ready !== 1'b1) $fatal(1, "Not ready after reset");
        check_quiet();
    endtask
    task automatic check_response(input logic [31:0] iw, input logic [63:0] ipc,
                                  input logic [63:0] result, input logic [5:0] error_cause);
        logic expected_wen;
        begin
            expected_wen = (error_cause == 6'd0) && (iw[11:7] != 5'd0) &&
                           ((iw[14:12] == 3'd2) || (iw[14:12] == 3'd3));
            if (rsp_valid !== 1'b1 || rsp_rd !== iw[11:7] || rsp_pc !== ipc ||
                rsp_data !== result || rsp_wen !== expected_wen ||
                rsp_exception !== (error_cause != 6'd0) || rsp_cause !== error_cause ||
                rsp_tval !== ((error_cause != 6'd0) ? {32'b0, iw} : 64'b0))
                $fatal(1, "Response row %0d insn=%h data=%h expected=%h cause=%0d expected=%0d rd=%0d wen=%b pc=%h",
                    row, iw, rsp_data, result, rsp_cause, error_cause, rsp_rd, rsp_wen, rsp_pc);
        end
    endtask
    task automatic issue(input logic [31:0] iw, input logic [63:0] av,
                         input logic [63:0] bv, input logic [63:0] ipc);
        begin
            @(negedge clk);
            if (!req_ready) $fatal(1, "Not idle at issue row %0d", row);
            req_valid = 1'b1; req_insn = iw; req_rs1 = av; req_rs2 = bv; req_pc = ipc;
            rsp_ready = 1'b0;
            @(posedge clk); #1;
            accepted_at = $time;
            if (req_ready) $fatal(1, "Accepted request did not become busy");
            @(negedge clk);
            // Deliberately change sources/instruction and attempt requests while busy.
            req_valid = 1'b1; req_insn = 32'hffffffff;
            req_rs1 = ~av; req_rs2 = ~bv; req_pc = ~ipc;
        end
    endtask
    task automatic await_response;
        integer clocks;
        begin
            clocks = 0;
            while (!rsp_valid) begin
                if (req_ready) $fatal(1, "Ready before response, row %0d", row);
                @(posedge clk); #1;
                clocks++;
                if (clocks > 24) $fatal(1, "Response timeout row %0d", row);
            end
            if (((action == 4'd0) || (action == 4'd6)) && (cause == 6'd0) &&
                ((word[14:12] == 3'd2) || (word[14:12] == 3'd3)) &&
                (($time - accepted_at) != ((expected_mode == 3'd4) ? 80 : 70)))
                $fatal(1, "Successful conversion latency changed, row %0d", row);
        end
    endtask
    task automatic cancel_pending(input bit reset_instead);
        begin
            @(negedge clk); req_valid = 1'b0; rsp_ready = 1'b1;
            if (reset_instead) rst_n = 1'b0;
            else flush = 1'b1;
            #1; check_quiet();
            @(posedge clk); #1; check_quiet();
            @(negedge clk); flush = 1'b0; rst_n = 1'b1; rsp_ready = 1'b0;
            repeat (12) begin
                @(posedge clk); #1; check_quiet();
                if (!req_ready) $fatal(1, "Not idle after cancel row %0d", row);
            end
            cancellations++;
        end
    endtask
    initial begin
        vector_path = "top_vectors.hex";
        if ($value$plusargs("VECTORS=%s", vector_path)) begin end
`ifdef XREQUANT_TRACE
        if ($test$plusargs("TRACE")) begin
            $dumpfile("tb_xrequant_reg_top.fst"); $dumpvars(0, tb_xrequant_reg_top);
        end
`endif
        fd = $fopen(vector_path, "r");
        if (fd == 0) $fatal(1, "Cannot open %s", vector_path);
        row = 0; responses = 0; cancellations = 0;
        reset_dut();
        while ($feof(fd) == 0) begin
            fields = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", action, word, a, b, pc, expected, cause, stall);
            if (fields == 8) begin
                if (action == 4'd1) reset_dut();
                else begin
                    issue(word, a, b, pc);
                    if (action == 4'd6) begin
                        rsp_ready = 1'b1;
                        await_response();
                        check_response(word, pc, expected, cause);
                        @(posedge clk); #1;
                        check_quiet();
                        if (!req_ready) $fatal(1, "Not idle after early-ready commit");
                        @(negedge clk); req_valid = 1'b0; rsp_ready = 1'b0;
                        responses++;
                    end else if ((action == 4'd2) || (action == 4'd4)) begin
                        repeat (int'(stall)) begin @(posedge clk); #1; end
                        cancel_pending(action == 4'd4);
                    end else if ((action == 4'd3) || (action == 4'd5)) begin
                        await_response();
                        repeat (int'(stall)) begin
                            @(posedge clk); #1;
                            if (!rsp_valid || req_ready) $fatal(1, "Lost stalled response");
                        end
                        cancel_pending(action == 4'd5);
                    end else if (action == 4'd0) begin
                        await_response();
                        check_response(word, pc, expected, cause);
                        repeat (int'(stall)) begin
                            @(posedge clk); #1;
                            if (req_ready) $fatal(1, "Accepted attempted request while holding result");
                            check_response(word, pc, expected, cause);
                        end
                        @(negedge clk); req_valid = 1'b0; rsp_ready = 1'b1;
                        @(posedge clk); #1;
                        check_quiet();
                        if (!req_ready) $fatal(1, "Not idle after commit");
                        @(negedge clk); rsp_ready = 1'b0;
                        responses++;
                    end else $fatal(1, "Unknown action %0d", action);
                end
                row++;
            end else if (fields != -1) $fatal(1, "Malformed row %0d fields=%0d", row, fields);
        end
        $fclose(fd);
        if (row == 0) $fatal(1, "No top vectors");
        $display("PASS: instruction top, %0d rows, %0d committed responses, %0d cancellations", row, responses, cancellations);
        $finish;
    end
    initial begin #100000000; $fatal(1, "Global watchdog"); end
endmodule
