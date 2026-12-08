`timescale 1ns/1ps

module tb_xrequant_unit #(
    parameter string VECTOR_FILE = "vectors.hex"
);
    logic clk = 1'b0;
    always #5 clk = ~clk;

    logic rst_n = 1'b0;
    logic i_input_valid = 1'b0;
    logic o_input_ready;
    logic [63:0] i_input_data = 64'd0;
    logic [2:0] i_mode = 3'd0;
    logic [5:0] i_shift = 6'd0;
    logic signed [63:0] i_multiplier = 64'sd0;
    logic signed [31:0] i_input_zp = 32'sd0;
    logic signed [31:0] i_output_zp = 32'sd0;
    logic o_output_valid;
    logic i_output_ready = 1'b0;
    logic [31:0] o_output_data;
    logic o_output_error;

    xrequant_unit dut (
        .clk(clk),
        .rst_n(rst_n),
        .i_input_valid(i_input_valid),
        .o_input_ready(o_input_ready),
        .i_input_data(i_input_data),
        .i_mode(i_mode),
        .i_shift(i_shift),
        .i_multiplier(i_multiplier),
        .i_input_zp(i_input_zp),
        .i_output_zp(i_output_zp),
        .o_output_valid(o_output_valid),
        .i_output_ready(i_output_ready),
        .o_output_data(o_output_data),
        .o_output_error(o_output_error)
    );

    integer accepted = 0;
    integer completed = 0;
    integer vector_count = 0;
    integer errors_checked = 0;
    integer successes_checked = 0;
    integer held_cycles = 0;
    integer mode_checked [0:7];
    integer mode_success [0:4];
    integer mode_error [0:4];
    integer fd;
    integer fields;
    integer unused_plusarg;
    string vector_path;
    string tag;
    logic [2:0] v_mode;
    logic [5:0] v_shift;
    logic [63:0] v_data;
    logic signed [63:0] v_multiplier;
    logic signed [31:0] v_zin;
    logic signed [31:0] v_zout;
    logic [31:0] v_expected;
    logic v_error;

    // Count actual handshakes, including requests deliberately aborted by reset.
    always @(posedge clk) begin
        if (rst_n) begin
            if (i_input_valid && o_input_ready) accepted = accepted + 1;
            if (o_output_valid && i_output_ready) completed = completed + 1;
            if ((o_input_ready !== 1'b0) && (o_input_ready !== 1'b1))
                $fatal(1, "Unknown input ready");
            if ((o_output_valid !== 1'b0) && (o_output_valid !== 1'b1))
                $fatal(1, "Unknown output valid");
            if (o_output_valid && o_input_ready)
                $fatal(1, "Single-request unit accepted input while holding a result");
        end
    end

    task automatic reset_unit;
        @(negedge clk);
        rst_n = 1'b0;
        i_input_valid = 1'b0;
        i_output_ready = 1'b0;
        #1;
        if ((o_input_ready !== 1'b0) || (o_output_valid !== 1'b0) ||
            (o_output_error !== 1'b0) || (o_output_data !== 32'd0))
            $fatal(1, "Interface not inactive during reset");
        repeat (2) @(negedge clk);
        rst_n = 1'b1;
        @(negedge clk);
        if ((o_input_ready !== 1'b1) || (o_output_valid !== 1'b0))
            $fatal(1, "Unit did not return to idle after reset");
    endtask

    task automatic abort_with_reset(input bit at_result);
        integer clocks_waited;
        @(negedge clk);
        i_input_data = 64'd100;
        i_mode = 3'd2;
        i_shift = 6'd2;
        i_multiplier = 64'sd3;
        i_input_zp = 32'sd0;
        i_output_zp = -32'sd5;
        i_input_valid = 1'b1;
        i_output_ready = 1'b0;
        if (o_input_ready !== 1'b1) $fatal(1, "Abort test did not start idle");
        @(posedge clk);
        @(negedge clk);
        i_input_valid = 1'b0;
        if (at_result) begin
            clocks_waited = 0;
            while (o_output_valid !== 1'b1) begin
                @(negedge clk);
                clocks_waited = clocks_waited + 1;
                if (clocks_waited > 20) $fatal(1, "Abort-at-result timeout");
            end
            repeat (3) @(negedge clk);
        end
        reset_unit();
        repeat (12) begin
            @(negedge clk);
            if (o_output_valid !== 1'b0) $fatal(1, "Aborted request produced a result after reset");
        end
    endtask

    task automatic run_vector;
        integer clocks_waited;
        integer stall_count;
        bit ready_early;
        logic [31:0] held_data;
        logic held_error;
        ready_early = ((vector_count % 7) == 0);
        stall_count = ready_early ? 0 : (vector_count % 5);

        @(negedge clk);
        if ((o_input_ready !== 1'b1) || (o_output_valid !== 1'b0))
            $fatal(1, "%s: expected idle before request", tag);
        i_input_valid = 1'b1;
        i_input_data = v_data;
        i_mode = v_mode;
        i_shift = v_shift;
        i_multiplier = v_multiplier;
        i_input_zp = v_zin;
        i_output_zp = v_zout;
        i_output_ready = ready_early;
        @(posedge clk);
        @(negedge clk);

        // Change EVERY input after acceptance. Some vectors also present a
        // second request while busy; it must not be accepted.
        i_input_valid = ((vector_count % 2) == 0);
        i_input_data = ~v_data;
        i_mode = 3'd7;
        i_shift = 6'd0;
        i_multiplier = ~v_multiplier;
        i_input_zp = ~v_zin;
        i_output_zp = ~v_zout;

        clocks_waited = 0;
        while (o_output_valid !== 1'b1) begin
            if (o_input_ready !== 1'b0)
                $fatal(1, "%s: input ready asserted while busy", tag);
            @(negedge clk);
            clocks_waited = clocks_waited + 1;
            if (clocks_waited > 20) $fatal(1, "%s: result timeout", tag);
        end
        if (o_input_ready !== 1'b0) $fatal(1, "%s: input ready during result", tag);
        if (o_output_error !== v_error)
            $fatal(1, "%s: mode=%0d shift=%0d raw=%h mul=%h ZP=%h/%h error=%b expected=%b",
                   tag, v_mode, v_shift, v_data, v_multiplier, v_zin, v_zout, o_output_error, v_error);
        if (!v_error && (o_output_data !== v_expected))
            $fatal(1, "%s: mode=%0d shift=%0d data=%h expected=%h",
                   tag, v_mode, v_shift, o_output_data, v_expected);
        held_data = o_output_data;
        held_error = o_output_error;
        repeat (stall_count) begin
            @(posedge clk);
            @(negedge clk);
            if ((o_output_valid !== 1'b1) || (o_output_data !== held_data) ||
                (o_output_error !== held_error) || (o_input_ready !== 1'b0))
                $fatal(1, "%s: response changed under backpressure", tag);
            held_cycles = held_cycles + 1;
        end
        // Release the response; remove the unaccepted busy-time request.
        i_input_valid = 1'b0;
        i_output_ready = 1'b1;
        @(posedge clk);
        @(negedge clk);
        i_output_ready = 1'b0;
        if ((o_output_valid !== 1'b0) || (o_input_ready !== 1'b1) ||
            (o_output_error !== 1'b0) || (o_output_data !== 32'd0))
            $fatal(1, "%s: response not consumed correctly", tag);
        mode_checked[v_mode] = mode_checked[v_mode] + 1;
        if (v_error) begin
            errors_checked = errors_checked + 1;
            if (v_mode <= 3'd4) mode_error[v_mode] = mode_error[v_mode] + 1;
        end else begin
            successes_checked = successes_checked + 1;
            mode_success[v_mode] = mode_success[v_mode] + 1;
        end
        vector_count = vector_count + 1;
    endtask

    initial begin
        // Both the CLI plusarg and a Vivado top-level parameter are supported.
        vector_path = VECTOR_FILE;
        unused_plusarg = $value$plusargs("XREQUANT_VECTORS=%s", vector_path);
        for (integer index = 0; index < 8; index = index + 1) mode_checked[index] = 0;
        for (integer index = 0; index < 5; index = index + 1) begin
            mode_success[index] = 0;
            mode_error[index] = 0;
        end
        reset_unit();
        abort_with_reset(1'b0);
        abort_with_reset(1'b1);
        fd = $fopen(vector_path, "r");
        if (fd == 0) $fatal(1, "Cannot open %s. Run generate_vectors.py or set VECTOR_FILE.", vector_path);
        while (!$feof(fd)) begin
            fields = $fscanf(fd, "%h %h %h %h %h %h %h %h %s\n",
                             v_mode, v_shift, v_data, v_multiplier, v_zin, v_zout,
                             v_expected, v_error, tag);
            if (fields == 9) run_vector();
            else if ((fields != -1) && (fields != 0))
                $fatal(1, "Malformed vector after case %0d: fields=%0d", vector_count, fields);
            else if (!$feof(fd)) $fatal(1, "Unreadable vector file after case %0d", vector_count);
        end
        $fclose(fd);
        if (vector_count < 1000) $fatal(1, "Expected full vector suite, found %0d", vector_count);
        if ((accepted != vector_count + 2) || (completed != vector_count))
            $fatal(1, "Handshake count mismatch accepted=%0d completed=%0d vectors=%0d", accepted, completed, vector_count);
        for (integer mode = 0; mode < 5; mode = mode + 1) begin
            if ((mode_success[mode] == 0) || (mode_error[mode] == 0))
                $fatal(1, "Missing success or rejection coverage for mode %0d", mode);
            $display("PASS: mode %0d, cases=%0d success=%0d errors=%0d",
                     mode, mode_checked[mode], mode_success[mode], mode_error[mode]);
        end
        $display("PASS: reset during computation and while holding a result");
        $display("PASS: input snapshot, busy request rejection, ready-high responses, stalls=%0d", held_cycles);
        $display("PASS: xrequant_unit, vectors=%0d success=%0d errors=%0d", vector_count, successes_checked, errors_checked);
        $finish;
    end

`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xrequant_unit.fst");
        $dumpvars(0, tb_xrequant_unit);
    end
`endif

    initial begin
        #10000000;
        $fatal(1, "Global watchdog timeout");
    end
endmodule
