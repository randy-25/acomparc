`timescale 1ns/1ps

// Standalone DMA test: behavioral AHB memory + local buffer models.
// No CPU, arbiter, or ram_ahb is instantiated in this first test.
module tb_xtile_dma;
    import cvw::*;

    function automatic cvw_t make_params();
        cvw_t p;
        p = '0;
        p.XLEN = 64;
        p.AHBW = 64;
        p.PA_BITS = 56;
        return p;
    endfunction

    localparam cvw_t P = make_params();
    localparam int COUNT_WIDTH = 16;
    localparam int BUFFER_ADDR_WIDTH = 16;
    localparam int BUS_BYTES = P.AHBW / 8;
    localparam int MEM_BYTES = 4096;
    localparam int BUF_BYTES = 512;
    localparam logic [P.PA_BITS-1:0] BASE = 56'h8000_0000;

    logic clk = 0;
    logic rst_n = 0;
    always #5 clk = ~clk;

    logic i_cmd_valid = 0;
    wire o_cmd_ready;
    logic [P.PA_BITS-1:0] i_cmd_address = '0;
    logic i_cmd_write = 0;
    logic [2:0] i_cmd_size = '0;
    logic [COUNT_WIDTH-1:0] i_cmd_count = '0;
    logic [COUNT_WIDTH-1:0] i_cmd_rows = '0;
    logic [1:0] i_cmd_buffer = '0;
    logic [P.PA_BITS-1:0] i_cmd_row_stride = '0;

    wire o_busy, o_done, o_error;
    wire [1:0] o_buffer_select;
    wire [BUFFER_ADDR_WIDTH-1:0] o_buffer_offset;
    wire [2:0] o_buffer_size;
    wire o_read_valid;
    logic i_read_ready;
    wire [P.AHBW-1:0] o_read_data;
    logic i_write_valid;
    wire o_write_ready;
    logic [P.AHBW-1:0] i_write_data;

    wire [P.PA_BITS-1:0] dma_HADDR;
    wire [1:0] dma_HTRANS;
    wire dma_HWRITE;
    wire [2:0] dma_HSIZE, dma_HBURST;
    wire [3:0] dma_HPROT;
    wire dma_HMASTLOCK;
    wire [P.AHBW-1:0] dma_HWDATA;
    wire [P.XLEN/8-1:0] dma_HWSTRB;
    logic [P.AHBW-1:0] dma_HRDATA;
    logic dma_HREADY, dma_HRESP;

    xtile_dma #(
        .P(P), .COUNT_WIDTH(COUNT_WIDTH),
        .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),
        .INPUT_BUFFER_BYTES(256), .WEIGHT_BUFFER_BYTES(256),
        .OUTPUT_BUFFER_BYTES(512)
    ) dut (.*);

    // Byte-addressed test storage. Physical FPGA buffers may use another layout.
    logic [7:0] memory [0:MEM_BYTES-1];
    logic [7:0] expected_memory [0:MEM_BYTES-1];
    logic [7:0] buffers [0:2][0:BUF_BYTES-1];

    int cycle_count = 0;
    int write_delay = 0;
    int tests_passed = 0;
    int accepted_count = 0;
    int completed_count = 0;
    int delivered_count = 0;
    int supplied_count = 0;

    // Reference command: independent of the DUT's internal registers.
    logic [P.PA_BITS-1:0] ref_address;
    int ref_size, ref_count, ref_rows, ref_stride, ref_buffer;
    bit ref_write;
    int inject_error_beat = -1; // Zero-based transfer index, -1 disables errors.
    bit stalls_enabled = 1;

    function automatic logic [P.PA_BITS-1:0] expected_address(input int beat);
        int byte_offset;
        byte_offset = (beat / ref_count) * ref_stride
                    + (beat % ref_count) * (1 << ref_size);
        return ref_address + P.PA_BITS'(byte_offset);
    endfunction

    // Standalone response mux is implicit here: this model is the only slave.
    bit pending = 0;
    logic [P.PA_BITS-1:0] pending_address;
    logic [2:0] pending_size;
    bit pending_write, pending_error, error_second_cycle;
    int wait_left = 0;

    always_comb begin
        dma_HREADY = 1'b1;
        dma_HRESP = 1'b0;
        dma_HRDATA = '0;
        if (pending) begin
            dma_HREADY = (wait_left == 0) &&
                         (!pending_error || error_second_cycle);
            dma_HRESP = pending_error && (wait_left == 0);
            // Like the CV-Wally RAM, return the full bus word. DMA selects lanes.
            if (!pending_write) begin
                for (int lane = 0; lane < BUS_BYTES; lane++) begin
                    dma_HRDATA[8*lane +: 8] =
                        memory[(int'(pending_address - BASE) / BUS_BYTES)
                               * BUS_BYTES + lane];
                end
            end
        end
    end

    // Testbench memory responder. A transfer's address is saved for its data phase.
    always @(posedge clk) begin
        if (!rst_n) begin
            pending <= 0;
            wait_left <= 0;
            error_second_cycle <= 0;
        end else begin
            if (pending) begin
                if (wait_left != 0) begin
                    wait_left <= wait_left - 1;
                end else if (pending_error && !error_second_cycle) begin
                    // First error cycle: HRESP=1, HREADY=0.
                    error_second_cycle <= 1;
                end else begin
                    // Successful completion, or second error cycle (HREADY=1).
                    completed_count = completed_count + 1;
                    if (pending_write && !pending_error) begin
                        for (int lane = 0; lane < BUS_BYTES; lane++) begin
                            bit active_lane;
                            active_lane =
                                (lane >= (int'(pending_address - BASE) % BUS_BYTES)) &&
                                (lane < (int'(pending_address - BASE) % BUS_BYTES)
                                        + (1 << pending_size));
                            if (dma_HWSTRB[lane] !== active_lane)
                                $fatal(1, "Incorrect write strobe on lane %0d", lane);
                            if (active_lane)
                                memory[(int'(pending_address - BASE) / BUS_BYTES)
                                       * BUS_BYTES + lane] <= dma_HWDATA[8*lane +: 8];
                        end
                    end
                    pending <= 0;
                end
            end

            if (dma_HREADY && dma_HTRANS[1]) begin
                if (pending)
                    $fatal(1, "This first DMA must not overlap outstanding transfers");
                if ((dma_HTRANS !== 2'b10) || (dma_HBURST !== 3'b000) ||
                    (dma_HPROT !== 4'b0011) || dma_HMASTLOCK)
                    $fatal(1, "Unexpected AHB control outputs");
                if ((accepted_count >= ref_count * ref_rows) ||
                    (dma_HADDR !== expected_address(accepted_count)) ||
                    (dma_HSIZE !== 3'(ref_size)) || (dma_HWRITE !== ref_write))
                    $fatal(1, "AHB request %0d: address=%h expected=%h",
                           accepted_count, dma_HADDR, expected_address(accepted_count));
                if ((dma_HADDR < BASE) ||
                    ((dma_HADDR - BASE) + P.PA_BITS'(1 << dma_HSIZE) > P.PA_BITS'(MEM_BYTES)))
                    $fatal(1, "Test memory address out of range");

                pending <= 1;
                pending_address <= dma_HADDR;
                pending_size <= dma_HSIZE;
                pending_write <= dma_HWRITE;
                pending_error <= (accepted_count == inject_error_beat);
                error_second_cycle <= 0;
                wait_left <= stalls_enabled ? (accepted_count % 3) + 1 : 0;
                accepted_count = accepted_count + 1;
            end
        end
    end

    // Buffer responder: delay reads from C and periodically backpressure A/BT loads.
    always @(posedge clk) begin
        if (!rst_n) begin
            cycle_count <= 0;
            write_delay <= 0;
        end else begin
            cycle_count <= cycle_count + 1;
            if (o_write_ready)
                write_delay <= write_delay + 1;
            else
                write_delay <= 0;
        end
    end

    always_comb begin
        i_read_ready = rst_n && (!stalls_enabled || ((cycle_count % 5) >= 2));
        i_write_valid = rst_n && o_write_ready &&
                        (!stalls_enabled || (write_delay >= 2));
        i_write_data = '0;
        if ((o_buffer_select < 3) && (int'(o_buffer_offset) < BUF_BYTES)) begin
            for (int b = 0; b < BUS_BYTES; b++) begin
                if ((b < (1 << o_buffer_size)) &&
                    (int'(o_buffer_offset) + b < BUF_BYTES))
                    i_write_data[8*b +: 8] = buffers[o_buffer_select][int'(o_buffer_offset)+b];
            end
        end
    end

    // Independent checks of buffer selection, packing, and returned data.
    always @(posedge clk) begin
        if (rst_n) begin
            if (o_read_valid && i_read_ready) begin
                logic [P.AHBW-1:0] expected_data;
                int mem_offset;
                expected_data = '0;
                mem_offset = int'(expected_address(delivered_count) - BASE);
                for (int b = 0; b < (1 << ref_size); b++)
                    expected_data[8*b +: 8] = expected_memory[mem_offset+b];
                if (ref_write || (o_buffer_select !== 2'(ref_buffer)) ||
                    (o_buffer_size !== 3'(ref_size)) ||
                    (int'(o_buffer_offset) != delivered_count * (1 << ref_size)) ||
                    (o_read_data !== expected_data))
                    $fatal(1, "Read buffer delivery %0d: got=%h expected=%h offset=%0d",
                           delivered_count, o_read_data, expected_data, o_buffer_offset);
                for (int b = 0; b < (1 << ref_size); b++)
                    buffers[ref_buffer][int'(o_buffer_offset)+b] <= o_read_data[8*b +: 8];
                delivered_count = delivered_count + 1;
            end
            if (i_write_valid && o_write_ready) begin
                if (!ref_write || (o_buffer_select !== 2'(ref_buffer)) ||
                    (o_buffer_size !== 3'(ref_size)) ||
                    (int'(o_buffer_offset) != supplied_count * (1 << ref_size)))
                    $fatal(1, "Incorrect write buffer selection/offset");
                supplied_count = supplied_count + 1;
            end
        end
    end

    // Stall stability checks include the eventual acceptance/completion edge.
    bit read_stalled = 0, write_stalled = 0;
    logic [P.AHBW-1:0] saved_read_data, saved_write_data;
    logic [BUFFER_ADDR_WIDTH-1:0] saved_offset;
    logic [1:0] saved_select;
    logic [2:0] saved_size;
    logic [P.PA_BITS-1:0] saved_address;
    logic [BUS_BYTES-1:0] saved_strobes;
    always @(posedge clk) begin
        if (!rst_n) begin
            read_stalled <= 0;
            write_stalled <= 0;
        end else begin
            if (read_stalled &&
                (!o_read_valid || (o_read_data !== saved_read_data) ||
                 (o_buffer_offset !== saved_offset) ||
                 (o_buffer_select !== saved_select) || (o_buffer_size !== saved_size)))
                $fatal(1, "Read data/location changed during buffer backpressure");
            if (write_stalled &&
                ((dma_HWDATA !== saved_write_data) || (dma_HWSTRB !== saved_strobes) ||
                 (dma_HADDR !== saved_address)))
                $fatal(1, "Write data/location changed during AHB wait states");
            read_stalled <= o_read_valid && !i_read_ready;
            write_stalled <= pending && pending_write && !dma_HREADY;
            saved_read_data <= o_read_data;
            saved_offset <= o_buffer_offset;
            saved_select <= o_buffer_select;
            saved_size <= o_buffer_size;
            saved_write_data <= dma_HWDATA;
            saved_strobes <= dma_HWSTRB;
            saved_address <= dma_HADDR;
            if ((o_done || o_error) && pending)
                $fatal(1, "DMA signaled completion while memory transfer is pending");
            if (o_busy && o_cmd_ready)
                $fatal(1, "DMA accepted commands while busy");
        end
    end

    // All stimulus changes occur 1 ns AFTER a rising edge, avoiding sampling races.
    task automatic tick;
        @(posedge clk);
        #1;
    endtask

    task automatic run_command(
        input string name,
        input bit writing,
        input int size, count, rows, stride, buffer_id,
        input logic [P.PA_BITS-1:0] address,
        input bit expect_error = 0,
        input int fail_beat = -1
    );
        int expected_beats;
        while (!o_cmd_ready) tick();
        ref_address = address;
        ref_write = writing;
        ref_size = size;
        ref_count = count;
        ref_rows = rows;
        ref_stride = stride;
        ref_buffer = buffer_id;
        inject_error_beat = fail_beat;
        accepted_count = 0;
        completed_count = 0;
        delivered_count = 0;
        supplied_count = 0;

        // Build the expected memory result, independently of AHB lane handling.
        if (writing && (!expect_error || (fail_beat >= 0))) begin
            for (int beat = 0; beat < count * rows; beat++) begin
                if ((fail_beat < 0) || (beat < fail_beat)) begin
                    for (int b = 0; b < (1 << size); b++)
                        expected_memory[int'(expected_address(beat)-BASE)+b] =
                            buffers[buffer_id][beat*(1 << size)+b];
                end
            end
        end

        i_cmd_address = address;
        i_cmd_write = writing;
        i_cmd_size = 3'(size);
        i_cmd_count = COUNT_WIDTH'(count);
        i_cmd_rows = COUNT_WIDTH'(rows);
        i_cmd_row_stride = P.PA_BITS'(stride);
        i_cmd_buffer = 2'(buffer_id);
        i_cmd_valid = 1;
        tick(); // Command accepted at this edge.
        i_cmd_valid = 0;

        // Poison live command inputs: DUT must use its captured command.
        i_cmd_address = '1;
        i_cmd_write = !writing;
        i_cmd_size = 7;
        i_cmd_count = '0;
        i_cmd_rows = '0;
        i_cmd_row_stride = '1;
        i_cmd_buffer = 3;

        while (!(o_done || o_error)) tick();
        if ((o_error !== expect_error) || (o_done !== !expect_error))
            $fatal(1, "%s: unexpected status done=%b error=%b", name, o_done, o_error);
        expected_beats = expect_error ? ((fail_beat < 0) ? 0 : fail_beat+1) : count*rows;
        if ((accepted_count != expected_beats) || (completed_count != expected_beats))
            $fatal(1, "%s: accepted=%0d completed=%0d expected=%0d",
                   name, accepted_count, completed_count, expected_beats);
        if (writing) begin
            if ((supplied_count != expected_beats) || (delivered_count != 0))
                $fatal(1, "%s: incorrect buffer handshake counts", name);
        end else if ((delivered_count != (expected_beats - ((fail_beat >= 0) ? 1 : 0))) ||
                     (supplied_count != 0)) begin
            $fatal(1, "%s: incorrect read handshake count", name);
        end
        for (int b = 0; b < MEM_BYTES; b++)
            if (memory[b] !== expected_memory[b])
                $fatal(1, "%s: memory mismatch at byte %0d: got=%h expected=%h",
                       name, b, memory[b], expected_memory[b]);
        tick();
        if (o_done || o_error || o_busy || !o_cmd_ready)
            $fatal(1, "%s: terminal status did not clear on return to idle", name);
        tests_passed++;
        $display("PASS: %s", name);
    endtask

    initial begin
        for (int b = 0; b < MEM_BYTES; b++) begin
            memory[b] = 8'(b * 29 + 7);
            expected_memory[b] = memory[b];
        end
        for (int buf_id = 0; buf_id < 3; buf_id++)
            for (int b = 0; b < BUF_BYTES; b++)
                buffers[buf_id][b] = 8'(b * 13 + buf_id * 31);
        // A = [[1,2,3,4], [5,6,7,8]], stored as little-endian INT32.
        for (int element = 0; element < 8; element++) begin
            for (int b = 0; b < 4; b++) begin
                memory[element*4+b] = 8'((element+1) >> (8*b));
                expected_memory[element*4+b] = memory[element*4+b];
            end
        end
        repeat (3) tick();
        rst_n = 1;
        tick();

        stalls_enabled = 0;
        run_command("read INT32 2x2 chunk: values 1,2,5,6", 0, 2, 2, 2, 16, 0, BASE);
        if ((buffers[0][0] != 1) || (buffers[0][4] != 2) ||
            (buffers[0][8] != 5) || (buffers[0][12] != 6))
            $fatal(1, "Incorrect example chunk");
        stalls_enabled = 1;
        run_command("read INT32 next K chunk: values 3,4,7,8", 0, 2, 2, 2, 16, 0, BASE+56'd8);
        run_command("read INT8: all byte lanes, row jumps, backpressure", 0, 0, 10, 2, 24, 1, BASE+56'd33);
        run_command("read INT64 with AHB wait states", 0, 3, 3, 2, 40, 0, BASE+56'd128);
        run_command("write INT8: preserve surrounding bytes", 1, 0, 10, 2, 24, 2, BASE+56'd257);
        run_command("write INT32: upper/lower bus halves", 1, 2, 3, 2, 32, 2, BASE+56'd516);
        run_command("write INT64 with row jumps", 1, 3, 3, 2, 40, 2, BASE+56'd768);
        run_command("input buffer exactly full: 256 bytes", 0, 0, 256, 1, 0, 0, BASE+56'd1536);
        run_command("weight buffer exactly full: 8x8 INT32", 0, 2, 8, 8, 40, 1, BASE+56'd1024);
        run_command("output buffer exactly full: 8x8 INT64", 1, 3, 8, 8, 80, 2, BASE+56'd2048);
        run_command("single row ignores unaligned row stride", 0, 2, 1, 1, 1, 0, BASE);

        run_command("reject zero count", 0, 2, 0, 2, 16, 0, BASE, 1);
        run_command("reject zero rows", 0, 2, 2, 0, 16, 0, BASE, 1);
        run_command("reject unsupported 16-bit size", 0, 1, 2, 2, 16, 0, BASE, 1);
        run_command("reject size larger than bus", 0, 4, 1, 1, 16, 0, BASE, 1);
        run_command("reject reserved buffer encoding", 0, 2, 2, 2, 16, 3, BASE, 1);
        run_command("reject unaligned INT32 address", 0, 2, 2, 2, 16, 0, BASE+56'd2, 1);
        run_command("reject unaligned INT64 address", 0, 3, 2, 2, 16, 0, BASE+56'd4, 1);
        run_command("reject unaligned INT32 row stride", 0, 2, 2, 2, 6, 0, BASE, 1);
        run_command("reject unaligned INT64 row stride", 0, 3, 2, 2, 12, 0, BASE, 1);
        run_command("reject input buffer overflow", 0, 2, 65, 1, 0, 0, BASE, 1);
        run_command("reject weight buffer overflow", 0, 2, 9, 8, 40, 1, BASE, 1);
        run_command("reject output buffer overflow", 1, 3, 65, 1, 0, 2, BASE, 1);
        run_command("reject huge request without arithmetic truncation", 0, 3, 65535, 65535, 0, 0, BASE, 1);
        run_command("AHB read error: no failed data delivered", 0, 0, 5, 1, 0, 1, BASE+56'd273, 1, 2);
        run_command("AHB write error: preserve failed destination", 1, 2, 5, 1, 0, 2, BASE+56'd768, 1, 2);

        $display("PASS: xtile_dma (%0d tests)", tests_passed);
        $finish;
    end

    initial begin
        #1_000_000;
        $fatal(1, "Timeout waiting for DMA/buffer/AHB completion");
    end

`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xtile_dma.fst");
        $dumpvars(0, tb_xtile_dma);
    end
`endif
endmodule
