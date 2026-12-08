`timescale 1ns/1ps

// Controller unit test. The DMA, byte buffers and clocked PE array below are
// behavioral models; this file does not instantiate the AHB arbiter or RAM RTL.
module tb_xtile_controller;
    import cvw::*;
    parameter int INPUT_WIDTH = 32;
    parameter int ACC_WIDTH = 64;
    parameter int BUS_WIDTH = 64;
    parameter int COUNT_WIDTH = 16;
    parameter int BUFFER_ADDR_WIDTH = 16;
    parameter int CHUNK_K = 8;
    parameter int INPUT_BUFFER_BYTES = 256;
    parameter int WEIGHT_BUFFER_BYTES = 256;
    parameter int OUTPUT_BUFFER_BYTES = 512;
    localparam int ARRAY_ROWS = 8;
    localparam int ARRAY_COLUMNS = 8;
    localparam int MAC_LATENCY = 3;
    localparam int PIPE_DEPTH = MAC_LATENCY - 1;
    localparam int MEM_BYTES = 196608;
    localparam int MAX_COMMANDS = 1024;
    localparam int MAX_WAIT = 100000;

    function automatic cvw_t make_params();
        cvw_t p;
        p = '0;
        p.XLEN = BUS_WIDTH;
        p.AHBW = BUS_WIDTH;
        p.PA_BITS = 56;
        return p;
    endfunction
    localparam cvw_t P = make_params();
    localparam logic [P.PA_BITS-1:0] MEM_BASE = 56'h80000000;

    logic clk = 0, rst_n = 0, i_start = 0;
    logic [P.PA_BITS-1:0] i_a_base = 0, i_bt_base = 0, i_c_base = 0;
    wire o_busy, o_done, o_error;
    logic i_cfg_written = 0, i_cfg_a_type = 0, i_cfg_b_type = 0;
    logic [2:0] i_cfg_tile_rows = 0, i_cfg_tile_columns = 0;
    logic [9:0] i_cfg_m = 0, i_cfg_n = 0, i_cfg_k = 0;
    wire o_dma_valid;
    logic i_dma_ready = 0;
    wire [P.PA_BITS-1:0] o_dma_address, o_dma_row_stride;
    wire o_dma_write;
    wire [2:0] o_dma_size;
    wire [COUNT_WIDTH-1:0] o_dma_count, o_dma_rows;
    wire [1:0] o_dma_buffer;
    logic i_dma_busy = 0, i_dma_done = 0, i_dma_error = 0;
    wire o_a_buf_operand_type, o_bt_buf_operand_type;
    wire o_a_buf_lane_enable [0:ARRAY_ROWS-1];
    wire [BUFFER_ADDR_WIDTH-1:0] o_a_buf_lane_offset [0:ARRAY_ROWS-1];
    wire o_bt_buf_lane_enable [0:ARRAY_COLUMNS-1];
    wire [BUFFER_ADDR_WIDTH-1:0] o_bt_buf_lane_offset [0:ARRAY_COLUMNS-1];
    // Actual counts, not count-minus-one.
    wire [3:0] o_c_buf_tile_rows, o_c_buf_tile_columns;
    wire o_c_buf_output_type, o_c_buf_capture, o_xtile_arr_clear_acc;

    xtile_controller #(
        .P(P), .ARRAY_ROWS(ARRAY_ROWS), .ARRAY_COLUMNS(ARRAY_COLUMNS),
        .CHUNK_K(CHUNK_K), .INPUT_WIDTH(INPUT_WIDTH), .ACC_WIDTH(ACC_WIDTH),
        .MAC_LATENCY(MAC_LATENCY), .COUNT_WIDTH(COUNT_WIDTH),
        .BUFFER_ADDR_WIDTH(BUFFER_ADDR_WIDTH),
        .INPUT_BUFFER_BYTES(INPUT_BUFFER_BYTES),
        .WEIGHT_BUFFER_BYTES(WEIGHT_BUFFER_BYTES),
        .OUTPUT_BUFFER_BYTES(OUTPUT_BUFFER_BYTES)
    ) dut (.*);

    always #5 clk = ~clk;

    typedef struct packed {
        logic [P.PA_BITS-1:0] address, stride;
        logic write;
        logic [2:0] size;
        logic [1:0] buffer_id;
        logic [31:0] count, rows;
        logic [31:0] tile_r, tile_c, active_r, active_c, k_start, depth;
    } command_t;
    command_t expected_commands [0:MAX_COMMANDS-1];
    command_t pending_command, feed_context, stalled_command;
    logic [7:0] memory [0:MEM_BYTES-1];
    logic [7:0] a_buffer [0:INPUT_BUFFER_BYTES-1];
    logic [7:0] bt_buffer [0:WEIGHT_BUFFER_BYTES-1];
    logic [7:0] c_buffer [0:OUTPUT_BUFFER_BYTES-1];
    logic signed [INPUT_WIDTH-1:0] a_link [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS];
    logic signed [INPUT_WIDTH-1:0] b_link [0:ARRAY_ROWS][0:ARRAY_COLUMNS-1];
    logic a_valid [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS];
    logic b_valid [0:ARRAY_ROWS][0:ARRAY_COLUMNS-1];
    logic signed [ACC_WIDTH-1:0] accumulator [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1];
    logic signed [63:0] product_pipe [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1][0:PIPE_DEPTH-1];
    logic product_valid [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1][0:PIPE_DEPTH-1];

    logic case_active = 0, expect_error = 0, classic_matrix = 0;
    logic case_a_type = 0, case_bt_type = 0;
    logic [31:0] case_m, case_n, case_k;
    logic [P.PA_BITS-1:0] case_a_base, case_bt_base, case_c_base;
    logic [31:0] expected_count = 0, commands_seen = 0, expected_tiles = 0;
    logic [31:0] captures = 0, clears = 0, tests = 0, clock_count = 0;
    logic [31:0] stalled_cycles = 0, feed_cycles = 0;
    logic pending = 0, a_loaded = 0, bt_loaded = 0, c_saved = 0;
    logic feeding = 0, last_stalled = 0, previous_clear = 0, previous_capture = 0;
    logic [31:0] dma_row = 0, dma_element = 0, dma_wait = 0;
    logic [31:0] feed_index = 0;
    logic inject_enabled = 0, pending_injected_error = 0;
    logic [31:0] inject_command = 0;
    logic next_dma_done, next_dma_error;

    function automatic logic [31:0] smaller(input logic [31:0] x, y);
        return x < y ? x : y;
    endfunction

    function automatic logic signed [31:0] a_value(input logic [31:0] row, k);
        logic signed [31:0] value;
        if (classic_matrix) return $signed(row * 32'd2 + k + 32'd1);
        value = $signed((row * 32'd7 + k * 32'd3) % 32'd17) - 32'sd8;
        return case_a_type ? value * 32'sd65537 : value;
    endfunction

    function automatic logic signed [31:0] bt_value(input logic [31:0] col, k);
        logic signed [31:0] value;
        if (classic_matrix) return $signed(32'd5 + k * 32'd2 + col);
        value = $signed((col * 32'd5 + k * 32'd2) % 32'd19) - 32'sd9;
        return case_bt_type ? value * 32'sd257 : value;
    endfunction

    function automatic logic signed [63:0] golden_c(input logic [31:0] row, col);
        logic signed [63:0] sum;
        sum = 0;
        for (int k = 0; k < 32'(case_k); k++)
            sum += 64'(a_value(row, 32'(k))) * 64'(bt_value(col, 32'(k)));
        return sum;
    endfunction

    task automatic memory_write(
        input logic [P.PA_BITS-1:0] address,
        input logic [31:0] bytes,
        input logic [63:0] data
    );
        logic [31:0] offset;
        if (address < MEM_BASE || (address - MEM_BASE + P.PA_BITS'(bytes)) > P.PA_BITS'(MEM_BYTES))
            $fatal(1, "Test memory write outside range: %h", address);
        offset = 32'(address - MEM_BASE);
        for (int b = 0; b < 32'(bytes); b++) memory[offset + 32'(b)] = data[b*8 +: 8];
    endtask

    function automatic logic [63:0] memory_read(
        input logic [P.PA_BITS-1:0] address,
        input logic [31:0] bytes
    );
        logic [63:0] data;
        logic [31:0] offset;
        if (address < MEM_BASE || (address - MEM_BASE + P.PA_BITS'(bytes)) > P.PA_BITS'(MEM_BYTES))
            $fatal(1, "Test memory read outside range: %h", address);
        offset = 32'(address - MEM_BASE);
        data = 0;
        for (int b = 0; b < 32'(bytes); b++) data[b*8 +: 8] = memory[offset + 32'(b)];
        return data;
    endfunction

    function automatic logic signed [31:0] buffer_operand(
        input logic from_bt, operand_type,
        input logic [31:0] offset
    );
        logic [31:0] data, bytes;
        bytes = operand_type ? 32'd4 : 32'd1;
        if (offset + bytes > (from_bt ? WEIGHT_BUFFER_BYTES : INPUT_BUFFER_BYTES))
            $fatal(1, "Buffer read outside capacity: BT=%b offset=%0d", from_bt, offset);
        data = 0;
        for (int b = 0; b < 32'(bytes); b++)
            data[b*8 +: 8] = from_bt ? bt_buffer[offset + 32'(b)] : a_buffer[offset + 32'(b)];
        if (!operand_type) data = {{24{data[7]}}, data[7:0]};
        return $signed(data);
    endfunction

    // Decide which profiles can execute each directed case. This is a test
    // configuration calculation, not a replacement for checking emitted commands.
    function automatic logic profile_supports(
        input logic [31:0] m, n, k, tile_r, tile_c,
        input logic at, bt
    );
        logic [63:0] r, c, d, count_limit, span;
        r = 64'(smaller(m, tile_r)); c = 64'(smaller(n, tile_c));
        d = 64'(smaller(k, 32'(CHUNK_K)));
        count_limit = 64'd1 << COUNT_WIDTH;
        span = 64'd1 << BUFFER_ADDR_WIDTH;
        return INPUT_WIDTH >= 8 && ACC_WIDTH >= 32 &&
            (!(at || bt) || (INPUT_WIDTH >= 32 && ACC_WIDTH >= 64 && BUS_WIDTH >= 64)) &&
            r < count_limit && c < count_limit && d < count_limit &&
            r*d*(at ? 64'd4 : 64'd1) <= 64'(INPUT_BUFFER_BYTES) &&
            c*d*(bt ? 64'd4 : 64'd1) <= 64'(WEIGHT_BUFFER_BYTES) &&
            r*c*((at || bt) ? 64'd8 : 64'd4) <= 64'(OUTPUT_BUFFER_BYTES) &&
            r*d*(at ? 64'd4 : 64'd1) <= span &&
            c*d*(bt ? 64'd4 : 64'd1) <= span &&
            r*c*((at || bt) ? 64'd8 : 64'd4) <= span;
    endfunction

    task automatic append_command(input command_t command_value);
        if (expected_count >= MAX_COMMANDS) $fatal(1, "Increase MAX_COMMANDS");
        expected_commands[expected_count] = command_value;
        expected_count++;
    endtask

    task automatic build_reference(input logic [31:0] tile_r, tile_c);
        command_t e;
        logic [31:0] nr, nc, depth, ab, bb, cb;
        ab = case_a_type ? 4 : 1; bb = case_bt_type ? 4 : 1;
        cb = (case_a_type || case_bt_type) ? 8 : 4;
        expected_count = 0; expected_tiles = 0;
        for (int r = 0; r < 32'(case_m); r += 32'(tile_r)) begin
            nr = smaller(tile_r, case_m - 32'(r));
            for (int c = 0; c < 32'(case_n); c += 32'(tile_c)) begin
                nc = smaller(tile_c, case_n - 32'(c));
                e = '0;
                e.tile_r = 32'(r); e.tile_c = 32'(c);
                e.active_r = nr; e.active_c = nc;
                for (int k = 0; k < 32'(case_k); k += CHUNK_K) begin
                    depth = smaller(32'(CHUNK_K), case_k - 32'(k));
                    e.k_start = 32'(k); e.depth = depth;
                    e.write = 0; e.buffer_id = 0;
                    e.address = case_a_base + ((P.PA_BITS'(r)*P.PA_BITS'(case_k) + P.PA_BITS'(k))*P.PA_BITS'(ab));
                    e.stride = P.PA_BITS'(case_k * ab);
                    e.size = case_a_type ? 3'd2 : 3'd0;
                    e.count = depth; e.rows = nr;
                    append_command(e);
                    e.buffer_id = 1;
                    e.address = case_bt_base + ((P.PA_BITS'(c)*P.PA_BITS'(case_k) + P.PA_BITS'(k))*P.PA_BITS'(bb));
                    e.stride = P.PA_BITS'(case_k * bb);
                    e.size = case_bt_type ? 3'd2 : 3'd0;
                    e.rows = nc;
                    append_command(e);
                end
                e.write = 1; e.buffer_id = 2;
                e.address = case_c_base + ((P.PA_BITS'(r)*P.PA_BITS'(case_n) + P.PA_BITS'(c))*P.PA_BITS'(cb));
                e.stride = P.PA_BITS'(case_n * cb);
                e.size = (case_a_type || case_bt_type) ? 3'd3 : 3'd2;
                e.rows = nr; e.count = nc;
                append_command(e);
                expected_tiles++;
            end
        end
    endtask

    // All command fields are compared, including stable values under backpressure.
    function automatic command_t observed_command();
        command_t e;
        e = '0;
        e.address = o_dma_address; e.stride = o_dma_row_stride;
        e.write = o_dma_write; e.size = o_dma_size; e.buffer_id = o_dma_buffer;
        e.count = 32'(o_dma_count); e.rows = 32'(o_dma_rows);
        return e;
    endfunction

    task automatic compare_command(input command_t got, wanted);
        if (got.address !== wanted.address || got.stride !== wanted.stride ||
            got.write !== wanted.write || got.size !== wanted.size ||
            got.buffer_id !== wanted.buffer_id || got.count !== wanted.count ||
            got.rows !== wanted.rows) begin
            $display("CMD %0d got: addr=%h write=%b size=%0d buffer=%0d count=%0d rows=%0d stride=%0d",
                commands_seen, got.address, got.write, got.size, got.buffer_id, got.count, got.rows, got.stride);
            $fatal(1,"expected: addr=%h write=%b size=%0d buffer=%0d count=%0d rows=%0d stride=%0d",
                wanted.address, wanted.write, wanted.size, wanted.buffer_id,
                wanted.count, wanted.rows, wanted.stride);
        end
    endtask

    // Clocked models sample the controller BEFORE its nonblocking updates.
    // Only DMA response inputs are driven here, after a #1 rising-edge delay.
    always @(posedge clk) begin : model_and_monitor
        command_t got;
        logic any_feed, should_enable;
        logic [31:0] expected_offset, bytes, offset;
        logic [P.PA_BITS-1:0] address;
        logic [63:0] data;
        next_dma_done = 0; next_dma_error = 0;
        if (!rst_n) begin
            pending = 0; feeding = 0; last_stalled = 0;
            a_loaded = 0; bt_loaded = 0; c_saved = 0;
            previous_clear = 0; previous_capture = 0;
            clock_count = 0; feed_index = 0;
            for (int r = 0; r < ARRAY_ROWS; r++) begin
                for (int c = 0; c <= ARRAY_COLUMNS; c++) begin
                    a_link[r][c] = '0; a_valid[r][c] = 0;
                end
                for (int c = 0; c < ARRAY_COLUMNS; c++) begin
                    accumulator[r][c] = '0;
                    for (int s = 0; s < PIPE_DEPTH; s++) begin
                        product_pipe[r][c][s] = '0; product_valid[r][c][s] = 0;
                    end
                end
            end
            for (int r = 0; r <= ARRAY_ROWS; r++) begin
                for (int c = 0; c < ARRAY_COLUMNS; c++) begin
                    b_link[r][c] = '0; b_valid[r][c] = 0;
                end
            end
        end else begin
            clock_count++;
            if ($isunknown({o_busy,o_done,o_error,o_dma_valid,o_c_buf_capture,o_xtile_arr_clear_acc}))
                $fatal(1, "Unknown controller control output after reset");
            if (o_done && o_error) $fatal(1, "Done and error asserted together");
            if (o_done && (pending || feeding || c_saved))
                $fatal(1, "Done asserted before computation and C store completed");
            if (!case_active && (o_dma_valid || o_c_buf_capture || o_xtile_arr_clear_acc || o_busy))
                $fatal(1, "Controller activity while idle between tests");

            got = observed_command();
            if (last_stalled && (!o_dma_valid || got !== stalled_command))
                $fatal(1, "DMA command changed or valid dropped before acceptance");
            last_stalled = o_dma_valid && !i_dma_ready;
            if (last_stalled) begin stalled_command = got; stalled_cycles++; end

            // Capture sees OLD accumulator values at this edge, as real flops do.
            if (o_c_buf_capture) begin
                if (previous_capture) $fatal(1,"C capture pulse longer than one cycle");
                if (!case_active || commands_seen >= expected_count || c_saved)
                    $fatal(1,"Unexpected/duplicate C capture");
                if (!expected_commands[commands_seen].write)
                    $fatal(1,"C captured before all K chunks completed");
                if (o_c_buf_tile_rows !== 4'(expected_commands[commands_seen].active_r) ||
                    o_c_buf_tile_columns !== 4'(expected_commands[commands_seen].active_c) ||
                    o_c_buf_output_type !== (case_a_type | case_bt_type))
                    $fatal(1,"C metadata mismatch; dimensions must be four-bit ACTUAL counts");
                bytes = o_c_buf_output_type ? 8 : 4;
                for (int r = 0; r < ARRAY_ROWS; r++) begin
                    for (int c = 0; c < ARRAY_COLUMNS; c++) begin
                        if (32'(r) < 32'(o_c_buf_tile_rows) && 32'(c) < 32'(o_c_buf_tile_columns)) begin
                            for (int s = 0; s < PIPE_DEPTH; s++)
                                if (product_valid[r][c][s]) $fatal(1,"Capture before MAC pipeline drained");
                            offset = (32'(r)*32'(o_c_buf_tile_columns)+32'(c))*bytes;
                            if (offset + bytes > OUTPUT_BUFFER_BYTES) $fatal(1,"C capture exceeds buffer");
                            data = 64'(accumulator[r][c]);
                            for (int b = 0; b < 32'(bytes); b++) c_buffer[offset+32'(b)] = data[b*8 +: 8];
                        end
                    end
                end
                c_saved = 1; captures++;
            end
            previous_capture = o_c_buf_capture;
            if (o_xtile_arr_clear_acc) begin
                if (previous_clear) $fatal(1,"Accumulator clear pulse longer than one cycle");
                clears++;
            end
            previous_clear = o_xtile_arr_clear_acc;

            any_feed = 0;
            for (int r = 0; r < ARRAY_ROWS; r++) any_feed |= o_a_buf_lane_enable[r];
            for (int c = 0; c < ARRAY_COLUMNS; c++) any_feed |= o_bt_buf_lane_enable[c];
            if (any_feed && !feeding) begin
                if (!a_loaded || !bt_loaded || pending) $fatal(1,"Feeding before both DMA loads complete");
                feeding = 1; feed_index = 0;
            end
            if (any_feed || feeding) begin
                for (int r = 0; r < ARRAY_ROWS; r++) begin
                    should_enable = 32'(r) < feed_context.active_r && feed_index >= 32'(r) &&
                        feed_index < 32'(r) + feed_context.depth;
                    expected_offset = should_enable ?
                        (32'(r)*feed_context.depth + feed_index-32'(r))*(case_a_type ? 32'd4 : 32'd1) : 0;
                    if (o_a_buf_lane_enable[r] !== should_enable ||
                        o_a_buf_lane_offset[r] !== BUFFER_ADDR_WIDTH'(expected_offset))
                        $fatal(1,"A feed: cycle=%0d lane=%0d enable=%b offset=%0d; expected enable=%b offset=%0d",
                            feed_index,r,o_a_buf_lane_enable[r],o_a_buf_lane_offset[r],should_enable,expected_offset);
                end
                for (int c = 0; c < ARRAY_COLUMNS; c++) begin
                    should_enable = 32'(c) < feed_context.active_c && feed_index >= 32'(c) &&
                        feed_index < 32'(c) + feed_context.depth;
                    expected_offset = should_enable ?
                        (32'(c)*feed_context.depth + feed_index-32'(c))*(case_bt_type ? 32'd4 : 32'd1) : 0;
                    if (o_bt_buf_lane_enable[c] !== should_enable ||
                        o_bt_buf_lane_offset[c] !== BUFFER_ADDR_WIDTH'(expected_offset))
                        $fatal(1,"BT feed: cycle=%0d lane=%0d enable=%b offset=%0d; expected enable=%b offset=%0d",
                            feed_index,c,o_bt_buf_lane_enable[c],o_bt_buf_lane_offset[c],should_enable,expected_offset);
                end
                if (o_a_buf_operand_type !== case_a_type || o_bt_buf_operand_type !== case_bt_type)
                    $fatal(1,"Operand type changed during run");
                if (any_feed) begin feed_index++; feed_cycles++; end
                else begin
                    if (feed_index != feed_context.depth +
                        ((feed_context.active_r > feed_context.active_c) ? feed_context.active_r : feed_context.active_c)-1)
                        $fatal(1,"Incorrect number of boundary feed cycles");
                    feeding = 0; a_loaded = 0; bt_loaded = 0;
                end
            end

            // Read the actual buffer offsets generated by the controller.
            for (int r = 0; r < ARRAY_ROWS; r++) begin
                a_valid[r][0] = o_a_buf_lane_enable[r];
                a_link[r][0] = a_valid[r][0] ? INPUT_WIDTH'(buffer_operand(0,o_a_buf_operand_type,32'(o_a_buf_lane_offset[r]))) : '0;
            end
            for (int c = 0; c < ARRAY_COLUMNS; c++) begin
                b_valid[0][c] = o_bt_buf_lane_enable[c];
                b_link[0][c] = b_valid[0][c] ? INPUT_WIDTH'(buffer_operand(1,o_bt_buf_operand_type,32'(o_bt_buf_lane_offset[c]))) : '0;
            end
            // One product accepted per PE per cycle; accumulation occurs two
            // clocks later for MAC_LATENCY=3. Update old products before shifting.
            for (int r = 0; r < ARRAY_ROWS; r++) begin
                for (int c = 0; c < ARRAY_COLUMNS; c++) begin
                    if (o_xtile_arr_clear_acc) accumulator[r][c] = '0;
                    else if (product_valid[r][c][PIPE_DEPTH-1])
                        accumulator[r][c] = ACC_WIDTH'(64'(accumulator[r][c]) + product_pipe[r][c][PIPE_DEPTH-1]);
                    for (int s = PIPE_DEPTH-1; s > 0; s--) begin
                        product_pipe[r][c][s] = product_pipe[r][c][s-1];
                        product_valid[r][c][s] = product_valid[r][c][s-1];
                    end
                    product_valid[r][c][0] = a_valid[r][c] && b_valid[r][c];
                    product_pipe[r][c][0] = 64'(a_link[r][c]) * 64'(b_link[r][c]);
                end
            end
            // Reverse loops preserve one-clock hop latency between PEs.
            for (int r = 0; r < ARRAY_ROWS; r++) begin
                for (int c = ARRAY_COLUMNS-1; c >= 0; c--) begin
                    a_link[r][c+1] = a_link[r][c]; a_valid[r][c+1] = a_valid[r][c];
                end
            end
            for (int c = 0; c < ARRAY_COLUMNS; c++) begin
                for (int r = ARRAY_ROWS-1; r >= 0; r--) begin
                    b_link[r+1][c] = b_link[r][c]; b_valid[r+1][c] = b_valid[r][c];
                end
            end

            if (o_dma_valid && i_dma_ready) begin
                if (pending || expect_error || commands_seen >= expected_count)
                    $fatal(1,"Unexpected DMA command");
                compare_command(got,expected_commands[commands_seen]);
                pending_command = expected_commands[commands_seen];
                if (pending_command.write && !c_saved) $fatal(1,"C store issued before capture");
                pending_injected_error = inject_enabled && commands_seen == inject_command;
                commands_seen++;
                pending = 1; dma_row = 0; dma_element = 0;
                dma_wait = 2 + commands_seen % 3;
            end else if (pending) begin
                if (dma_wait != 0) dma_wait--;
                else if (pending_injected_error) begin
                    pending = 0; next_dma_error = 1;
                end else begin
                    bytes = 32'd1 << pending_command.size;
                    address = pending_command.address +
                        P.PA_BITS'(dma_row)*pending_command.stride + P.PA_BITS'(dma_element*bytes);
                    offset = (dma_row*pending_command.count + dma_element)*bytes;
                    if (pending_command.write) begin
                        data = 0;
                        if (offset + bytes > OUTPUT_BUFFER_BYTES) $fatal(1,"DMA C offset exceeds capacity");
                        for (int b = 0; b < 32'(bytes); b++) data[b*8 +: 8] = c_buffer[offset+32'(b)];
                        memory_write(address,bytes,data);
                    end else begin
                        data = memory_read(address,bytes);
                        if (pending_command.buffer_id == 0) begin
                            if (offset+bytes > INPUT_BUFFER_BYTES) $fatal(1,"DMA A offset exceeds capacity");
                            for (int b = 0; b < 32'(bytes); b++) a_buffer[offset+32'(b)] = data[b*8 +: 8];
                        end else begin
                            if (offset+bytes > WEIGHT_BUFFER_BYTES) $fatal(1,"DMA BT offset exceeds capacity");
                            for (int b = 0; b < 32'(bytes); b++) bt_buffer[offset+32'(b)] = data[b*8 +: 8];
                        end
                    end
                    if (dma_element+1 == pending_command.count) begin
                        dma_element = 0;
                        if (dma_row+1 == pending_command.rows) begin
                            pending = 0; next_dma_done = 1;
                            if (pending_command.write) c_saved = 0;
                            else if (pending_command.buffer_id == 0) a_loaded = 1;
                            else begin bt_loaded = 1; feed_context = pending_command; end
                        end else dma_row++;
                    end else dma_element++;
                    dma_wait = 1 + ((dma_element + dma_row) % 2);
                end
            end
        end
        #1;
        if (!rst_n) begin
            i_dma_ready = 0; i_dma_busy = 0; i_dma_done = 0; i_dma_error = 0;
        end else begin
            i_dma_done = next_dma_done; i_dma_error = next_dma_error;
            i_dma_busy = pending || next_dma_done || next_dma_error;
            // Deliberately stall command acceptance on two of every five clocks.
            i_dma_ready = !i_dma_busy && ((clock_count % 5) >= 2);
        end
    end

    task automatic run_case(
        input string name,
        input logic [31:0] m,n,k,tile_r,tile_c,
        input logic at,bt,
        input logic force_invalid = 0,
        input logic cfg_written = 1,
        input logic [2:0] bad_base = 0, // 1=A, 2=BT, 3=C misalignment
        input logic inject_failure = 0,
        input logic [31:0] failure_command = 0,
        input logic change_live_config = 0,
        input logic use_classic_matrix = 0
    );
        logic reject, completed, injected_start;
        logic [31:0] ab,bb,cb,offset;
        logic [63:0] want,got;
        if (o_busy || pending) $fatal(1,"Test started before previous run became idle");
        @(posedge clk); #2;
        case_m=m; case_n=n; case_k=k;
        case_a_type=at; case_bt_type=bt; classic_matrix=use_classic_matrix;
        case_a_base=MEM_BASE; case_bt_base=MEM_BASE+56'h10000; case_c_base=MEM_BASE+56'h20000;
        if (bad_base==1) case_a_base++;
        if (bad_base==2) case_bt_base++;
        if (bad_base==3) case_c_base++;
        ab=at?4:1; bb=bt?4:1; cb=(at||bt)?8:4;
        reject=force_invalid || !profile_supports(m,n,k,tile_r,tile_c,at,bt);
        expect_error=reject;
        commands_seen=0; captures=0; clears=0; stalled_cycles=0; feed_cycles=0;
        a_loaded=0; bt_loaded=0; c_saved=0; feeding=0;
        inject_enabled=inject_failure && !reject; inject_command=failure_command;
        if (!reject) build_reference(tile_r,tile_c);
        else begin expected_count=0; expected_tiles=0; end
        for (int r=0;r<32'(m);r++) begin
            for (int q=0;q<32'(k);q++)
                memory_write(case_a_base+((P.PA_BITS'(r)*P.PA_BITS'(k)+P.PA_BITS'(q))*P.PA_BITS'(ab)),ab,64'(a_value(32'(r),32'(q))));
        end
        for (int c=0;c<32'(n);c++) begin
            for (int q=0;q<32'(k);q++)
                memory_write(case_bt_base+((P.PA_BITS'(c)*P.PA_BITS'(k)+P.PA_BITS'(q))*P.PA_BITS'(bb)),bb,64'(bt_value(32'(c),32'(q))));
        end
        offset=32'(case_c_base-MEM_BASE);
        for (int b=-8;b<$signed(32'(m*n*cb+16));b++) memory[32'($signed(offset)+b)]=8'ha5;
        i_cfg_written=cfg_written; i_cfg_a_type=at; i_cfg_b_type=bt;
        i_cfg_tile_rows=3'(tile_r-1); i_cfg_tile_columns=3'(tile_c-1);
        i_cfg_m=10'(m); i_cfg_n=10'(n); i_cfg_k=10'(k);
        i_a_base=case_a_base; i_bt_base=case_bt_base; i_c_base=case_c_base;
        case_active=1;
        @(posedge clk); #2; i_start=1;
        @(posedge clk); #2; i_start=0;
        if (!o_busy) $fatal(1,"Controller did not accept start");
        if (change_live_config) begin
            i_cfg_written=0; i_cfg_m=0; i_cfg_n=0; i_cfg_k=0;
            i_cfg_a_type=~at; i_cfg_b_type=~bt;
            i_a_base='1; i_bt_base='1; i_c_base='1;
        end
        completed=0; injected_start=0;
        for (int cycle=0;cycle<MAX_WAIT;cycle++) begin
            @(posedge clk); #2;
            i_start=0;
            if (change_live_config && pending && !injected_start) begin
                i_start=1; injected_start=1; // Must be ignored while busy.
            end
            if (o_done || o_error) begin
                i_start=0;
                if (o_error !== (reject || inject_enabled)) $fatal(1,"%s: incorrect completion status",name);
                completed=1; break;
            end
        end
        if (!completed) $fatal(1,"%s: timeout, commands=%0d/%0d",name,commands_seen,expected_count);
        if (reject) begin
            if (commands_seen!=0 || captures!=0 || clears!=0) $fatal(1,"Rejected configuration caused side effects");
        end else if (inject_enabled) begin
            if (commands_seen!=failure_command+1) $fatal(1,"Controller continued issuing commands after DMA error");
        end else begin
            if (commands_seen!=expected_count || captures!=expected_tiles || clears!=expected_tiles)
                $fatal(1,"%s: commands=%0d/%0d captures=%0d/%0d clears=%0d/%0d",
                    name,commands_seen,expected_count,captures,expected_tiles,clears,expected_tiles);
            for (int r=0;r<32'(m);r++) begin
                for (int c=0;c<32'(n);c++) begin
                    want=golden_c(32'(r),32'(c));
                    if (cb==4) want={32'b0,want[31:0]};
                    got=memory_read(case_c_base+((P.PA_BITS'(r)*P.PA_BITS'(n)+P.PA_BITS'(c))*P.PA_BITS'(cb)),cb);
                    if (got !== want) $fatal(1,"%s: C[%0d][%0d]=%h expected=%h",name,r,c,got,want);
                end
            end
            for (int b=-8;b<0;b++) if(memory[32'($signed(offset)+b)]!==8'ha5) $fatal(1,"C prefix overwritten");
            for (int b=0;b<16;b++) if(memory[offset+m*n*cb+32'(b)]!==8'ha5) $fatal(1,"C suffix overwritten");
        end
        @(posedge clk); #2;
        if (o_busy || o_done || o_error || o_dma_valid) $fatal(1,"Completion pulse did not return to idle");
        case_active=0; i_start=0;
        repeat(2) begin @(posedge clk); #2; end
        tests++;
        $display("PASS: %s (%s), commands=%0d captures=%0d feed_clocks=%0d command_stalls=%0d",
            name,reject?"rejected":(inject_enabled?"DMA error":"C verified"),commands_seen,captures,feed_cycles,stalled_cycles);
    endtask

    initial begin
        if (CHUNK_K<1 || COUNT_WIDTH<1 || COUNT_WIDTH>32 || BUFFER_ADDR_WIDTH<1 || BUFFER_ADDR_WIDTH>32)
            $fatal(1,"Unsupported testbench parameter profile");
        repeat(4) @(posedge clk);
        #2; rst_n=1;
        repeat(2) begin @(posedge clk); #2; end
        run_case("1x1 K=1",1,1,1,1,1,0,0);
        run_case("classic C=[19,22;43,50]",2,2,2,2,2,0,0,0,1,0,0,0,0,1);
        run_case("rectangular 2x3 K=5",2,3,5,2,3,0,0);
        run_case("12x10 K=20, four output tiles",12,10,20,8,8,0,0);
        run_case("3x5 K=9, requested tile 8x8",3,5,9,8,8,0,0);
        run_case("8x8 K=512",8,8,512,8,8,0,0);
        run_case("INT32 x INT8",3,2,9,3,2,1,0);
        run_case("INT8 x INT32, boundary tiles",5,3,17,4,2,0,1);
        run_case("INT32 x INT32",4,5,10,3,4,1,1);
        run_case("captured config and busy-start ignored",3,3,9,2,2,0,0,0,1,0,0,0,1);
        run_case("configuration not written",2,2,2,2,2,0,0,1,0);
        run_case("M zero",0,2,2,2,2,0,0,1);
        run_case("N zero",2,0,2,2,2,0,0,1);
        run_case("K zero",2,2,0,2,2,0,0,1);
        run_case("misaligned A INT32",2,2,2,2,2,1,0,1,1,1);
        run_case("misaligned BT INT32",2,2,2,2,2,0,1,1,1,2);
        run_case("misaligned C",2,2,2,2,2,0,0,1,1,3);
        run_case("DMA error loading A",2,2,2,2,2,0,0,0,1,0,1,0);
        run_case("DMA error loading BT",2,2,2,2,2,0,0,0,1,0,1,1);
        run_case("DMA error storing C",2,2,2,2,2,0,0,0,1,0,1,2*((2+CHUNK_K-1)/CHUNK_K));
        run_case("successful run after DMA errors",2,2,2,2,2,0,0);
        $display("PASS: xtile_controller, %0d cases (INPUT_WIDTH=%0d ACC_WIDTH=%0d BUS_WIDTH=%0d COUNT_WIDTH=%0d)",
            tests,INPUT_WIDTH,ACC_WIDTH,BUS_WIDTH,COUNT_WIDTH);
        $finish;
    end
    initial begin #5000000; $fatal(1,"Global test timeout"); end
`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xtile_controller.fst");
        $dumpvars(0,tb_xtile_controller);
    end
`endif


initial begin
    repeat (40) begin
        @(posedge clk);
        #2;

        if (rst_n) begin
            $display(
                "DBG t=%0t start=%b state=%s next=%s dma_valid=%b dma_ready=%b dma_done=%b dma_error=%b",
                $time,
                i_start,
                dut.r_state.name(),
                dut.w_state.name(),
                o_dma_valid,
                i_dma_ready,
                i_dma_done,
                i_dma_error
            );
        end
    end
end

endmodule
