`timescale 1ns/1ps

// Integration test: XTILE DMA + actual arbiter + CV-Wally ram_ahb.
// The testbench emulates commands, small local buffers, and a CPU AHB master.
// It does not instantiate the XTILE controller, systolic array, or complete uncore.
module tb_xtile_dma_ram #(
    parameter int RAM_LATENCY = 2
);
    import cvw::*;

    function automatic cvw_t make_params();
        cvw_t p;
        p = '0;
        p.XLEN = 64;
        p.AHBW = 64;
        p.PA_BITS = 56;
        p.USE_SRAM = 0;
        p.RAM_LATENCY = RAM_LATENCY;
        return p;
    endfunction
    localparam cvw_t P = make_params();
    localparam logic [P.PA_BITS-1:0] BASE = 56'h8000_0000;
    localparam int RAM_BYTES = 4096;
    localparam logic [P.PA_BITS-1:0] SENTINEL_ADDR = BASE + 56'h100;
    localparam logic [63:0] SENTINEL_DATA = 64'hAABB_CCDD_1122_3344;

    logic clk = 0;
    logic rst_n = 0;
    always #5 clk = ~clk;

    logic i_cmd_valid = 0;
    wire o_cmd_ready;
    logic [P.PA_BITS-1:0] i_cmd_address = '0;
    logic i_cmd_write = 0;
    logic [2:0] i_cmd_size = 2;
    logic [15:0] i_cmd_count = 2, i_cmd_rows = 2;
    logic [1:0] i_cmd_buffer = 0;
    logic [P.PA_BITS-1:0] i_cmd_row_stride = 16;
    wire o_busy, o_done, o_error;
    wire [1:0] o_buffer_select;
    wire [15:0] o_buffer_offset;
    wire [2:0] o_buffer_size;
    wire o_read_valid, o_write_ready;
    logic i_read_ready;
    logic i_write_valid;
    wire [63:0] o_read_data;
    logic [63:0] i_write_data;

    // Four packed INT32 entries stand in for the current 2x2 local chunk.
    logic [31:0] output_buffer [0:3];
    logic [31:0] input_buffer [0:3];
    int received = 0;
    int current_chunk = 0;
    int cycles = 0;
    int dma_requests = 0, cpu_requests = 0, wait_cycles = 0;

    wire [P.PA_BITS-1:0] dma_HADDR;
    wire [1:0] dma_HTRANS;
    wire dma_HWRITE;
    wire [2:0] dma_HSIZE, dma_HBURST;
    wire [3:0] dma_HPROT;
    wire dma_HMASTLOCK;
    wire [63:0] dma_HWDATA, dma_HRDATA;
    wire [7:0] dma_HWSTRB;
    wire dma_HREADY, dma_HRESP;

    logic [P.PA_BITS-1:0] cpu_HADDR = '0;
    logic [1:0] cpu_HTRANS = 0;
    logic cpu_HWRITE = 0;
    logic [2:0] cpu_HSIZE = 3, cpu_HBURST = 0;
    logic [3:0] cpu_HPROT = 4'b0011;
    logic cpu_HMASTLOCK = 0;
    logic [63:0] cpu_HWDATA = '0;
    logic [7:0] cpu_HWSTRB = '0;
    wire [63:0] cpu_HRDATA;
    wire cpu_HREADY, cpu_HRESP;

    wire [P.PA_BITS-1:0] HADDR;
    wire [1:0] HTRANS;
    wire HWRITE;
    wire [2:0] HSIZE, HBURST;
    wire [3:0] HPROT;
    wire HMASTLOCK;
    wire [63:0] HWDATA, HRDATA;
    wire [7:0] HWSTRB;
    wire HREADY, HRESP;

    xtile_dma #(.P(P)) dma (.*);
    xtile_ahb_arbiter #(.P(P)) arbiter (.*);

    // Minimal uncore-style address decoding and data-phase response selection.
    // These are outside ram_ahb: the DMA does not generate HSELRam itself.
    wire HSELRam;
    wire [63:0] HREADRam;
    wire HRESPRam, HREADYRam;
    logic ram_active_d;

    assign HSELRam = (HADDR >= BASE) && (HADDR < BASE + P.PA_BITS'(RAM_BYTES));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            ram_active_d <= 0;
        else if (HREADY)
            ram_active_d <= HSELRam && HTRANS[1];
    end

    assign HRDATA = ram_active_d ? HREADRam : '0;
    assign HRESP  = ram_active_d ? HRESPRam : 1'b0;
    assign HREADY = ram_active_d ? HREADYRam : 1'b1;

    ram_ahb #(.P(P), .RANGE(64'(RAM_BYTES-1)), .PRELOAD(0)) ram (
        .HCLK(clk), .HRESETn(rst_n), .HSELRam,
        .HADDR, .HWRITE, .HREADY, .HTRANS, .HWDATA, .HWSTRB,
        .HREADRam, .HRESPRam, .HREADYRam
    );

    function automatic logic [31:0] chunk_value(input int chunk, input int element);
        int row, col;
        row = (chunk / 2) * 2 + element / 2;
        col = (chunk % 2) * 2 + element % 2;
        return 32'(row * 4 + col + 1);
    endfunction

    function automatic logic [P.PA_BITS-1:0] chunk_address(input int chunk);
        int byte_offset;
        byte_offset = (chunk / 2) * 2 * 16 + (chunk % 2) * 2 * 4;
        return BASE + P.PA_BITS'(byte_offset);
    endfunction

    always @(posedge clk) begin
        if (!rst_n)
            cycles <= 0;
        else
            cycles <= cycles + 1;
    end

    always_comb begin
        // Addressed register-buffer responder. One value is available per access.
        i_write_valid = rst_n && (o_buffer_select == 2) && (o_buffer_size == 2);
        i_write_data = '0;
        if (int'(o_buffer_offset) < 16)
            i_write_data = {32'b0, output_buffer[int'(o_buffer_offset) / 4]};
        // Occasionally stall delivery of a RAM read into the input buffer.
        i_read_ready = rst_n && ((cycles % 4) != 0);
    end

    always @(posedge clk) begin
        if (rst_n) begin
            if (o_read_valid && i_read_ready) begin
                if ((o_buffer_select !== 2'd0) || (o_buffer_size !== 3'd2) ||
                    (received >= 4) || (int'(o_buffer_offset) != received * 4) ||
                    (o_read_data !== {32'b0, chunk_value(current_chunk, received)}))
                    $fatal(1, "Chunk %0d entry %0d: offset=%0d data=%h expected=%0d",
                           current_chunk, received, o_buffer_offset, o_read_data,
                           chunk_value(current_chunk, received));
                input_buffer[received] <= o_read_data[31:0];
                received = received + 1;
            end
            if (HREADY && HTRANS[1]) begin
                if (!HSELRam)
                    $fatal(1, "Unexpected access outside test RAM: %h", HADDR);
                if (arbiter.owner == 1'b1)
                    dma_requests = dma_requests + 1;
                else
                    cpu_requests = cpu_requests + 1;
            end
            if (!HREADY)
                wait_cycles = wait_cycles + 1;
            if ((arbiter.owner == 0) && dma_HREADY)
                $fatal(1, "Unselected DMA incorrectly received HREADY");
            if ((arbiter.owner == 1) && cpu_HREADY)
                $fatal(1, "Unselected CPU incorrectly received HREADY");
            if (o_error)
                $fatal(1, "Unexpected DMA error");
        end
    end

    // Change stimulus only 1 ns after rising edges.
    task automatic tick;
        @(posedge clk);
        #1;
    endtask

    task automatic cpu_write64(
        input logic [P.PA_BITS-1:0] address,
        input logic [63:0] data
    );
        cpu_HADDR = address;
        cpu_HWRITE = 1;
        cpu_HSIZE = 3;
        cpu_HTRANS = 2'b10;
        do @(posedge clk); while (cpu_HREADY !== 1'b1);
        #1;
        cpu_HTRANS = 0;
        cpu_HWDATA = data;
        cpu_HWSTRB = 8'hFF;
        do @(posedge clk); while (cpu_HREADY !== 1'b1);
        if (cpu_HRESP) $fatal(1, "CPU write error");
        #1;
        cpu_HWSTRB = 0;
    endtask

    task automatic cpu_read64(
        input logic [P.PA_BITS-1:0] address,
        output logic [63:0] data
    );
        cpu_HADDR = address;
        cpu_HWRITE = 0;
        cpu_HSIZE = 3;
        cpu_HTRANS = 2'b10;
        do @(posedge clk); while (cpu_HREADY !== 1'b1);
        #1;
        cpu_HTRANS = 0;
        do @(posedge clk); while (cpu_HREADY !== 1'b1);
        if (cpu_HRESP) $fatal(1, "CPU read error");
        data = cpu_HRDATA; // Sample before nonblocking updates at completion.
        #1;
    endtask

    task automatic transfer_chunk(input bit writing, input int chunk);
        while (!o_cmd_ready) tick();
        current_chunk = chunk;
        received = 0;
        for (int e = 0; e < 4; e++) begin
            output_buffer[e] = chunk_value(chunk, e);
            input_buffer[e] = '1;
        end
        i_cmd_address = chunk_address(chunk);
        i_cmd_write = writing;
        i_cmd_size = 2;
        i_cmd_count = 2;
        i_cmd_rows = 2;
        i_cmd_row_stride = 16;
        i_cmd_buffer = writing ? 2'd2 : 2'd0;
        i_cmd_valid = 1;
        tick();
        i_cmd_valid = 0;
        while (!(o_done || o_error)) tick();
        if (o_error) $fatal(1, "Chunk DMA command failed");
        if (!writing) begin
            if (received != 4) $fatal(1, "Read chunk is incomplete");
            for (int e = 0; e < 4; e++)
                if (input_buffer[e] !== chunk_value(chunk, e))
                    $fatal(1, "Incorrect stored input-buffer entry");
        end
        $display("PASS: %s chunk %0d, start=%h, values=%0d,%0d,%0d,%0d",
                 writing ? "write" : "read", chunk, chunk_address(chunk),
                 chunk_value(chunk,0), chunk_value(chunk,1),
                 chunk_value(chunk,2), chunk_value(chunk,3));
        tick();
        if (!o_cmd_ready || o_busy || o_done || o_error)
            $fatal(1, "DMA did not return to idle");
    endtask

    initial begin
        logic [63:0] cpu_data;
        for (int e = 0; e < 4; e++) begin
            input_buffer[e] = 0;
            output_buffer[e] = 0;
        end
        repeat (3) tick();
        rst_n = 1;
        tick();

        // A sentinel exercises the CPU master before, during, and after DMA use.
        cpu_write64(SENTINEL_ADDR, SENTINEL_DATA);
        cpu_read64(SENTINEL_ADDR, cpu_data);
        if (cpu_data !== SENTINEL_DATA) $fatal(1, "CPU initial readback mismatch");

        fork
            begin
                for (int chunk = 0; chunk < 4; chunk++)
                    transfer_chunk(1, chunk);
            end
            begin
                logic [63:0] concurrent_data;
                repeat (5) tick();
                cpu_read64(SENTINEL_ADDR, concurrent_data);
                if (concurrent_data !== SENTINEL_DATA)
                    $fatal(1, "CPU read during DMA returned incorrect data");
                $display("PASS: CPU request while DMA command is active");
            end
        join

        // Check actual RAM contents through the CPU port, without hierarchy pokes.
        for (int word_index = 0; word_index < 8; word_index++) begin
            logic [63:0] expected_word;
            expected_word = {32'(2*word_index+2), 32'(2*word_index+1)};
            cpu_read64(BASE + P.PA_BITS'(word_index*8), cpu_data);
            if (cpu_data !== expected_word)
                $fatal(1, "RAM word %0d: got=%h expected=%h",
                       word_index, cpu_data, expected_word);
        end
        $display("PASS: RAM contains complete row-major 4x4 matrix 1..16");

        for (int chunk = 0; chunk < 4; chunk++)
            transfer_chunk(0, chunk);

        cpu_read64(SENTINEL_ADDR, cpu_data);
        if (cpu_data !== SENTINEL_DATA) $fatal(1, "DMA modified unrelated RAM bytes");
        if (dma_requests != 32)
            $fatal(1, "Expected 32 DMA transfers; got %0d", dma_requests);
        if ((RAM_LATENCY > 0) && (wait_cycles == 0))
            $fatal(1, "Configured RAM latency did not exercise wait states");
        $display("PASS: DMA transfers=%0d, CPU transfers=%0d, RAM wait cycles=%0d",
                 dma_requests, cpu_requests, wait_cycles);
        $display("PASS: xtile_dma + arbiter + ram_ahb (RAM_LATENCY=%0d)", RAM_LATENCY);
        $finish;
    end

    initial begin
        #100_000;
        $fatal(1, "Timeout: DMA/arbiter/RAM did not complete");
    end

`ifdef VERILATOR
    initial begin
        $dumpfile("tb_xtile_dma_ram.fst");
        $dumpvars(0, tb_xtile_dma_ram);
    end
`endif
endmodule
