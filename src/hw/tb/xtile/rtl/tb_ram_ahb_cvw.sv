`timescale 1ns/1ps

module tb_ram_ahb_cvw;
    import cvw::*;

    // Only the parameters used by ram_ahb and its dependencies are needed.
    function automatic cvw_t make_params();
        cvw_t p;
        p = '0;
        p.XLEN        = 64;
        p.AHBW        = 64;
        p.PA_BITS     = 32;
        p.USE_SRAM    = 1'b0;
        p.RAM_LATENCY = 0;
        return p;
    endfunction

    localparam cvw_t P = make_params();
    localparam logic [31:0] TEST_ADDR = 32'h8000_0000;
    localparam logic [63:0] TEST_DATA = 64'h1122_3344_5566_7788;

    logic HCLK = 1'b0;
    logic HRESETn = 1'b0;
    logic HSELRam = 1'b0;
    logic [31:0] HADDR = '0;
    logic HWRITE = 1'b0;
    logic [1:0] HTRANS = 2'b00;
    logic [63:0] HWDATA = '0;
    logic [7:0] HWSTRB = '0;

    wire [63:0] HREADRam;
    wire HRESPRam, HREADYRam;
    wire HREADY, HRESP;
    logic ram_active_d;
    logic [63:0] read_value;

    always #5 HCLK = ~HCLK;

    // Minimal response selection for this standalone, single-slave test.
    // When no transfer is pending, the bus must report ready.
    // During a transfer's data phase, use the RAM slave's response.
    always_ff @(posedge HCLK or negedge HRESETn) begin
        if (!HRESETn)
            ram_active_d <= 1'b0;
        else if (HREADY)
            ram_active_d <= HSELRam && HTRANS[1];
    end

    assign HREADY = ram_active_d ? HREADYRam : 1'b1;
    assign HRESP  = ram_active_d ? HRESPRam  : 1'b0;

    // This implementation allocates RANGE/8 words, each P.XLEN bits wide.
    // RANGE=1024 therefore gives 128 x 64-bit words for this experiment.
    ram_ahb #(.P(P), .RANGE(1024), .PRELOAD(0)) dut (
        .HCLK, .HRESETn, .HSELRam, .HADDR, .HWRITE, .HREADY,
        .HTRANS, .HWDATA, .HWSTRB,
        .HREADRam, .HRESPRam, .HREADYRam
    );

    initial begin
        // Hold reset across several rising edges.
        repeat (3) @(posedge HCLK);
        #1;
        HRESETn = 1'b1;

        // WRITE: address phase. Drive just after a rising edge.
        @(posedge HCLK);
        #1;
        HSELRam = 1'b1;
        HADDR   = TEST_ADDR;
        HWRITE  = 1'b1;
        HTRANS  = 2'b10; // NONSEQ

        // Wait until the write address is accepted.
        do @(posedge HCLK); while (HREADY !== 1'b1);
        #1;

        // WRITE: data phase. No new address transfer is requested.
        HSELRam = 1'b0;
        HTRANS  = 2'b00; // IDLE
        HWDATA  = TEST_DATA;
        HWSTRB  = 8'hFF; // Write all eight bytes.

        // Keep write data stable until the data phase completes.
        do @(posedge HCLK); while (HREADY !== 1'b1);
        if (HRESP !== 1'b0)
            $fatal(1, "AHB write error");
        #1;
        $display("WRITE: address=%h data=%h", TEST_ADDR, TEST_DATA);

        // READ: address phase, starting just after this rising edge.
        HSELRam = 1'b1;
        HADDR   = TEST_ADDR;
        HWRITE  = 1'b0;
        HTRANS  = 2'b10; // NONSEQ
        HWDATA  = '0;
        HWSTRB  = '0;

        // Wait until the read address is accepted.
        do @(posedge HCLK); while (HREADY !== 1'b1);
        #1;

        // READ: data phase. Leave HADDR unchanged for clarity.
        HSELRam = 1'b0;
        HTRANS  = 2'b00; // IDLE

        // Sample read data at the rising edge that completes the transfer.
        do @(posedge HCLK); while (HREADY !== 1'b1);
        if (HRESP !== 1'b0)
            $fatal(1, "AHB read error");
        read_value = HREADRam;
        #1;

        $display("READ:  address=%h data=%h", TEST_ADDR, read_value);
        if (read_value !== TEST_DATA)
            $fatal(1, "Readback mismatch: got %h, expected %h",
                   read_value, TEST_DATA);

        $display("PASS: ram_ahb write/read");
        $finish;
    end

    initial begin
        #2000;
        $fatal(1, "Timeout waiting for AHB completion");
    end

`ifdef VERILATOR
    initial begin
        $dumpfile("tb_ram_ahb_cvw.fst");
        $dumpvars(0, tb_ram_ahb_cvw);
    end
`endif
endmodule