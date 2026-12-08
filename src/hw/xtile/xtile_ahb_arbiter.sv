module xtile_ahb_arbiter import cvw::*; #(
    parameter cvw_t P
)(
    input logic clk,
    input logic rst_n,

    // CPU / existing EBU interface
    // Requests: CPU -> arbiter
    input logic [P.PA_BITS-1:0] cpu_HADDR,
    input logic [1:0]           cpu_HTRANS,
    input logic                 cpu_HWRITE,
    input logic [2:0]           cpu_HSIZE,
    input logic [2:0]           cpu_HBURST,
    input logic [3:0]           cpu_HPROT,
    input logic                 cpu_HMASTLOCK,
    input logic [P.AHBW-1:0]    cpu_HWDATA,
    input logic [P.XLEN/8-1:0]  cpu_HWSTRB,

    // Responses: arbiter -> CPU
    output logic [P.AHBW-1:0]    cpu_HRDATA,
    output logic                 cpu_HREADY,
    output logic                 cpu_HRESP,

    // XTILE DMA interface
    // Requests: DMA -> arbiter
    input logic [P.PA_BITS-1:0] dma_HADDR,
    input logic [1:0]           dma_HTRANS,
    input logic                 dma_HWRITE,
    input logic [2:0]           dma_HSIZE,
    input logic [2:0]           dma_HBURST,
    input logic [3:0]           dma_HPROT,
    input logic                 dma_HMASTLOCK,
    input logic [P.AHBW-1:0]    dma_HWDATA,
    input logic [P.XLEN/8-1:0]  dma_HWSTRB,

    // Responses: arbiter -> DMA
    output logic [P.AHBW-1:0]    dma_HRDATA,
    output logic                 dma_HREADY,
    output logic                 dma_HRESP,

    // Shared AHB interface toward uncore
    // Requests: arbiter -> uncore
    output logic [P.PA_BITS-1:0] HADDR,
    output logic [1:0]           HTRANS,
    output logic                 HWRITE,
    output logic [2:0]           HSIZE,
    output logic [2:0]           HBURST,
    output logic [3:0]           HPROT,
    output logic                 HMASTLOCK,
    output logic [P.AHBW-1:0]    HWDATA,
    output logic [P.XLEN/8-1:0]  HWSTRB,

    // Responses: uncore -> arbiter
    input  logic [P.AHBW-1:0]    HRDATA,
    input  logic                 HREADY,
    input  logic                 HRESP
);

localparam logic CPU = 1'b0;
localparam logic DMA = 1'b1;

logic owner;
logic w_owner;
logic r_owner;
logic data_pending;


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        data_pending <= 1'b0;
    end else begin
        if (HREADY) begin
            data_pending <= HTRANS[1];
        end
    end
end


always_comb begin
    w_owner = r_owner;
    if (HREADY && !data_pending) begin
        case (r_owner)
            CPU: begin
                // if cpu_HTRANS is IDLE and not locked, and dma_HTRANS is NONSEQ or SEQ, then switch to DMA
                if ((cpu_HTRANS == 2'b00) && !cpu_HMASTLOCK && dma_HTRANS[1]) begin
                    w_owner = DMA;
                end
            end

            DMA: begin
                // if dma_HTRANS is IDLE and not locked, then switch to CPU
                if ((dma_HTRANS == 2'b00) && !dma_HMASTLOCK) begin
                    w_owner = CPU;
                end
            end

            default: w_owner = r_owner;
        endcase
    end
end

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_owner <= CPU;
    end else begin
        r_owner <= w_owner;
    end
end

assign owner = r_owner;


// Forward the selected master's requests to uncore.
assign HADDR     = (owner == CPU) ? cpu_HADDR     : dma_HADDR;
assign HTRANS    = (owner == CPU) ? cpu_HTRANS    : dma_HTRANS;
assign HWRITE    = (owner == CPU) ? cpu_HWRITE    : dma_HWRITE;
assign HSIZE     = (owner == CPU) ? cpu_HSIZE     : dma_HSIZE;
assign HBURST    = (owner == CPU) ? cpu_HBURST    : dma_HBURST;
assign HPROT     = (owner == CPU) ? cpu_HPROT     : dma_HPROT;
assign HMASTLOCK = (owner == CPU) ? cpu_HMASTLOCK : dma_HMASTLOCK;
assign HWDATA    = (owner == CPU) ? cpu_HWDATA    : dma_HWDATA;
assign HWSTRB    = (owner == CPU) ? cpu_HWSTRB    : dma_HWSTRB;


// Responses returned to CPU.
assign cpu_HRDATA = (owner == CPU)                   ? HRDATA : '0;
assign cpu_HREADY = (owner == CPU)                   ? HREADY : 1'b0;
assign cpu_HRESP  = ((owner == CPU) && data_pending) ? HRESP  : 1'b0;

// Responses returned to DMA.
assign dma_HRDATA = (owner == DMA)                   ? HRDATA : '0;
assign dma_HREADY = (owner == DMA)                   ? HREADY : 1'b0;
assign dma_HRESP  = ((owner == DMA) && data_pending) ? HRESP  : 1'b0;


endmodule