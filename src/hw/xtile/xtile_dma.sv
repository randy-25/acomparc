module xtile_dma import cvw::*; #(
    parameter cvw_t P,
    // P.XLEN    = 64; // CPU register width
    // P.AHBW    = 64; // AHB data width: configured as XLEN
    // P.PA_BITS = 56; // Physical address width
    
    parameter int COUNT_WIDTH       = 16,
    parameter int BUFFER_ADDR_WIDTH = 16,

    parameter int unsigned INPUT_BUFFER_BYTES  = 256,
    parameter int unsigned WEIGHT_BUFFER_BYTES = 256,
    parameter int unsigned OUTPUT_BUFFER_BYTES = 512
)(
    input logic clk,
    input logic rst_n,

    // Command: XTILE controller -> DMA
    input  logic                         i_cmd_valid, // command is valid from controller
    output logic                         o_cmd_ready, // DMA ready signal

    input logic [P.PA_BITS-1:0]          i_cmd_address, // base address for memory to be read by DMA
    input logic                          i_cmd_write, // 0 = read from memory, 1 = write to memory
    input logic [2:0]                    i_cmd_size, // data size. 0 = 8 bits (1 byte), 2 = 32 bits (4 bytes), 3 = 64 bits (8 bytes)
    input logic [COUNT_WIDTH-1:0]        i_cmd_count, // how many transfers per row
    input logic [COUNT_WIDTH-1:0]        i_cmd_rows, // how many rows
    input logic [1:0]                    i_cmd_buffer, // buffer encoding, 0 = input buffer, 1 = weight buffer, 2 = output buffer
    input logic [P.PA_BITS-1:0]          i_cmd_row_stride, // Distance in bytes between consecutive RAM row starts

    // Status: DMA -> XTILE controller
    output logic o_busy,
    output logic o_done,
    output logic o_error,

    // All Buffer selector
    output logic [1:0]                    o_buffer_select, // 00 = A buffer, 01 = BT buffer, 10 = C buffer
    output logic [BUFFER_ADDR_WIDTH-1:0]  o_buffer_offset,
    output logic [2:0]                    o_buffer_size, // data size. 0 = 8 bits, 2 = 32 bits, 3 = 64 bits

    // DMA -> A or BT buffer
    output logic                         o_read_valid,
    input  logic                         i_read_ready,
    output logic [P.AHBW-1:0]            o_read_data,

    // C Buffer -> DMA
    input  logic                         i_write_valid,
    output logic                         o_write_ready,
    input  logic [P.AHBW-1:0]            i_write_data,

    // AHB request: DMA -> arbiter
    output logic [P.PA_BITS-1:0]          dma_HADDR,
    output logic [1:0]                    dma_HTRANS,
    output logic                          dma_HWRITE,
    output logic [2:0]                    dma_HSIZE,
    output logic [2:0]                    dma_HBURST,
    output logic [3:0]                    dma_HPROT,
    output logic                          dma_HMASTLOCK,
    output logic [P.AHBW-1:0]             dma_HWDATA,
    output logic [P.XLEN/8-1:0]           dma_HWSTRB,

    // AHB response: arbiter -> DMA
    input logic [P.AHBW-1:0]              dma_HRDATA,
    input logic                           dma_HREADY,
    input logic                           dma_HRESP
);


// XTILE CONTROLLER -> DMA 

// Command registers, working pointers, and FSM go here.
logic [P.PA_BITS-1:0]   r_cmd_address;
logic                   r_cmd_write;
logic [2:0]             r_cmd_size;
logic [COUNT_WIDTH-1:0] r_cmd_count;
logic [COUNT_WIDTH-1:0] r_cmd_rows;
logic [P.PA_BITS-1:0]   r_cmd_row_stride;
logic [1:0]             r_cmd_buffer;

// S.CHECK SIGNAL
// Alignment and format checking
logic w_size_alignment_ok;
logic w_cmd_format_ok;

// S.CHECK buffer size checking
localparam int BUFFER_CHECK_WIDTH = ((2 * COUNT_WIDTH + 7) > 32) ? (2 * COUNT_WIDTH + 7) : 32;
logic [BUFFER_CHECK_WIDTH-1:0] w_requested_bytes;
logic [BUFFER_CHECK_WIDTH-1:0] w_buffer_capacity;

logic w_buffer_size_ok;
logic w_cmd_ok;


// Counter and working register for transfer
logic [P.PA_BITS-1:0]         r_row_address;
logic [P.PA_BITS-1:0]         r_address;
logic [BUFFER_ADDR_WIDTH-1:0] r_buffer_offset;

logic [COUNT_WIDTH-1:0]       r_rows_left;
logic [COUNT_WIDTH-1:0]       r_transfers_left;


// S.GET_WRITE_DATA SIGNAL
logic [P.AHBW-1:0] r_write_data;
wire w_write_accept;


// S.ADDRESS SIGNAL
wire w_address_accept;

assign w_address_accept = dma_HTRANS[1] && dma_HREADY;

// S.DATA SIGNAL
localparam int BUS_BYTES = P.AHBW / 8;

logic [$clog2(BUS_BYTES)-1:0] w_byte_lane;
logic [P.AHBW-1:0] w_read_mask;
logic [P.AHBW-1:0] w_read_data;

logic [P.AHBW-1:0] r_read_data;

wire w_data_complete;
wire w_read_capture;

// Position of the addressed byte within the bus word.
assign w_byte_lane = r_address[$clog2(BUS_BYTES)-1:0];

// S.PUT_READ_DATA SIGNAL
wire w_read_accept;
assign w_read_accept = o_read_valid && i_read_ready;


// S.ADVANCE SIGNAL
logic [P.PA_BITS-1:0] w_transfer_bytes;
wire w_last_transfer;

assign w_transfer_bytes = P.PA_BITS'(1'b1) << r_cmd_size; // 1, 4, or 8 bytes
assign w_last_transfer = (r_transfers_left == COUNT_WIDTH'(1'b1)) && (r_rows_left == COUNT_WIDTH'(1'b1));


wire w_cmd_accept;

assign w_cmd_accept = i_cmd_valid && o_cmd_ready;

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_cmd_address    <= '0;
        r_cmd_write      <= 1'b0;
        r_cmd_size       <= '0;
        r_cmd_count      <= '0;
        r_cmd_rows       <= '0;
        r_cmd_row_stride <= '0;
        r_cmd_buffer     <= '0;
    end else begin
        if (w_cmd_accept) begin
            r_cmd_address    <= i_cmd_address;
            r_cmd_write      <= i_cmd_write;
            r_cmd_size       <= i_cmd_size;
            r_cmd_count      <= i_cmd_count;
            r_cmd_rows       <= i_cmd_rows;
            r_cmd_row_stride <= i_cmd_row_stride;
            r_cmd_buffer     <= i_cmd_buffer;
        end
    end
end

typedef enum logic [3:0] {
    S_IDLE, // wait for command from XTILE controller
    S_CHECK, // check the capture command
    S_GET_WRITE_DATA, // take write data from the buffer
    S_ADDRESS, // present the ahb address, direction, and transfer size
    S_DATA, // wait for the data phase of the transfer to complete
    S_PUT_READ_DATA, // presents the saved ram data to the selected buffer
    S_ADVANCE, // update addresses and counters
    S_DONE, // done
    S_ERROR // error
} state_t;

state_t r_state;
state_t w_state;

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_state <= S_IDLE;
    end else begin
        r_state <= w_state;
    end
end

assign o_cmd_ready = rst_n && (r_state == S_IDLE);


always_comb begin
    w_state = r_state;

    case (r_state)
        S_IDLE: begin
            if (w_cmd_accept) begin
                w_state = S_CHECK;
            end
        end

        S_CHECK: begin
            if (!w_cmd_ok)
                w_state = S_ERROR;
            else if (r_cmd_write)
                w_state = S_GET_WRITE_DATA;
            else
                w_state = S_ADDRESS;
        end

        S_GET_WRITE_DATA: begin
            if (w_write_accept) begin
                w_state = S_ADDRESS;
            end
        end

        S_ADDRESS: begin
            if (w_address_accept) begin
                w_state = S_DATA;
            end
        end

        S_DATA: begin
            if (w_data_complete) begin
                if (dma_HRESP) begin
                    w_state = S_ERROR;
                end else if (r_cmd_write) begin
                    w_state = S_ADVANCE;
                end else begin
                    w_state = S_PUT_READ_DATA;
                end
            end
        end

        S_PUT_READ_DATA: begin
            if (w_read_accept) begin
                w_state = S_ADVANCE;
            end
        end

        S_ADVANCE: begin
            if (w_last_transfer) begin
                w_state = S_DONE;
            end else if (r_cmd_write) begin
                w_state = S_GET_WRITE_DATA;
            end else begin
                w_state = S_ADDRESS;
            end
        end

        S_DONE: begin
            w_state = S_IDLE;
        end

        S_ERROR: begin
            w_state = S_IDLE;
        end

        default: begin
            w_state = r_state;
        end
    endcase
end

always_comb begin
    w_size_alignment_ok = 1'b0;

    case (r_cmd_size)
        3'd0: begin // 1 byte: no alignment restriction
            w_size_alignment_ok = (P.AHBW >= 8);
        end

        3'd2: begin // 4 bytes: address must be divisible by 4
            w_size_alignment_ok = (P.AHBW >= 32) && (r_cmd_address[1:0] == 2'b00) && ( (
                                    r_cmd_rows == COUNT_WIDTH'(1'b1)) || (r_cmd_row_stride[1:0] == 2'b00) 
                                );
        end

        3'd3: begin // 8 bytes: address must be divisible by 8
            w_size_alignment_ok = (P.AHBW >= 64) && (r_cmd_address[2:0] == 3'b000) && (
                                    (r_cmd_rows == COUNT_WIDTH'(1'b1)) || (r_cmd_row_stride[2:0] == 3'b000)
                                );
        end

        default: begin
            w_size_alignment_ok = 1'b0;
        end
    endcase
end




assign w_cmd_format_ok = (r_cmd_count != '0) && (r_cmd_rows  != '0) && (r_cmd_buffer != 2'b11) && w_size_alignment_ok;

assign w_requested_bytes = (BUFFER_CHECK_WIDTH'(r_cmd_rows) * BUFFER_CHECK_WIDTH'(r_cmd_count)) << r_cmd_size;

always_comb begin
    case (r_cmd_buffer)
        2'd0: w_buffer_capacity = BUFFER_CHECK_WIDTH'(INPUT_BUFFER_BYTES);
        2'd1: w_buffer_capacity = BUFFER_CHECK_WIDTH'(WEIGHT_BUFFER_BYTES);
        2'd2: w_buffer_capacity = BUFFER_CHECK_WIDTH'(OUTPUT_BUFFER_BYTES);
        default: w_buffer_capacity = '0;
    endcase
end

assign w_buffer_size_ok = (r_cmd_buffer != 2'b11) && (w_requested_bytes <= w_buffer_capacity);
assign w_cmd_ok = w_cmd_format_ok && w_buffer_size_ok;


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_row_address    <= '0;
        r_address        <= '0;
        r_buffer_offset  <= '0;
        r_rows_left      <= '0;
        r_transfers_left <= '0;
    end else begin
        if ((r_state == S_CHECK) && w_cmd_ok) begin
            // Initial Address and buffer offset for the first transfer.
            r_row_address    <= r_cmd_address;
            r_address        <= r_cmd_address;
            r_buffer_offset  <= '0;
            r_rows_left      <= r_cmd_rows;
            r_transfers_left <= r_cmd_count;
        end else if ((r_state == S_ADVANCE) && !w_last_transfer) begin // Next transfer within the same command.
            // Buffer contents are packed consecutively across rows.
            r_buffer_offset <= r_buffer_offset + BUFFER_ADDR_WIDTH'(w_transfer_bytes);

            if (r_transfers_left > COUNT_WIDTH'(1'b1)) begin
                // Continue within the current RAM row.
                r_address <= r_address + w_transfer_bytes;
                r_transfers_left <= r_transfers_left - COUNT_WIDTH'(1'b1);

            end else begin
                // Current row finished: move to the next RAM row.
                r_row_address <= r_row_address + r_cmd_row_stride;
                r_address <= r_row_address + r_cmd_row_stride;
                r_rows_left <= r_rows_left - COUNT_WIDTH'(1'b1);
                r_transfers_left <= r_cmd_count;
            end
        end
    end
end

// S.GET_WRITE_DATA PART

assign w_write_accept = i_write_valid && o_write_ready;

assign o_write_ready = rst_n && (r_state == S_GET_WRITE_DATA);


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_write_data <= '0;
    end else begin
        if (w_write_accept) begin
            r_write_data <= i_write_data;
        end
    end
end


// S.DATA PART
always_comb begin
    dma_HWSTRB = '0;
    if (rst_n && (r_state == S_DATA) && r_cmd_write) begin
        for (int lane = 0; lane < BUS_BYTES; lane++) begin
            if ((lane >= 32'(w_byte_lane)) && (lane < (32'(w_byte_lane) + (1 << r_cmd_size)))) begin
                dma_HWSTRB[lane] = 1'b1;
            end
        end
    end
end

always_comb begin
    case (r_cmd_size)
        3'd0: w_read_mask = P.AHBW'(8'hFF);
        3'd2: w_read_mask = P.AHBW'(32'hFFFF_FFFF);
        3'd3: w_read_mask = '1;
        default: w_read_mask = '0;
    endcase
end


// Read Data, shift the data to the correct byte lane based on the address, and mask out the unused bytes
assign w_read_data = (dma_HRDATA >> (8 * 32'(w_byte_lane))) & w_read_mask;
assign w_data_complete = rst_n && (r_state == S_DATA) && dma_HREADY;
assign w_read_capture = w_data_complete && !dma_HRESP && !r_cmd_write;

always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_read_data <= '0;
    end else begin
        if (w_read_capture) begin
            r_read_data <= w_read_data;
        end
    end
end




assign dma_HADDR = r_address;
assign dma_HWRITE = r_cmd_write;
assign dma_HSIZE = r_cmd_size;

// Request one transfer while in S_ADDRESS.
assign dma_HTRANS = (rst_n && (r_state == S_ADDRESS)) ? 2'b10 : 2'b00; // NONSEQ : IDLE

assign dma_HBURST    = 3'b000;  // SINGLE transfer
assign dma_HPROT     = 4'b0011; // Privileged data access, noncacheable, nonbufferable attributes
assign dma_HMASTLOCK = 1'b0;    // No locked transfers

// Write Data, shift the data to the correct byte lane based on the address.
assign dma_HWDATA = r_write_data << (8 * 32'(w_byte_lane));

assign o_read_data = r_read_data;
assign o_read_valid = rst_n && (r_state == S_PUT_READ_DATA);


// buffer selection and current byte offset
assign o_buffer_select = r_cmd_buffer;
assign o_buffer_offset = r_buffer_offset;
assign o_buffer_size   = r_cmd_size;

assign o_busy = rst_n && (r_state != S_IDLE);
assign o_done = rst_n && (r_state == S_DONE);
assign o_error = rst_n && (r_state == S_ERROR);


endmodule