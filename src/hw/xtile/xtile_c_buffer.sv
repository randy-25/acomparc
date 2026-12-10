module xtile_c_buffer import cvw::*; #(
    parameter cvw_t P,

    parameter int ARRAY_ROWS = 8,
    parameter int ARRAY_COLUMNS = 8,
    parameter int ACC_WIDTH = 64,
    parameter int BUFFER_ADDR_WIDTH = 16,

    // Maximum storage: one INT64 result per PE
    parameter int BUFFER_BYTES = ARRAY_ROWS * ARRAY_COLUMNS * 8
)(
    input logic clk,
    input logic rst_n,

    // Controller -> C buffer
    input logic i_capture, // To pulse the capture signal after systolic array calculation

    // Active tiles
    input logic [3:0] i_tile_rows,
    input logic [3:0] i_tile_columns,

    input logic i_output_type,// 0: INT32, 1: INT64 

    // Systolic array -> C buffer
    input logic signed [ACC_WIDTH-1:0] i_c_data [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1],

    // DMA -> C buffer
    input logic [BUFFER_ADDR_WIDTH-1:0] i_buffer_offset,
    input logic [2:0] i_buffer_size, // 2: four bytes, 3: eight bytes

    // C buffer -> DMA
    output logic o_write_valid,
    input  logic i_write_ready,
    output logic [P.AHBW-1:0] o_write_data
);

logic signed [ACC_WIDTH-1:0] r_c_data [0:ARRAY_ROWS-1][0:ARRAY_COLUMNS-1];

logic r_has_data;
logic r_output_type;
logic [3:0] r_rows;
logic [3:0] r_columns;

logic [3:0] w_rows;
logic [3:0] w_columns;

assign w_rows    = i_tile_rows;
assign w_columns = i_tile_columns;

// Check that the requested tile fits this buffer.
logic unsigned [31:0] w_capture_bytes;

logic w_capture_ok;

// Number of bytes captured from systolic array
// rows x column x bytes per element (4 for INT32, 8 for INT64)
assign w_capture_bytes = (32'(w_rows) * 32'(w_columns)) << (i_output_type ? 3 : 2);

assign w_capture_ok =   (w_rows != 4'd0) &&
                        (w_columns != 4'd0) &&
                        (32'(w_rows) <= ARRAY_ROWS) &&
                        (32'(w_columns) <= ARRAY_COLUMNS) &&
                        (w_capture_bytes <= BUFFER_BYTES) &&
                        (i_output_type ? (ACC_WIDTH >= 64) : (ACC_WIDTH >= 32));


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        r_has_data    <= 1'b0;
        r_output_type <= 1'b0;
        r_rows        <= '0;
        r_columns     <= '0;
    end else begin
        if (i_capture) begin
            r_has_data <= w_capture_ok;

            if (w_capture_ok) begin
                r_output_type <= i_output_type;
                r_rows        <= w_rows;
                r_columns     <= w_columns;
            end
        end
    end
end

always_ff @(posedge clk) begin
    if (rst_n && i_capture && w_capture_ok) begin
        for (int row = 0; row < ARRAY_ROWS; row++) begin
            for (int col = 0; col < ARRAY_COLUMNS; col++) begin
                if ((row < 32'(w_rows)) && (col < 32'(w_columns))) begin
                    r_c_data[row][col] <= i_c_data[row][col];
                end
            end
        end
    end
end



logic [BUFFER_ADDR_WIDTH-1:0] w_element_index;

// to convert dma byte offset to row and column index
// for example, dma sends 4 elements, by 0, 4, 8, 12 for 2x2 chunks (so 2 rows and 2 columns)
// Byte 0 = row 0, column 0
// Byte 4 = row 0, column 1
// Byte 8 = row 1, column 0
// Byte 12 = row 1, column 1
logic unsigned [31:0] w_read_row;
logic unsigned [31:0] w_read_column;

assign w_element_index = i_buffer_offset >> (r_output_type ? 3 : 2);

always_comb begin
    w_read_row = 0;
    w_read_column = 0;

    // Avoid division by zero before the first capture
    if (r_has_data && (r_columns != 0)) begin
        w_read_row = int'(w_element_index) / int'(r_columns); // 
        w_read_column = int'(w_element_index) % int'(r_columns);
    end
end


// logic w_read_size_ok;
// logic w_read_alignment_ok;
// logic w_read_bounds_ok;

// // Check transfer size
// assign w_read_size_ok = r_output_type ? ((i_buffer_size == 3'd3) && (P.AHBW >= 64)) : 
//                                         ((i_buffer_size == 3'd2) && (P.AHBW >= 32));

// // INT32 offsets must be multiples of 4
// // INT64 offsets must be multiples of 8
// // Mask buffer offset --> if results in 0, it is aligned (multiplier of 4 or 8 depends on r_output_type)
// assign w_read_alignment_ok = (i_buffer_offset & BUFFER_ADDR_WIDTH'(r_output_type ? 3'd7 : 3'd3)) == '0;

// // The selected element must belong to the captured active tile
// assign w_read_bounds_ok = (w_read_row    < 32'(r_rows)) && (w_read_column < 32'(r_columns));

// // Valid is independent of DMA's ready signal.
// assign o_write_valid =  rst_n               &&
//                         r_has_data          &&
//                         w_read_size_ok      &&
//                         w_read_alignment_ok &&
//                         w_read_bounds_ok;

logic w_read_size_ok;
logic w_read_alignment_ok;
logic w_read_bounds_ok;

logic w_read_int32;
logic w_read_packed_int32;
logic w_read_int64;

// Accept one INT32, two packed INT32 values, or one INT64.
assign w_read_size_ok = w_read_int32 || w_read_packed_int32 || w_read_int64;

// Four-byte alignment for one INT32.
// Eight-byte alignment for packed INT32 or one INT64.
// assign w_read_alignment_ok = (w_read_int32 && 
//                              ((i_buffer_offset & BUFFER_ADDR_WIDTH'(3)) == '0)) ||
//                              ((w_read_packed_int32 || w_read_int64) &&
//                              ((i_buffer_offset & BUFFER_ADDR_WIDTH'(7)) == '0));
assign w_read_alignment_ok =    (w_read_int32 && 
                                ((i_buffer_offset & BUFFER_ADDR_WIDTH'(3)) == '0)) ||
                                ((w_read_packed_int32 || w_read_int64) &&
                                ((i_buffer_offset & BUFFER_ADDR_WIDTH'(7)) == '0));

// The first element must exist.
// For packed INT32, the next column must also exist in the same row.
assign w_read_bounds_ok = (w_read_row < 32'(r_rows)) &&
                          (w_read_column < 32'(r_columns)) &&
                          (!w_read_packed_int32 ||
                          ((w_read_column + 32'd1) < 32'(r_columns)));

// Valid remains independent of DMA ready.
assign o_write_valid =  rst_n &&
                        r_has_data &&
                        w_read_size_ok &&
                        w_read_alignment_ok &&
                        w_read_bounds_ok;



logic [63:0] w_selected_result;

// always_comb begin
//     w_selected_result = '0;
//     o_write_data = '0;

//     if (o_write_valid) begin
//         w_selected_result = 64'(r_c_data[w_read_row][w_read_column]);

//         if (r_output_type) begin
//             // INT64: supply all 64 bits
//             o_write_data = P.AHBW'(w_selected_result);
//         end else begin
//             // INT32: supply the low 32 bits
//             // Any upper AHB data bits are zero
//             o_write_data = P.AHBW'(w_selected_result[31:0]);
//         end
//     end
// end
always_comb begin
    o_write_data = '0;

    if (o_write_valid) begin
        if (w_read_int32) begin
            // One INT32: low 32 bits contain the result.
            // Upper bus bits are zero.
            o_write_data = P.AHBW'({32'd0, 32'(r_c_data[w_read_row][w_read_column])});

        end else if (w_read_packed_int32) begin
            // Lower-addressed element goes in the lower 32 bits.
            // The adjacent element goes in the upper 32 bits.
            o_write_data = P.AHBW'({32'(r_c_data[w_read_row][w_read_column + 32'd1]),32'(r_c_data[w_read_row][w_read_column])});

        end else if (w_read_int64) begin
            // One INT64 occupies the entire 64-bit payload.
            o_write_data = P.AHBW'(r_c_data[w_read_row][w_read_column]);
        end
    end
end



// One INT32 result: four-byte payload
assign w_read_int32 =   !r_output_type &&
                        (i_buffer_size == 3'd2) &&
                        (P.AHBW >= 32);

// Two adjacent INT32 results: eight-byte payload
assign w_read_packed_int32 =    !r_output_type &&
                                (i_buffer_size == 3'd3) &&
                                (P.AHBW >= 64);

// One INT64 result: eight-byte payload
assign w_read_int64 =   r_output_type &&
                        (i_buffer_size == 3'd3) &&
                        (P.AHBW >= 64);

endmodule