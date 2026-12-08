// Shared post-product arithmetic, entirely combinational.
module xrequant_reg_finish (
    input logic signed [127:0] product0, 
    input logic signed [127:0] product1,

    input logic [2:0] i_mode,
    input logic [5:0] i_shift,

    input logic signed [31:0] i_zout,

    input logic i_packed,

    output logic [63:0] o_result,
    output logic o_error
);

logic [5:0] first_shift;
logic signed [63:0] first0, first1, second0, second1, rounded0, rounded1;
logic first_error0, first_error1, final_error0, final_error1;
logic [63:0] result0, result1;
logic [55:0] unused_lane1_upper;

assign unused_lane1_upper = result1[63:8];
assign first_shift = (i_mode == 3'd4) ? 6'd31 : i_shift;

xrequant_reg_round_first u_first0 (
    .i_product(product0), 
    .i_shift(first_shift),
    .o_result(first0), 
    .o_error(first_error0)
);

xrequant_reg_round_first u_first1 (
    .i_product(product1), 
    .i_shift(first_shift),
    .o_result(first1), 
    .o_error(first_error1)
);

xrequant_reg_round_second u_second0 (
    .i_value(first0), 
    .i_shift(i_shift), 
    .o_result(second0)
);

xrequant_reg_round_second u_second1 (
    .i_value(first1), 
    .i_shift(i_shift), 
    .o_result(second1)
);

assign rounded0 = (i_mode == 3'd4) ? second0 : first0;
assign rounded1 = (i_mode == 3'd4) ? second1 : first1;

xrequant_reg_finalize u_final0 (
    .i_value(rounded0), 
    .i_mode(i_mode), 
    .i_zout(i_zout),
    .o_result(result0), 
    .o_error(final_error0)
);

xrequant_reg_finalize u_final1 (
    .i_value(rounded1), 
    .i_mode(i_mode), 
    .i_zout(i_zout),
    .o_result(result1), 
    .o_error(final_error1)
);

assign o_error = first_error0 || final_error0 || (i_packed && (first_error1 || final_error1));
assign o_result = o_error ? 64'b0 : (i_packed ? {48'b0,result1[7:0],result0[7:0]} : result0);
endmodule
