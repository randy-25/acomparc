// Second E cycle: reconstruct the exact signed 128-bit product.
module xrequant_reg_mul_merge (
    input logic signed [96:0] i_low,
    input logic signed [95:0] i_high,
    output logic signed [127:0] o_product
);
    assign o_product = $signed({{31{i_low[96]}},i_low}) +
                       ($signed({{32{i_high[95]}},i_high}) <<< 32);
endmodule
