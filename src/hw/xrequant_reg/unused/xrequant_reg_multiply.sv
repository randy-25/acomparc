module xrequant_reg_multiply (
    input  logic signed [63:0] i_operand,
    input  logic signed [63:0] i_multiplier,
    input  logic               i_bypass,
    output logic signed [127:0] o_product
);
    // Exact product; the next block checks INT64 range before truncation.
    // Assignment context retains all 128 product bits.
    always_comb begin
        if (i_bypass) o_product = {{64{i_operand[63]}}, i_operand};
        else o_product = i_operand * i_multiplier;
    end
endmodule
