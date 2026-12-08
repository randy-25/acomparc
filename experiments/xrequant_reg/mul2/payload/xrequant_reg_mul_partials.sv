// B = signed(B[63:32])*2^32 + unsigned(B[31:0]).
// These two shorter multiplications precede the E-stage partial-product registers.
module xrequant_reg_mul_partials (
    input logic signed [63:0] i_operand, i_multiplier,
    output logic signed [96:0] o_low,
    output logic signed [95:0] o_high
);
    assign o_low = $signed({{33{i_operand[63]}},i_operand}) *
                   $signed({65'b0,i_multiplier[31:0]});
    assign o_high = $signed({{32{i_operand[63]}},i_operand}) *
                    $signed({{64{i_multiplier[63]}},i_multiplier[63:32]});
endmodule
