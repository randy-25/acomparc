// only for mode 4
module xrequant_reg_round_second (
    input  logic signed [63:0] i_value,
    input  logic [5:0]         i_shift,
    output logic signed [63:0] o_result
);

logic [63:0] mask, remainder, threshold;
logic increment;

always_comb begin
    // these four to check whether to add 1 or keep the original result for breaking the tie (middle value)
    // it uses round away shift (mode 4), so it moves away from zero
    mask = (64'd1 << i_shift) - 64'd1;
    remainder = $unsigned(i_value) & mask;
    threshold = (mask >> 1) + (i_value[63] ? 64'd1 : 64'd0);
    increment = (remainder > threshold);
    
    if (i_shift == 6'd0) begin
        o_result = i_value;
    end else begin
        o_result = (i_value >>> i_shift) + $signed({63'b0, increment}); // it result in r2
    end
end

endmodule
