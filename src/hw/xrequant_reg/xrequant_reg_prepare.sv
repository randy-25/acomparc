module xrequant_reg_prepare (
    input logic [63:0] i_input,
    input logic [2:0]  i_mode,
    input  logic signed [31:0] i_zin,
    output logic signed [63:0] o_operand
);
logic signed [63:0] input8, zin64;

assign input8 = {{56{i_input[7]}}, i_input[7:0]};
assign zin64 = {{32{i_zin[31]}}, i_zin};

always_comb begin
    case (i_mode)
        // mode 0: y = round_shift(x, s)
        // mode 1: y = clamp8(round_shift(x*m, s) + zout)
        // 64 bit -> 32 bit
        // input already 64 bits
        3'd0, 3'd1: o_operand = $signed(i_input);

        // mode 2: y = clamp8(round_shift(x*m, s) + zout)
        // mode 4: 
        // Round 1: r1 = round_shift(x * m, 31)
        // Round 2: r2 = round_away_shift(r1, s)
        // finalization of mode 4: y = clamp8(r2 + zout)
        // input int32, so need sign extension
        3'd2, 3'd4: o_operand = $signed({{32{i_input[31]}}, i_input[31:0]});

        // Center AFTER widening: signed INT8 minus arbitrary signed INT32
        // mode 3: y = round_shift((x-zin)*m, s)
        // x will be int8 --> then centering
        // input8 already 64 bits from the assignment previously
        3'd3: o_operand = input8 - zin64;
        
        default: o_operand = 64'sd0;
    endcase
end

endmodule
