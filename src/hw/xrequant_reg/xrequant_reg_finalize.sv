module xrequant_reg_finalize (
    input  logic signed [63:0] i_value,
    input  logic [2:0]         i_mode,
    input  logic signed [31:0] i_zout,
    output logic [63:0]        o_result,
    output logic               o_error
);
logic signed [64:0] sum;

always_comb begin
    // add with zout
    sum = $signed({i_value[63], i_value}) + $signed({{33{i_zout[31]}}, i_zout}); 
    o_error = 1'b0;
    o_result = 64'b0;

    // check if mode 0 or mode 3 because those modes do not use clamp8
    if ((i_mode == 3'd0) || (i_mode == 3'd3)) begin
        if (i_value[63:32] != {32{i_value[31]}}) begin
            o_error = 1'b1; // because mode 0 and mode 3 will be result in int32, so if does not fit, it is error
        end else begin
            o_result = {{32{i_value[31]}}, i_value[31:0]}; // result in int32
        end
    end else begin // other mode
        if (sum[64] != sum[63]) begin // check for overflow
            o_error = 1'b1;
        end else if (sum > 65'sd127) begin // clamping 
            o_result = 64'd127;
        end else if (sum < -65'sd128) begin // clamping
            o_result = 64'hffffffffffffff80;
        end else begin
            o_result = {{56{sum[7]}}, sum[7:0]}; // take 8 bit for output of mode 1, 2, 4
        end
    end
end
endmodule
