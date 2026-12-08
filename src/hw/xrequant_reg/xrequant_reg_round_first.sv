module xrequant_reg_round_first (
    input  logic signed [127:0] i_product,
    input  logic [5:0]          i_shift,
    output logic signed [63:0]  o_result,
    output logic               o_error
);

logic signed [64:0] extended, offset, sum; // 65 bits to check for overflow

always_comb begin
    // first round uses round shift, so when it is a tie, goes toward positive infinity
    extended = {i_product[63], i_product[63:0]}; 
    offset = 65'sd0;
    sum = extended;
    o_result = 64'sd0;
    o_error = 1'b0;

    // check zero shift or signed 64 bit overflow
    if ((i_shift == 6'd0) || (i_product[127:64] != {64{i_product[63]}})) begin
        o_error = 1'b1;
    end else begin
        offset = 65'sd1 <<< (i_shift - 6'd1); // rounding offset
        sum = extended + offset; // to make sure it round to nearest integer
        if (sum[64] != sum[63]) begin
            o_error = 1'b1; // error if overflow
        end else begin
            o_result = $signed(sum[63:0]) >>> i_shift; // rounding
        end
    end
end

endmodule
